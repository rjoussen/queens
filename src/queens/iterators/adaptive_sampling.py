#
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2024-2025, QUEENS contributors.
#
# This file is part of QUEENS.
#
# QUEENS is free software: you can redistribute it and/or modify it under the terms of the GNU
# Lesser General Public License as published by the Free Software Foundation, either version 3 of
# the License, or (at your option) any later version. QUEENS is distributed in the hope that it will
# be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more details. You
# should have received a copy of the GNU Lesser General Public License along with QUEENS. If not,
# see <https://www.gnu.org/licenses/>.
#
"""Adaptive sampling iterator."""

import logging

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit

from queens.iterators._iterator import Iterator
from queens.iterators.sequential_monte_carlo_chopin import SequentialMonteCarloChopin
from queens.utils.io import load_result, write_pickle
from queens.visualization.adaptive_sampling_visualization import AdaptiveSamplingVisualization

_logger = logging.getLogger(__name__)
jax.config.update("jax_enable_x64", True)


class AdaptiveSampling(Iterator):
    r"""Adaptive sampling iterator.

    The likelihood model is split into contributions, e.g., one per experiment, which the
    surrogate model (``model``) learns from the training samples. The likelihood model has to
    provide (as :class:`Gaussian` and :class:`ScaledDiscrepancy` do):

    - ``evaluate_experiments(samples, experiments)``: forward model outputs of the selected
      experiments, NaN for experiments that are not simulated
    - ``failed_samples(model_outputs)``: samples that are dropped from the training data
    - ``update_from_training_data(samples, model_outputs, surrogate)``: update of the likelihood
      model's own parameters (noise, scales); returns the possibly completed model outputs
    - ``shifted_log_likelihood_contributions(model_outputs)``: contributions of shape
      (num_samples, num_contributions), NaN where not simulated
    - ``shifted_log_likelihood_upper_bound()``: default upper bound for the surrogate

    The surrogate model has to provide ``initialize(x_train, contributions, upper_bound)``,
    ``experiments_to_simulate(samples)``, ``is_trained`` and
    ``contribution_mean_and_std(samples)`` (see :class:`LogpdfGaussianProcess`).

    Two diagnostics are stored in every step, both the normalized effective sample size (ESS/N) of
    importance weights, so that they do not depend on the units of the log-likelihood:

    - ``posterior_change_ess``: the conditional ESS of the weighted particles of the previous step,
      reweighted by the change of the surrogate due to the update (see :func:`normalized_ess`);
      1 means that the update did not change the posterior, a shift of the posterior by
      :math:`\delta` standard deviations gives about :math:`e^{-\delta^2}`.
    - ``prediction_ess``: the new samples, which are drawn from the posterior of the surrogate,
      weighted by their prediction errors (simulated minus predicted log-likelihood, summed over
      the simulated contributions); 1 means that the simulations confirm the posterior.

    The adaptive sampling stops once both meet their criterion in two consecutive steps, or once
    the Cauchy-Schwarz divergence between consecutive posteriors falls below ``cs_div_criterion``.

    For the information gain of the posterior over the prior, ``mean_log_likelihood -
    log_evidence``, every step also stores the log evidence of its SMC and the posterior mean of the
    log-likelihood of its particles. Both refer to the surrogate of this step and to the prior of
    ``parameters``; with ``insert_max_likelihood_sample``, the evidence is biased (see
    :meth:`SequentialMonteCarloChopin.get_log_evidence_and_mean_log_likelihood`).

    Attributes:
        likelihood_model (Model): Likelihood model providing the interface above
        solving_iterator (SequentialMonteCarloChopin): Iterator to solve inverse problem
        insert_max_likelihood_sample (bool): Whether the training sample of highest
                                             log-likelihood is inserted into the particles after
                                             each resampling of the SMC
        num_new_samples (int): Number of new training samples in each adaptive step
        num_steps (int): Number of adaptive sampling steps
        seed (int, opt): Seed for random number generation
        restart_file (str, opt): Result file path for restarts
        cs_div_criterion (float): Cauchy-Schwarz divergence stopping criterion threshold, None
                                  for no stopping by the Cauchy-Schwarz divergence
        posterior_change_ess_criterion (float): Minimum ``posterior_change_ess``, None for none
        prediction_ess_criterion (float): Minimum ``prediction_ess``, None for none
        visualization (obj, opt): Adaptive sampling visualization object
        prediction_error (np.ndarray): Prediction errors at the new samples of the current step,
                                       None if the surrogate was not trained before the step
        posterior_change_ess (float): See above; None if the surrogate was not trained before
        prediction_ess (float): See above; None if the surrogate was not trained before
        particles (np.ndarray): Particles of the last posterior, None before the first one
        weights (np.ndarray): Weights of these particles
        log_evidence (float): Log evidence of the last posterior, see above
        mean_log_likelihood (float): Posterior mean of the log-likelihood of these particles
        x_train (np.ndarray): Training input samples
        x_train_new (np.ndarray): Newly drawn training samples
        y_train (np.ndarray): Training log-likelihood values (shifted), NaN for samples whose
                              experiments were not all simulated
        model_outputs (np.ndarray): Training model output samples, NaN where an experiment was
                                    not simulated
    """

    def __init__(
        self,
        model,
        parameters,
        global_settings,
        likelihood_model,
        initial_train_samples,
        solving_iterator: SequentialMonteCarloChopin,
        num_new_samples,
        num_steps,
        insert_max_likelihood_sample=True,
        seed=41,
        restart_file=None,
        cs_div_criterion=0.01,
        posterior_change_ess_criterion=None,
        prediction_ess_criterion=None,
        visualization: AdaptiveSamplingVisualization | None = None,
    ):
        """Initialise AdaptiveSampling.

        Args:
            model (Model): Model to be evaluated by iterator.
            parameters (Parameters): Parameters object.
            global_settings (GlobalSettings): settings of the QUEENS experiment including its name
                                              and the output directory.
            likelihood_model (Model): Likelihood model providing the interface described above
            initial_train_samples (np.ndarray): Initial training samples for surrogate model.
            solving_iterator: Iterator to solve inverse problem.
            num_new_samples (int): Number of new training samples in each adaptive step.
            num_steps (int): Number of adaptive sampling steps.
            insert_max_likelihood_sample (bool, opt): Whether to insert the training sample of
                highest log-likelihood into the particles after each resampling of the SMC if it is
                absent. The inserted sample is not drawn from the tempered posterior, so turn this
                off if it biases the particles.
            seed (int, opt): Seed for random number generation.
            restart_file (str, opt): Result file path for restarts.
            cs_div_criterion (float, opt): Cauchy-Schwarz divergence stopping criterion threshold,
                None to not stop by it.
            posterior_change_ess_criterion (float, opt): Minimum ``posterior_change_ess`` in two
                consecutive steps, e.g., 0.8; None for no criterion
            prediction_ess_criterion (float, opt): Minimum ``prediction_ess`` in two consecutive
                steps, e.g., 0.5; None for no criterion
            visualization (obj, opt): Visualization object
        """
        if not isinstance(solving_iterator, SequentialMonteCarloChopin):
            raise TypeError("solving_iterator must be a SequentialMonteCarloChopin instance")
        super().__init__(model, parameters, global_settings)
        self.seed = seed
        self.likelihood_model = likelihood_model
        self.solving_iterator = solving_iterator
        self.num_new_samples = num_new_samples
        self.num_steps = num_steps
        self.restart_file = restart_file
        self.cs_div_criterion = cs_div_criterion

        self.x_train_new = initial_train_samples
        self.x_train = np.empty((0, self.parameters.num_parameters))
        self.x_train_failed = np.empty((0, self.parameters.num_parameters))
        self.y_train = np.empty((0, 1))
        self.model_outputs = np.empty((0, self.likelihood_model.observations.size))
        self.model_outputs_failed = np.empty((0, self.likelihood_model.observations.size))
        self.visualization = visualization
        self.posterior_change_ess_criterion = posterior_change_ess_criterion
        self.prediction_ess_criterion = prediction_ess_criterion
        self.insert_max_likelihood_sample = insert_max_likelihood_sample
        self.prediction_error = None
        self.posterior_change_ess = None
        self.prediction_ess = None
        self.particles = None
        self.weights = None
        self.log_evidence = None
        self.mean_log_likelihood = None

    def pre_run(self):
        """Pre run."""
        np.random.seed(self.seed)

        if self.restart_file:
            results = load_result(self.restart_file)
            self.x_train = results["x_train"][-1]
            self.model_outputs = results["model_outputs"][-1]
            self.y_train = results["y_train"][-1]
            self.x_train_new = results["x_train_new"][-1]

    def core_run(self):
        """Core run."""
        for i in range(self.num_steps):
            _logger.info("Step: %i / %i", i + 1, self.num_steps)
            self.add_training_samples()

            random_state = np.random.get_state()
            self.solving_iterator.pre_run()  # We don't want that the random seed is set here.
            np.random.set_state(random_state)

            if self.insert_max_likelihood_sample:
                # After each SMC resampling, insert the evaluated training point of
                # highest log likelihood if it is absent from the particles. The log likelihood is
                # NaN where not all experiments were simulated.
                max_likelihood_sample = self.x_train[np.nanargmax(self.y_train[:, 0])]
                self.solving_iterator.insert_sample_after_resampling(max_likelihood_sample)

            self.solving_iterator.core_run()

            particles, weights, log_posterior = self.solving_iterator.get_particles_and_weights()
            self.particles, self.weights = particles, weights
            self.log_evidence, self.mean_log_likelihood = (
                self.solving_iterator.get_log_evidence_and_mean_log_likelihood()
            )
            _logger.info(
                "Information gain over the prior: %.3f",
                self.mean_log_likelihood - self.log_evidence,
            )
            self.x_train_new = self.choose_new_samples(particles, weights)

            cs_div, results = self.write_results(particles, weights, log_posterior, i)
            if self.visualization is not None:
                self.visualization.plot(
                    results,
                    # Use the latest stored iteration, which differs from i after a restart.
                    len(results["particles"]) - 1,
                    self.parameters,
                    global_settings=self.global_settings,
                )

            if self.cs_div_criterion is not None and cs_div < self.cs_div_criterion:
                _logger.info(
                    "Cauchy-Schwarz divergence criterion reached (%f < %f). Stopping adaptive "
                    "sampling.",
                    cs_div,
                    self.cs_div_criterion,
                )
                break
            if self.ess_converged(results):
                _logger.info("ESS criteria met. Stopping adaptive sampling.")
                break

    def add_training_samples(self):
        """Simulate the new samples and train the surrogate on all samples.

        The surrogate selects the experiments of the new samples to
        simulate, e.g., all of them or only those whose contributions it
        does not know well enough. Failed evaluations are filtered out.
        """
        experiments = self.model.experiments_to_simulate(self.x_train_new)
        predicted, log_likelihood_before = None, None
        if self.model.is_trained:
            predicted = self.model.contribution_mean_and_std(self.x_train_new)[0]
            if self.particles is not None:
                log_likelihood_before = self.model.evaluate(self.particles)["result"]
        x_train_new = self.x_train_new
        _logger.info(
            "Simulating %i of %i new samples.",
            experiments.any(axis=1).sum(),
            len(self.x_train_new),
        )
        model_outputs = self.likelihood_model.evaluate_experiments(self.x_train_new, experiments)
        self.x_train = np.concatenate([self.x_train, self.x_train_new], axis=0)
        self.model_outputs = np.concatenate([self.model_outputs, model_outputs], axis=0)
        self._filter_failed_evaluations()

        self.model_outputs = self.likelihood_model.update_from_training_data(
            self.x_train, self.model_outputs, self.model
        )
        self._filter_failed_evaluations()  # of experiments simulated for the update
        _logger.info("Training samples: %i (successful)", self.x_train.shape[0])
        contributions = self.likelihood_model.shifted_log_likelihood_contributions(
            self.model_outputs
        )
        self.y_train = contributions.sum(axis=1, keepdims=True)  # NaN if not fully simulated
        self.prediction_error, self.prediction_ess = None, None
        if predicted is not None:
            self.prediction_error = self._prediction_error(x_train_new, predicted, contributions)
            errors = self.prediction_error  # none if nothing was simulated: ESS/N of 1
            self.prediction_ess = normalized_ess(errors)
        self.model.initialize(
            self.x_train, contributions, self.likelihood_model.shifted_log_likelihood_upper_bound()
        )
        self.posterior_change_ess = None
        if log_likelihood_before is not None:
            change = self.model.evaluate(self.particles)["result"] - log_likelihood_before
            self.posterior_change_ess = normalized_ess(change, self.weights)
            _logger.info("Posterior change ESS: %.3f", self.posterior_change_ess)

    def _prediction_error(self, x_train_new, predicted, contributions):
        """Prediction errors at the successfully simulated new samples.

        Args:
            x_train_new (np.ndarray): New samples of shape (num_new_samples, num_parameters)
            predicted (np.ndarray): Predicted contributions at the new samples
            contributions (np.ndarray): Contributions at all training samples, NaN where not
                                        simulated

        Returns:
            np.ndarray: Simulated minus predicted log-likelihood, summed over the simulated
                        contributions, of the new samples with at least one simulated
                        contribution
        """
        predicted = np.asarray(predicted).reshape(len(x_train_new), -1)
        if predicted.shape[1] != contributions.shape[1]:  # surrogate of the sum
            contributions = contributions.sum(axis=1, keepdims=True)
        is_new = (self.x_train[:, np.newaxis, :] == x_train_new[np.newaxis, :, :]).all(axis=2)
        train_index, new_index = np.nonzero(is_new)
        difference = contributions[train_index] - predicted[new_index]
        simulated = ~np.isnan(difference)
        errors = np.where(simulated, difference, 0.0).sum(axis=1)[simulated.any(axis=1)]
        if errors.size > 0:
            _logger.info(
                "Prediction errors at %i new samples: median %.3g, max %.3g",
                errors.size,
                np.median(np.abs(errors)),
                np.max(np.abs(errors)),
            )
        return errors

    def ess_converged(self, results):
        """Whether the last two steps meet every given ESS criterion.

        Args:
            results (dict): All results stored so far

        Returns:
            bool: True if at least one ESS criterion is given and all given ones are met
        """
        checks = [
            (criterion, results[key][-2:])
            for criterion, key in [
                (self.posterior_change_ess_criterion, "posterior_change_ess"),
                (self.prediction_ess_criterion, "prediction_ess"),
            ]
            if criterion is not None
        ]
        return bool(checks) and all(
            len(values) == 2 and None not in values and min(values) >= criterion
            for criterion, values in checks
        )

    def _filter_failed_evaluations(self):
        """Filter failed evaluations, as defined by the likelihood model.

        Removes failed outputs from self.model_outputs and the
        corresponding entries in self.x_train. The removed entries are
        stored in self.model_outputs_failed and self.x_train_failed.
        """
        # Boolean masks
        mask_nan = self.likelihood_model.failed_samples(self.model_outputs)
        mask_no_nan = ~mask_nan

        # If any failures occurred
        if mask_nan.any():
            _logger.warning(
                "%i out of %i evaluations failed.", mask_nan.sum(), len(self.x_train_new)
            )
            # store the failed evaluations
            x_train_failed_new = self.x_train[mask_nan]
            model_outputs_failed_new = self.model_outputs[mask_nan]
            self.x_train_failed = np.concatenate([self.x_train_failed, x_train_failed_new], axis=0)
            self.model_outputs_failed = np.concatenate(
                [self.model_outputs_failed, model_outputs_failed_new], axis=0
            )
            # Filter out the failed evaluations from x_train and model_outputs
            self.x_train = self.x_train[mask_no_nan]
            self.model_outputs = self.model_outputs[mask_no_nan]
        if mask_nan.all():
            # all evaluations failed.
            _logger.error(
                "All evaluations failed. This will likely result"
                "in the termination criterion being reached early."
            )

    def choose_new_samples(self, particles, weights):
        """Choose new training samples.

        Choose new training samples from approximated posterior distribution.

        Args:
            particles (np.ndarray): Unique particles of approximated posterior.
            weights (np.ndarray): Unique non-zero particle weights of approximated posterior.

        Returns:
            x_train_new (np.ndarray): New training samples
        """
        # Filter particles, that are present in training sample set
        indices = (particles[:, np.newaxis] == self.x_train).all(-1).any(-1)
        particles = particles[~indices]
        weights = weights[~indices]
        weights /= np.sum(weights)

        if len(weights) == 0:
            _logger.warning(
                "Adaptive sampling of new training samples failed. "
                "Drawing new training samples from prior..."
            )
            return self.parameters.draw_samples(self.num_new_samples)

        num_adaptive_samples = min(len(weights), self.num_new_samples)
        indices = np.random.choice(
            np.arange(len(weights)), num_adaptive_samples, p=weights, replace=False
        )
        x_train_new = particles[indices]

        if num_adaptive_samples < self.num_new_samples:
            num_prior_samples = self.num_new_samples - num_adaptive_samples
            _logger.warning(
                "Adaptive sampling of new training samples partly failed. "
                "Drawing %i new training samples from prior...",
                num_prior_samples,
            )
            prior_samples = self.parameters.draw_samples(num_prior_samples)
            x_train_new = np.concatenate([x_train_new, prior_samples], axis=0)

        return x_train_new

    def write_results(self, particles, weights, log_posterior, iteration):
        """Write results to output file and calculate cs_div.

        Args:
            particles (np.ndarray): Particles of approximated posterior
            weights (np.ndarray): Particle weights of approximated posterior
            log_posterior (np.ndarray): Log posterior value of particles
            iteration (int): Iteration count

        Returns:
            cs_div (float): Maximum Cauchy-Schwarz divergence between marginals of the current and
                            previous step
            results (dict): All results stored so far, including the current step
        """
        result_file = self.global_settings.result_file(".pickle")

        if iteration == 0 and not self.restart_file:
            results = {
                "x_train": [],
                "x_train_failed": [],
                "model_outputs": [],
                "model_outputs_failed": [],
                "y_train": [],
                "x_train_new": [],
                "particles": [],
                "weights": [],
                "log_posterior": [],
                "cs_div": [],
                "prediction_error": [],
                "posterior_change_ess": [],
                "prediction_ess": [],
                "log_evidence": [],
                "mean_log_likelihood": [],
            }
            cs_div = np.nan
        else:
            results = load_result(result_file)
            particles_prev = results["particles"][-1]
            weights_prev = results["weights"][-1]
            samples_prev = particles_prev[
                np.random.choice(np.arange(weights_prev.size), 5_000, p=weights_prev)
            ]
            samples_curr = particles[np.random.choice(np.arange(weights.size), 5_000, p=weights)]
            cs_div = float(cauchy_schwarz_divergence(samples_prev, samples_curr))
            _logger.info("Cauchy Schwarz divergence: %.2e", cs_div)

        results["x_train"].append(self.x_train)
        results["x_train_failed"].append(self.x_train_failed)
        results["model_outputs"].append(self.model_outputs)
        results["model_outputs_failed"].append(self.model_outputs_failed)
        results["y_train"].append(self.y_train)
        results["x_train_new"].append(self.x_train_new)
        results["particles"].append(particles)
        results["weights"].append(weights)
        results["log_posterior"].append(log_posterior)
        results["cs_div"].append(cs_div)
        # results of runs before these diagnostics were stored have none
        num_steps_before = len(results["cs_div"]) - 1
        for key in [
            "prediction_error",
            "posterior_change_ess",
            "prediction_ess",
            "log_evidence",
            "mean_log_likelihood",
        ]:
            results.setdefault(key, [None] * num_steps_before)
            results[key].append(getattr(self, key))

        write_pickle(results, result_file)

        return cs_div, results

    def post_run(self):
        """Post run."""


def normalized_ess(log_weights, previous_weights=None):
    r"""Normalized effective sample size of importance weights.

    For particles that already carry weights :math:`W_i` (normalized to sum to 1), this is the
    conditional ESS of Zhou, Johansen and Aston (2016, J. Comput. Graph. Stat. 25(3)) of the
    incremental weights :math:`w_i`:

    .. math::
        \frac{\left(\sum_i W_i w_i\right)^2}{\sum_i W_i w_i^2}
        \approx \frac{1}{1 + \chi^2(\pi \| \pi_{\text{previous}})}.

    By the Cauchy-Schwarz inequality, it lies in (0, 1] for any :math:`W_i` and is 1 only if the
    :math:`w_i` are equal wherever :math:`W_i > 0`. Without previous weights, it is the usual ESS/N.

    Args:
        log_weights (np.ndarray): Logarithms of the (incremental) importance weights
        previous_weights (np.ndarray, opt): Non-negative weights of the particles, uniform if None

    Returns:
        float: Normalized ESS in (0, 1]; 1 for no particles
    """
    log_weights = np.asarray(log_weights, dtype=float)
    if log_weights.size == 0:
        return 1.0
    if previous_weights is None:
        previous_weights = np.ones(log_weights.size)
    positive = previous_weights > 0
    previous = previous_weights[positive] / np.sum(previous_weights[positive])
    weights = np.exp(log_weights[positive] - np.max(log_weights[positive]))
    return float(np.sum(previous * weights) ** 2 / np.sum(previous * weights**2))


@jit
def cauchy_schwarz_divergence(samples_1, samples_2):
    """Maximum Cauchy-Schwarz divergence between marginals of two sample sets.

    Args:
        samples_1 (np.ndarray): Sample set 1
        samples_2 (np.ndarray): Sample set 2

    Returns:
        cs_div_max (np.ndarray): Maximum Cauchy-Schwarz divergence between marginals of two sample
                                 sets.
    """
    n_1 = samples_1.shape[0]
    n_2 = samples_2.shape[0]

    factor_1 = n_1 ** (-1.0 / 5)
    factor_2 = n_2 ** (-1.0 / 5)

    var_1 = jnp.var(samples_1, axis=0) * factor_1**2
    var_2 = jnp.var(samples_2, axis=0) * factor_2**2

    def normalizing_factor(variance):
        return (2 * jnp.pi * variance) ** (-1 / 2)

    def normal(x_1, x_2, variance):
        d = x_1[:, jnp.newaxis, :] - x_2[jnp.newaxis, :, :]
        norm = d**2 / variance
        return normalizing_factor(variance), -0.5 * norm

    z_1_2 = normal(samples_1, samples_2, var_1 + var_2)
    z_1_1 = normal(samples_1, samples_1, var_1 + var_1)
    z_1_1 = z_1_1[0] * jnp.exp(z_1_1[1])
    z_2_2 = normal(samples_2, samples_2, var_2 + var_2)
    z_2_2 = z_2_2[0] * jnp.exp(z_2_2[1])

    max_1_2 = jnp.max(z_1_2[1], axis=(0, 1))
    term_1 = (
        -jnp.log(jnp.sum(1 / n_1 * 1 / n_2 * z_1_2[0] * jnp.exp(z_1_2[1] - max_1_2), axis=(0, 1)))
        - max_1_2
    )
    term_2 = 0.5 * jnp.log(
        1 / n_1 * normalizing_factor(var_1)
        + jnp.sum(
            2 / n_1**2 * z_1_1 * jnp.tri(*z_1_1.shape[:2], k=-1)[:, :, jnp.newaxis], axis=(0, 1)
        )
    )
    term_3 = 0.5 * jnp.log(
        1 / n_2 * normalizing_factor(var_2)
        + jnp.sum(
            2 / n_2**2 * z_2_2 * jnp.tri(*z_1_1.shape[:2], k=-1)[:, :, jnp.newaxis], axis=(0, 1)
        )
    )
    cs_div_max = jnp.max(term_1 + term_2 + term_3)
    return cs_div_max
