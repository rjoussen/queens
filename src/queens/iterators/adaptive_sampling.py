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

import itertools
import logging

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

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
    - ``updated_parameters()``: dictionary of the parameters set from the training data, e.g.,
      the scales and the best sample of :class:`ScaledDiscrepancy`; stored in every step

    The surrogate model has to provide ``initialize(x_train, contributions, upper_bound)``,
    ``experiments_to_simulate(samples)``, ``is_trained`` and
    ``contribution_mean_and_std(samples)`` (see :class:`LogpdfGaussianProcess`).

    In every step, the SMC runs ``num_smc_runs`` times independently on the surrogate, and the
    posterior is the pool of these runs with equal weights. With more than one run, every step
    stores two energy distances (Szekely and Rizzo) between the particle sets of the runs, after
    whitening with the covariance of the particles of this and the previous step (see
    :func:`posterior_change_and_noise`):

    - ``energy_distance_change``: the mean distance between the runs of the previous and of this
      step, i.e., the change of the posterior by the step plus the Monte Carlo noise of the SMC;
    - ``energy_distance_noise``: the largest distance between two runs of the same step, i.e., the
      Monte Carlo noise of the SMC alone.

    With ``stop_by_energy_distance``, a step is converged if the change does not exceed the noise.
    The distances compare the samples, not the densities, and are invariant to the units of the
    parameters; they see the joint posterior, e.g., correlations and the weights of modes.

    Every step also stores the normalized effective sample size (ESS/N) ``prediction_ess`` of the
    new samples, which are drawn from the posterior of the surrogate, weighted by their prediction
    errors (simulated minus predicted log-likelihood, summed over the simulated contributions);
    1 means that the simulations confirm the posterior. The errors refer to the likelihood that the
    surrogate learned, i.e., before the update of the likelihood's parameters (e.g., the scales).

    Every step also stores the predictions of the surrogate at the new samples of the step, before
    they are simulated (``predicted_samples``, ``predicted_contributions`` and
    ``predicted_contribution_std``), so that diagnostics such as the prediction errors can be
    recomputed, e.g., for a subset of the experiments. One log line per step summarizes the
    diagnostics.

    The adaptive sampling stops once every given criterion of these two is met in two consecutive
    steps, or once the Cauchy-Schwarz divergence between consecutive posteriors falls below
    ``cs_div_criterion``.

    For the information gain of the posterior over the prior, ``mean_log_likelihood -
    log_evidence``, every step also stores the log evidence of its SMC and the posterior mean of the
    log-likelihood of its particles, over all runs. Both refer to the surrogate of this step and to
    the prior of ``parameters``; with ``insert_max_likelihood_sample``, the evidence is biased (see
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
        num_smc_runs (int): Number of independent SMC runs in each step
        stop_by_energy_distance (bool): Whether to stop once the energy distance of the change does
                                        not exceed that of the noise
        prediction_ess_criterion (float): Minimum ``prediction_ess``, None for none
        visualization (obj, opt): Adaptive sampling visualization object
        prediction_error (np.ndarray): Prediction errors at the new samples of the current step,
                                       None if the surrogate was not trained before the step
        prediction_ess (float): See above; None if the surrogate was not trained before
        predicted_samples (np.ndarray): New samples of the current step, None if the surrogate was
                                        not trained before the step
        predicted_contributions (np.ndarray): Predicted mean of the contributions at these samples
        predicted_contribution_std (np.ndarray): Predicted standard deviation of the contributions
        likelihood_parameters (dict): Parameters of the likelihood model set from the training data
        likelihood_parameters_changed (bool): Whether the current step changed them
        smc_run (np.ndarray): Index of the SMC run of each particle of the last posterior
        energy_distance_change (float): See above; None in the first step or with a single run
        energy_distance_noise (float): See above; None in the first step or with a single run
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
        num_smc_runs=1,
        stop_by_energy_distance=False,
        prediction_ess_criterion=None,
        visualization: AdaptiveSamplingVisualization | None = None,
        initial_training_data=None,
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
            num_smc_runs (int, opt): Number of independent SMC runs in each step, each with the
                particles of ``solving_iterator``; at least 2 for the energy distances
            stop_by_energy_distance (bool, opt): Whether to stop once the energy distance of the
                change does not exceed that of the noise in two consecutive steps
            prediction_ess_criterion (float, opt): Minimum ``prediction_ess`` in two consecutive
                steps, e.g., 0.5; None for no criterion
            visualization (obj, opt): Visualization object
            initial_training_data (tuple, opt): Samples and their model outputs, NaN where not
                simulated, which are added to the training data without simulating them, e.g.,
                the samples of an earlier stage with the outputs of its experiments; the
                ``initial_train_samples`` are simulated in addition. Ignored on a restart.
        """
        if not isinstance(solving_iterator, SequentialMonteCarloChopin):
            raise TypeError("solving_iterator must be a SequentialMonteCarloChopin instance")
        if stop_by_energy_distance and num_smc_runs < 2:
            raise ValueError("Stopping by the energy distance needs at least two SMC runs.")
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
        if initial_training_data is not None:
            samples, model_outputs = (
                np.asarray(data, dtype=float) for data in initial_training_data
            )
            if samples.shape[1:] != self.x_train.shape[1:] or model_outputs.shape != (
                len(samples),
                self.model_outputs.shape[1],
            ):
                raise ValueError(
                    "initial_training_data must be samples of shape (num_samples, num_parameters) "
                    "and model outputs of shape (num_samples, num_outputs)."
                )
            self.x_train, self.model_outputs = samples, model_outputs
        self.visualization = visualization
        self.num_smc_runs = num_smc_runs
        self.stop_by_energy_distance = stop_by_energy_distance
        self.prediction_ess_criterion = prediction_ess_criterion
        self.insert_max_likelihood_sample = insert_max_likelihood_sample
        self.prediction_error = None
        self.prediction_ess = None
        self.predicted_samples = None
        self.predicted_contributions = None
        self.predicted_contribution_std = None
        self.likelihood_parameters = None
        self.likelihood_parameters_changed = False
        self.smc_run = None
        self.energy_distance_change = None
        self.energy_distance_noise = None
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

            runs = [self.run_smc() for _ in range(self.num_smc_runs)]
            particles, weights, log_posterior, log_evidence, mean_log_likelihood = zip(*runs)
            self.smc_run = np.repeat(np.arange(len(runs)), [len(p) for p in particles])
            particles = np.concatenate(particles)
            weights = np.concatenate(weights) / len(runs)
            log_posterior = np.concatenate(log_posterior)
            self.log_evidence = float(logsumexp(log_evidence) - np.log(len(runs)))
            self.mean_log_likelihood = float(np.mean(mean_log_likelihood))
            _logger.info(
                "Information gain over the prior: %.3f",
                self.mean_log_likelihood - self.log_evidence,
            )
            self.x_train_new = self.choose_new_samples(particles, weights)

            cs_div, results = self.write_results(particles, weights, log_posterior, i)
            self.log_step_summary()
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
            if self.converged(results):
                _logger.info("Convergence criteria met. Stopping adaptive sampling.")
                break

    def run_smc(self):
        """Run the SMC once on the current surrogate.

        Returns:
            tuple: Particles, weights, log posterior, log evidence and posterior mean of the
            log-likelihood
        """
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
        return (
            *self.solving_iterator.get_particles_and_weights(),
            *self.solving_iterator.get_log_evidence_and_mean_log_likelihood(),
        )

    def add_training_samples(self):
        """Simulate the new samples and train the surrogate on all samples.

        The surrogate selects the experiments of the new samples to
        simulate, e.g., all of them or only those whose contributions it
        does not know well enough. Failed evaluations are filtered out.
        """
        experiments = self.model.experiments_to_simulate(self.x_train_new)
        predicted, predicted_std, self.predicted_samples = None, None, None
        if self.model.is_trained:
            predicted, predicted_std = self.model.contribution_mean_and_std(self.x_train_new)
            self.predicted_samples = self.x_train_new
        self.predicted_contributions, self.predicted_contribution_std = predicted, predicted_std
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
        self.prediction_error, self.prediction_ess = None, None
        if predicted is not None:
            # Errors under the likelihood that the surrogate learned, before its update.
            self.prediction_error = self._prediction_error(
                x_train_new,
                predicted,
                self.likelihood_model.shifted_log_likelihood_contributions(self.model_outputs),
            )
            errors = self.prediction_error  # none if nothing was simulated: ESS/N of 1
            self.prediction_ess = normalized_ess(errors)

        self.model_outputs = self.likelihood_model.update_from_training_data(
            self.x_train, self.model_outputs, self.model
        )
        self._filter_failed_evaluations()  # of experiments simulated for the update
        parameters = self.likelihood_model.updated_parameters()
        self.likelihood_parameters_changed = self.likelihood_parameters is not None and (
            parameters_changed(self.likelihood_parameters, parameters)
        )
        self.likelihood_parameters = parameters
        _logger.info("Training samples: %i (successful)", self.x_train.shape[0])
        contributions = self.likelihood_model.shifted_log_likelihood_contributions(
            self.model_outputs
        )
        self.y_train = contributions.sum(axis=1, keepdims=True)  # NaN if not fully simulated
        self.model.initialize(
            self.x_train, contributions, self.likelihood_model.shifted_log_likelihood_upper_bound()
        )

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
        return np.where(simulated, difference, 0.0).sum(axis=1)[simulated.any(axis=1)]

    def log_step_summary(self):
        """Log the diagnostics of the current step in one line."""

        def text(value):
            return "-" if value is None else f"{value:.3g}"

        errors = self.prediction_error
        if errors is None or errors.size == 0:
            errors_text = "-"
        else:
            errors_text = (
                f"median |e| {np.median(np.abs(errors)):.3g}, max |e| {np.max(np.abs(errors)):.3g}"
                f" at {errors.size} samples"
            )
        _logger.info(
            "Step summary: %i training samples; likelihood parameters changed: %s; prediction "
            "errors: %s; prediction ESS: %s; energy distance change: %s, noise: %s; information "
            "gain: %s",
            len(self.x_train),
            self.likelihood_parameters_changed,
            errors_text,
            text(self.prediction_ess),
            text(self.energy_distance_change),
            text(self.energy_distance_noise),
            text(self.mean_log_likelihood - self.log_evidence),
        )

    def converged(self, results):
        """Whether the last two steps meet every given criterion.

        The criteria are ``prediction_ess_criterion`` and ``stop_by_energy_distance``; the
        Cauchy-Schwarz divergence is checked on its own.

        Args:
            results (dict): All results stored so far

        Returns:
            bool: True if at least one criterion is given and all given ones are met
        """
        steps_meeting = []  # per criterion: whether each of the last two steps meets it
        if self.prediction_ess_criterion is not None:
            steps_meeting.append(
                [
                    value is not None and value >= self.prediction_ess_criterion
                    for value in results["prediction_ess"][-2:]
                ]
            )
        if self.stop_by_energy_distance:
            steps_meeting.append(
                [
                    change is not None and change <= noise
                    for change, noise in zip(
                        results["energy_distance_change"][-2:],
                        results["energy_distance_noise"][-2:],
                    )
                ]
            )
        return bool(steps_meeting) and all(len(m) == 2 and all(m) for m in steps_meeting)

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
        self.energy_distance_change, self.energy_distance_noise = None, None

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
                "prediction_ess": [],
                "predicted_samples": [],
                "predicted_contributions": [],
                "predicted_contribution_std": [],
                "likelihood_parameters": [],
                "smc_run": [],
                "energy_distance_change": [],
                "energy_distance_noise": [],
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
            smc_run_prev = (results.get("smc_run") or [None])[-1]  # none in earlier results
            if self.num_smc_runs > 1 and smc_run_prev is not None and smc_run_prev.max() > 0:
                self.energy_distance_change, self.energy_distance_noise = (
                    posterior_change_and_noise(
                        split_runs(particles_prev, weights_prev, smc_run_prev),
                        split_runs(particles, weights, self.smc_run),
                    )
                )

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
            "prediction_ess",
            "predicted_samples",
            "predicted_contributions",
            "predicted_contribution_std",
            "likelihood_parameters",
            "smc_run",
            "energy_distance_change",
            "energy_distance_noise",
            "log_evidence",
            "mean_log_likelihood",
        ]:
            results.setdefault(key, [None] * num_steps_before)
            results[key].append(getattr(self, key))

        write_pickle(results, result_file)

        return cs_div, results

    def post_run(self):
        """Post run."""


def normalized_ess(log_weights):
    """Effective sample size of importance weights divided by their number.

    Args:
        log_weights (np.ndarray): Logarithms of the importance weights

    Returns:
        float: ESS/N between 1/N and 1; 1 for no weights
    """
    if log_weights.size == 0:
        return 1.0
    weights = np.exp(log_weights - np.max(log_weights))
    return float(np.sum(weights) ** 2 / (weights.size * np.sum(weights**2)))


def parameters_changed(before, after):
    """Whether two dictionaries of likelihood parameters differ.

    Args:
        before (dict): Parameters before
        after (dict): Parameters after

    Returns:
        bool: True if a parameter was added, removed or changed
    """
    return before.keys() != after.keys() or any(
        not np.array_equal(before[key], after[key]) for key in before
    )


def split_runs(particles, weights, smc_run):
    """Split pooled particles into the particle sets of their SMC runs.

    Args:
        particles (np.ndarray): Particles of all runs
        weights (np.ndarray): Their weights
        smc_run (np.ndarray): Index of the SMC run of each particle

    Returns:
        list: Particles and weights of each run
    """
    return [(particles[smc_run == run], weights[smc_run == run]) for run in np.unique(smc_run)]


def posterior_change_and_noise(runs_before, runs_after, num_samples=5_000):
    """Energy distances between SMC runs across two steps and within each step.

    Each run is represented by ``num_samples`` samples of deterministic systematic resampling. All
    samples are whitened with their covariance, so that the distances do not depend on the units
    of the parameters. The energy distance of Szekely and Rizzo of two sample sets X and Y is
    2 E|X - Y| - E|X - X'| - E|Y - Y'|.

    Args:
        runs_before (list): Particles and weights of each SMC run of the previous step
        runs_after (list): Particles and weights of each SMC run of the current step
        num_samples (int, opt): Number of samples of each run

    Returns:
        change (float): Mean energy distance between a run of the previous and one of the current
                        step
        noise (float): Largest energy distance between two runs of the same step
    """
    samples = [systematic_resampling(*run, num_samples) for run in runs_before + runs_after]
    covariance = np.atleast_2d(np.cov(np.concatenate(samples), rowvar=False))
    whitening = np.linalg.cholesky(np.linalg.inv(covariance))
    samples = [sample @ whitening for sample in samples]

    mean_distance = np.zeros((len(samples), len(samples)))
    for i, j in itertools.combinations_with_replacement(range(len(samples)), 2):
        mean_distance[i, j] = mean_distance[j, i] = cdist(samples[i], samples[j]).mean()
    self_distance = np.diag(mean_distance)
    energy_distance = 2 * mean_distance - self_distance[:, np.newaxis] - self_distance
    num_before = len(runs_before)
    change = energy_distance[:num_before, num_before:].mean()
    noise = max(
        energy_distance[i, j]
        for runs in (range(num_before), range(num_before, len(samples)))
        for i, j in itertools.combinations(runs, 2)
    )
    return float(change), float(noise)


def systematic_resampling(particles, weights, num_samples):
    """Systematic resampling with a fixed offset, which is deterministic.

    Args:
        particles (np.ndarray): Particles
        weights (np.ndarray): Their non-negative weights
        num_samples (int): Number of samples

    Returns:
        np.ndarray: Resampled particles
    """
    cumulative_weights = np.cumsum(weights) / np.sum(weights)
    indices = np.searchsorted(cumulative_weights, (np.arange(num_samples) + 0.5) / num_samples)
    return particles[np.minimum(indices, len(particles) - 1)]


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
