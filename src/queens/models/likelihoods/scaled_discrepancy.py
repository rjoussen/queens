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
"""Likelihood of discrepancies, scaled by the best achievable agreement."""

import logging
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from queens.models.likelihoods._likelihood import Likelihood
from queens.utils.logger_settings import log_init_args

_logger = logging.getLogger(__name__)


class ScaledDiscrepancy(Likelihood):
    r"""Likelihood of discrepancies, scaled by the best achievable agreement.

    The data consist of experiments, e.g., the tensile tests of several specimens. Each experiment
    yields one or several non-negative discrepancies :math:`D_j`, e.g., the mean absolute distance
    between a simulated and a measured curve. The log-likelihood is

    .. math::
        \log L = -\frac{1}{q} \sum_j \left( \frac{D_j}{s_j} \right)^q,
        \quad s_j = c \, D_j(\theta^*),

    with the best evaluated parameters :math:`\theta^*`, the scale factor :math:`c` and the
    exponent :math:`q`. The quadratic loss (:math:`q = 2`) penalizes a parameter set strongly as
    soon as one experiment is matched worse than at :math:`\theta^*`. The linear loss
    (:math:`q = 1`, the exponential distribution of :math:`D_j` with mean :math:`s_j`) has flatter
    tails: compromises that sacrifice different experiments keep posterior mass under each
    other's scales, so that the adaptive sampling can find the better one; near :math:`\theta^*`,
    the posterior is at most :math:`\sqrt{2}` times wider.
    A parameter set is plausible if its agreement with every experiment is comparable to the best
    achievable one. The width of the posterior reflects this agreement; it is not an estimation
    uncertainty. Since the discrepancies are not modelled as noisy observations, the
    log-likelihood is a loss in the sense of a generalized Bayesian update [1].

    :math:`\theta^*` is the evaluated sample with the smallest geometric mean of its discrepancies,
    i.e., the maximum of the profile likelihood with an unknown scale per discrepancy
    (:math:`-\frac{1}{q} - \log D_j` for :math:`s_j = D_j`). It is the most likely sample under
    its own scales: for N discrepancies and every :math:`\theta`,
    :math:`\sum_j (D_j(\theta) / D_j(\theta^*))^q \geq N`, since the arithmetic mean of these
    ratios is at least their geometric mean, which is at least 1. Several samples can be most likely
    under their own scales, e.g., compromises that sacrifice different experiments; the geometric
    mean selects one of them, independently of the order of the samples and of the units of the
    discrepancies.

    Alternatively, fixed scales can be given for all or some of the discrepancies, e.g., the
    discrepancies of a separately optimized best fit, or those of the experiments of an earlier
    stage of a joint calibration; they are not updated. With some scales fixed (set :math:`F`),
    profiling out the other scales gives :math:`\theta^*` as the evaluated sample with the
    smallest

    .. math::
        \sum_{j \notin F} \log D_j + \frac{1}{q} \sum_{j \in F} \left( \frac{D_j}{s_j}
        \right)^q,

    which keeps the property that :math:`\theta^*` is the most likely sample under its own scales,
    since :math:`x^q / q \geq 1 / q + \log x`. The scale factor does not enter the choice.

    Each experiment depends only on a few inputs, e.g., the parameters shared by all experiments
    and its own ones, given by ``experiment_inputs``. One evaluation of the forward model
    simulates one experiment: it gets the number of the experiment as its first input, followed by
    the inputs of this experiment, and returns the discrepancies of this experiment;
    :meth:`evaluate_experiments` collects them for the samples. The observations are the vanishing
    discrepancies of a sample.

    Since the forward model gets the inputs of all experiments in one array, every experiment must
    have the same number of inputs here. The surrogate has its own ``experiment_inputs``, which may
    differ in number between experiments. For experiments with different numbers of inputs, the
    forward model can, e.g., get all parameters (``experiment_inputs`` returns the samples for
    every experiment) and select those of its experiment itself.

    In the adaptive sampling, the surrogate selects the experiments to simulate: all of them, or
    only those whose contributions it does not know yet, e.g., :class:`LogpdfGaussianProcess` with
    ``experiment_inputs`` and a ``simulation_threshold``. Experiments that were not simulated take
    part in the choice of :math:`\theta^*` with the discrepancies predicted by the surrogate; once a
    sample with predicted discrepancies is the best one, these experiments are simulated, so the
    scales are always simulated discrepancies.

    The discrepancies of a sample are ordered by experiment: column
    ``k * num_outputs_per_experiment + j`` holds output j of experiment k. They are NaN where the
    experiment was not simulated and infinite where its simulation failed (the forward model
    returned NaN); the adaptive sampling drops samples with a failed simulation.

    References:
        [1]: Bissiri, P. G., Holmes, C. C., and Walker, S. G. "A general framework for updating
             belief distributions." Journal of the Royal Statistical Society Series B 78.5 (2016):
             1103-1130.

    Attributes:
        experiment_inputs: Function that maps samples of shape (num_samples, num_parameters) to the
            list of inputs of the experiments, each of shape (num_samples, num_inputs)
        num_experiments: Number of experiments
        num_outputs_per_experiment: Number of discrepancies of each experiment
        num_discrepancies: Number of discrepancies of a sample
        exponent: Exponent q of the loss, 2 (quadratic) or 1 (linear)
        scale_factor: Factor c on the scales, e.g., 0.5 or 2 to check the sensitivity
        fixed_scale: Scales that are not updated, NaN for those that are updated; None if all are
            updated
        scale: Scale of each discrepancy, None before the first update
        best_sample: Best sample theta* that defines the updated scales, None before the first
            update
    """

    @log_init_args
    def __init__(
        self,
        forward_model,
        experiment_inputs: Callable[[np.ndarray], list[np.ndarray]],
        num_experiments: int,
        num_outputs_per_experiment: int = 1,
        exponent: float = 2.0,
        scale_factor: float = 1.0,
        fixed_scale: ArrayLike | None = None,
    ) -> None:
        """Initialize the likelihood.

        Args:
            forward_model: Forward model that returns the discrepancies of one experiment; its
                first input is the number of the experiment, followed by the inputs of this
                experiment
            experiment_inputs: Function that maps samples to the list of inputs of the experiments
                for the forward model, all with the same number of inputs
            num_experiments: Number of experiments
            num_outputs_per_experiment: Number of discrepancies of each experiment, e.g., 2 for
                two measured quantities
            exponent: Exponent q of the loss, e.g., 1 for flatter tails than the quadratic loss
            scale_factor: Factor on the scales
            fixed_scale: Scales that are not updated, e.g., the discrepancies of a separately
                optimized best fit, with NaN for the scales that are updated from the evaluated
                samples. If None, all scales are updated.
        """
        super().__init__(forward_model, np.zeros(num_experiments * num_outputs_per_experiment))
        self.experiment_inputs = experiment_inputs
        self.num_experiments = num_experiments
        self.num_outputs_per_experiment = num_outputs_per_experiment
        self.num_discrepancies = num_experiments * num_outputs_per_experiment
        if exponent <= 0:
            raise ValueError("The exponent must be positive.")
        self.exponent = exponent
        self.scale_factor = scale_factor
        self.fixed_scale = None
        self.scale = None
        self.best_sample = None
        if fixed_scale is not None:
            self.fixed_scale = np.asarray(fixed_scale, dtype=float).reshape(-1)
            if self.fixed_scale.size != self.num_discrepancies or np.any(self.fixed_scale <= 0):
                raise ValueError(
                    "The fixed scales must be one positive value (or NaN) per discrepancy."
                )
            if self._all_scales_fixed():
                self.scale = self.scale_factor * self.fixed_scale
            else:
                _logger.info(
                    "Best sample for the %i updated of %i scales: the smallest sum of the "
                    "logarithms of the updated discrepancies plus the loss of the fixed ones.",
                    np.isnan(self.fixed_scale).sum(),
                    self.num_discrepancies,
                )

    def _all_scales_fixed(self) -> bool:
        """Whether every scale is fixed."""
        return self.fixed_scale is not None and not np.isnan(self.fixed_scale).any()

    def _discrepancies(self, model_outputs: ArrayLike) -> np.ndarray:
        """Discrepancies of shape (num_samples, num_discrepancies)."""
        discrepancies = np.asarray(model_outputs, dtype=float).reshape(-1, self.num_discrepancies)
        if np.any(discrepancies < 0):
            raise ValueError("The discrepancies must not be negative.")
        return discrepancies

    def evaluate_experiments(self, samples: np.ndarray, simulate: np.ndarray) -> np.ndarray:
        """Simulate the selected experiments in one forward model evaluation.

        Args:
            samples: Samples of shape (num_samples, num_parameters)
            simulate: Whether to simulate each experiment of each sample, of shape
                (num_samples, num_experiments), or (num_samples, 1) for all experiments

        Returns:
            Discrepancies of shape (num_samples, num_discrepancies): NaN where the experiment was
            not simulated, infinite where the simulation failed (NaN output of the forward model)
        """
        simulate = np.asarray(simulate, dtype=bool).reshape(len(samples), -1)
        simulate = np.broadcast_to(simulate, (len(samples), self.num_experiments))
        _logger.info(
            "Simulating %i of %i experiments (%i per sample).",
            simulate.sum(),
            simulate.size,
            self.num_experiments,
        )
        discrepancies = np.full(
            (simulate.shape[0], self.num_experiments, self.num_outputs_per_experiment), np.nan
        )
        rows, experiments = np.nonzero(simulate)
        if rows.size > 0:
            inputs = self.experiment_inputs(samples)
            if len(inputs) != self.num_experiments:
                raise ValueError(
                    f"experiment_inputs gives {len(inputs)} experiments, expected "
                    f"{self.num_experiments}."
                )
            widths = sorted({np.shape(experiment_input)[1] for experiment_input in inputs})
            if len(widths) > 1:
                raise ValueError(
                    f"experiment_inputs gives experiments with {widths} inputs, but the forward "
                    "model needs the same number of inputs for all experiments. Pass, e.g., all "
                    "parameters to the forward model; the surrogate's experiment_inputs may differ."
                )
            stacked = np.column_stack(
                [experiments, np.array([inputs[k][i] for i, k in zip(rows, experiments)])]
            )
            outputs = np.asarray(self.forward_model.evaluate(stacked)["result"], dtype=float)
            discrepancies[rows, experiments] = np.nan_to_num(
                outputs.reshape(rows.size, -1), nan=np.inf
            )
        return discrepancies.reshape(simulate.shape[0], -1)

    def update_scale(
        self,
        samples: np.ndarray,
        discrepancies: ArrayLike,
        predicted: np.ndarray | None = None,
    ) -> np.ndarray:
        """Set the scales from the best of the evaluated samples.

        Experiments that were not simulated (NaN) take part with their predicted discrepancies,
        which only rank the samples; they are bounded below by the smallest simulated discrepancy
        of their column. Without predictions, samples with experiments that were not simulated do
        not compete. The experiments of the best sample that were not simulated are simulated, and
        the ranking is repeated, until the best sample is completely simulated. Fixed scales are
        kept and enter the choice of the best sample (see :func:`best_sample`).

        Args:
            samples: Samples of shape (num_samples, num_parameters)
            discrepancies: Discrepancies of shape (num_samples, num_discrepancies), NaN where not
                simulated
            predicted: Predicted discrepancies of the same shape, None if there are none

        Returns:
            The discrepancies with the experiments simulated for the scales
        """
        discrepancies = np.array(self._discrepancies(discrepancies))
        missing = np.isnan(discrepancies)
        if self._all_scales_fixed():
            return discrepancies
        fixed_scale = self.fixed_scale
        if fixed_scale is None:
            fixed_scale = np.full(self.num_discrepancies, np.nan)
        if predicted is None:
            predicted = np.full(discrepancies.shape, np.inf)
        # A prediction better than every simulation of its column (e.g., a vanishing one) ranks
        # like the best simulation; if its sample becomes the best one, it is simulated anyway.
        smallest = np.min(np.where(missing, np.inf, discrepancies), axis=0)
        predicted = np.maximum(predicted, np.where(np.isfinite(smallest), smallest, 0.0))
        while True:
            best = best_sample(
                np.where(missing, predicted, discrepancies), fixed_scale, self.exponent
            )
            if not missing[best].any():
                break
            simulate = missing[best].reshape(self.num_experiments, -1).any(axis=1)
            _logger.info("Simulating the missing experiments of sample %i for the scales.", best)
            new = self.evaluate_experiments(samples[best : best + 1], simulate[np.newaxis])[0]
            discrepancies[best] = np.where(missing[best], new, discrepancies[best])
            missing[best] = False
        self.scale = self.scale_factor * np.where(
            np.isnan(fixed_scale), discrepancies[best], fixed_scale
        )
        self.best_sample = None if samples is None else np.array(samples[best])
        _logger.info(
            "Scales of the discrepancies: %s, geometric mean %.3g (sample %i)",
            self.scale,
            np.exp(np.mean(np.log(self.scale))),
            best,
        )
        return discrepancies

    def updated_parameters(self) -> dict:
        """Parameters set from the training data, e.g., to store them.

        Returns:
            The scales and the best sample that defines the updated ones
        """
        return {
            "scale": None if self.scale is None else np.array(self.scale),
            "best_sample": self.best_sample,
        }

    def failed_samples(self, model_outputs: np.ndarray) -> np.ndarray:
        """Samples with a failed simulation (infinite discrepancy).

        Args:
            model_outputs: Discrepancies of shape (num_samples, num_discrepancies)

        Returns:
            Boolean array of shape (num_samples,)
        """
        return np.isinf(model_outputs).any(axis=1)

    def update_from_training_data(
        self, samples: np.ndarray, model_outputs: np.ndarray, surrogate
    ) -> np.ndarray:
        """Update the scales from the training data.

        The discrepancies of experiments that were not simulated are predicted by the trained
        surrogate. Before its first training (first step or restart), samples with experiments
        that were not simulated do not compete.

        Args:
            samples: Training samples of shape (num_samples, num_parameters)
            model_outputs: Discrepancies of the training samples, NaN where not simulated
            surrogate: Surrogate of the log-likelihood. If it leaves experiments out, it has to
                provide ``is_trained`` and predict their contributions with
                ``contribution_mean_and_std``, e.g., :class:`LogpdfGaussianProcess`.

        Returns:
            The discrepancies with the experiments simulated for the scales
        """
        if self._all_scales_fixed():
            return model_outputs
        predicted = None
        if np.isnan(model_outputs).any() and surrogate.is_trained:
            mean, _ = surrogate.contribution_mean_and_std(samples)
            predicted = self.discrepancies_from_contributions(mean)
        return self.update_scale(samples, model_outputs, predicted)

    def shifted_log_likelihood(self, model_outputs: ArrayLike) -> np.ndarray:
        """Log-likelihood, zero for vanishing discrepancies.

        Args:
            model_outputs: Discrepancies of shape (num_samples, num_discrepancies)

        Returns:
            Log-likelihood of shape (num_samples,)
        """
        return np.sum(self.shifted_log_likelihood_contributions(model_outputs), axis=1)

    def shifted_log_likelihood_contributions(self, model_outputs: ArrayLike) -> np.ndarray:
        """Contribution of each discrepancy to the log-likelihood.

        Args:
            model_outputs: Discrepancies of shape (num_samples, num_discrepancies)

        Returns:
            Contributions of shape (num_samples, num_discrepancies)
        """
        if self.scale is None:
            raise ValueError("The scales are not set yet; call update_scale first.")
        return -((self._discrepancies(model_outputs) / self.scale) ** self.exponent) / self.exponent

    def discrepancies_from_contributions(self, contributions: np.ndarray) -> np.ndarray:
        """Discrepancies whose contributions to the log-likelihood are given.

        Inverse of :meth:`shifted_log_likelihood_contributions` with the current scales.

        Args:
            contributions: Contributions of shape (num_samples, num_discrepancies), not positive

        Returns:
            Discrepancies of the same shape
        """
        if self.scale is None:
            raise ValueError("The scales are not set yet; call update_scale first.")
        return self.scale * (-self.exponent * np.minimum(contributions, 0.0)) ** (1 / self.exponent)

    def shifted_log_likelihood_upper_bound(self) -> float:
        """Upper bound of the log-likelihood (vanishing discrepancies)."""
        return 0.0

    def _evaluate(self, samples: np.ndarray) -> dict:
        """Evaluate the log-likelihood, simulating all experiments.

        Without scales, the scales are set from these samples.

        Args:
            samples: Input samples

        Returns:
            Log-likelihood values at the input samples
        """
        samples = np.atleast_2d(samples)
        discrepancies = self.evaluate_experiments(
            samples, np.ones((samples.shape[0], self.num_experiments), dtype=bool)
        )
        self.response = {"result": discrepancies}
        if self.scale is None:
            self.update_scale(samples, discrepancies)
        return {"result": self.shifted_log_likelihood(discrepancies)}

    def grad(self, samples: np.ndarray, upstream_gradient: np.ndarray) -> np.ndarray:
        """Gradient of the log-likelihood with respect to the samples.

        Not implemented: the discrepancies are usually not differentiable.

        Args:
            samples: Input samples
            upstream_gradient: Upstream gradient
        """
        raise NotImplementedError("The gradient of ScaledDiscrepancy is not implemented.")


def best_sample(
    discrepancies: np.ndarray, fixed_scale: np.ndarray | None = None, exponent: float = 2.0
) -> int:
    """Index of the sample of maximum profile likelihood.

    Without fixed scales, it is the sample with the smallest geometric mean; with fixed scales,
    the sum of the logarithms of the other discrepancies plus the loss of the fixed ones is
    minimized (see :class:`ScaledDiscrepancy`). It is the most likely sample under its own scales.
    Non-finite discrepancies, e.g., of failed simulations, rule a sample out.

    Args:
        discrepancies: Discrepancies of shape (num_samples, num_discrepancies)
        fixed_scale: Fixed scales, NaN for the updated ones; None if none is fixed
        exponent: Exponent q of the loss

    Returns:
        Index of the best sample
    """
    discrepancies = np.asarray(discrepancies, dtype=float)
    if fixed_scale is None:
        fixed_scale = np.full(discrepancies.shape[1], np.nan)
    fixed = ~np.isnan(fixed_scale)
    complete = np.flatnonzero(np.all(np.isfinite(discrepancies), axis=1))
    if complete.size == 0:
        raise ValueError("No sample with finite values of every discrepancy.")
    updated = discrepancies[complete][:, ~fixed]
    if np.any(updated == 0):
        raise ValueError("A vanishing discrepancy cannot serve as the scale.")
    loss_of_fixed = (discrepancies[complete][:, fixed] / fixed_scale[fixed]) ** exponent / exponent
    criterion = np.sum(np.log(updated), axis=1) + np.sum(loss_of_fixed, axis=1)
    return int(complete[np.argmin(criterion)])
