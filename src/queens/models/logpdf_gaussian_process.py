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
"""Gaussian process surrogate of a log-likelihood."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import tensorflow_probability.substrates.jax as tfp
from jax import jit, vmap
from sklearn.preprocessing import StandardScaler

from queens.models._model import Model
from queens.utils import jax_minimize_wrapper
from queens.utils.gpflow_transformations import init_scaler
from queens.utils.numpy_linalg import safe_cholesky

_logger = logging.getLogger(__name__)
jax.config.update("jax_enable_x64", True)


@dataclass
class _Fit:
    """Gaussian process regression of one contribution, trained on scaled data.

    Attributes:
        scaler_x (obj): Scaler of the input samples
        x_train (np.ndarray): Scaled training input samples
        y_train (np.ndarray): Scaled training output samples, shifted by the prior mean
        scaler_y (float): Scaler of the training output samples
        hyperparameters (np.ndarray): Hyperparameters, or their samples (CFBGP)
        chol_k_train_train (np.ndarray): Cholesky decomposition of the Gram matrix
        v_train (np.ndarray): Inverse of the Gram matrix times the training output samples
        batch_size (int): Batch size for concurrent prediction evaluations
        jit_func_mean_and_std (obj): Jitted mean and standard deviation at scaled test samples
    """

    scaler_x: StandardScaler
    x_train: np.ndarray
    y_train: np.ndarray
    scaler_y: float
    hyperparameters: np.ndarray
    chol_k_train_train: np.ndarray
    v_train: np.ndarray
    batch_size: int
    jit_func_mean_and_std: Callable

    def mean_and_std(self, samples):
        """Mean and standard deviation of the unconstrained GP at the samples.

        Args:
            samples (np.ndarray): Input samples

        Returns:
            mean (np.ndarray): Means of shape (num_hyperparameter_samples, num_samples), with one
                               hyperparameter sample except for CFBGP
            std (np.ndarray): Standard deviations of the same shape
        """
        x_test = self.scaler_x.transform(samples.reshape(-1, self.x_train.shape[1]))
        batches = [
            self.jit_func_mean_and_std(x_test[start : start + self.batch_size])
            for start in range(0, x_test.shape[0], self.batch_size)
        ]
        mean = np.concatenate([np.atleast_2d(batch[0]) for batch in batches], axis=1)
        std = np.concatenate([np.atleast_2d(batch[1]) for batch in batches], axis=1)
        return mean, std


class LogpdfGaussianProcess(Model):
    r"""Gaussian process surrogate of a log-likelihood.

    By default, one Gaussian process approximates the log-likelihood on all inputs. Many
    log-likelihoods are a sum over experiments, and each experiment depends only on a few inputs,
    e.g., the parameters shared by all experiments and its own ones:

    .. math::
        \log L(\theta) = \sum_k \sum_j \ell_{kj}(g_k(\theta)),

    where experiment :math:`k` may contribute several outputs :math:`j`, e.g., for several measured
    quantities. With ``experiment_inputs`` (:math:`g_k`), each contribution :math:`\ell_{kj}` gets
    its own Gaussian process on the inputs of its experiment, trained on the samples at which this
    experiment was simulated. The means and variances of the contributions add up, and the sum is
    then approximated according to the approximation type: its mean (GPMAP-I), its quantile
    constrained to the upper bound of the log-likelihood (CGPMAP-II), or the constrained quantile of
    the mixture over the hyperparameter samples (CFBGP), whose i-th samples of all contributions are
    combined.

    With ``experiment_inputs``, the surrogate also decides which experiments of a new sample to
    simulate: those whose standard deviation, summed in quadrature over their outputs, exceeds
    ``simulation_threshold``; the others are known well enough. Two optional safeguards keep one
    contribution from spoiling the sum:

    * The training values of each contribution are cut off at ``contribution_floor``. A single
      contribution far below it already rules a sample out, so the posterior cannot tell such
      values apart, while their range would scale the values near the maximum away and let the
      Gaussian process overshoot.
    * The mean of each contribution is capped at ``contribution_upper_bound``, the largest value a
      contribution can take.

    The contributions come from the likelihood model, ordered by experiment: column
    ``k * num_outputs_per_experiment + j`` holds output j of experiment k.

    Attributes:
        approx_type (str): Approximation type ('GPMAP-I', 'CGPMAP-II' or 'CFBGP')
        num_hyper (int): Number of hyperparameter samples (if CFBGP)
        num_optimizations (int): Number of hyperparameter optimization restarts
        hmc_burn_in (int): Number of HMC burn-in steps (if CFBGP)
        hmc_steps (int): Number of HMC steps (if CFBGP)
        prior_rate (np.ndarray): Rates of exponential priors for hyperparameters
                                 [lengthscales, signal_std, noise_var]
        prior_gp_mean (float): Transformed prior GP mean. Range: [-1, 0]
        upper_bound (float): Upper bound of the log-likelihood. If None provided, the default upper
                             bound of the likelihood model is used.
        quantile (float): Confidence quantile
        jitter (float): Nugget term for numerical stability of Cholesky decomposition
        experiment_inputs (callable): Function that maps samples to the list of inputs of the
                                      experiments, None for one Gaussian process on all inputs
        contribution_floor (float): Lower cut-off of the training values of each contribution
        contribution_upper_bound (float): Largest value a contribution can take
        simulation_threshold (float): Standard deviation of an experiment above which it is
                                      simulated
        num_outputs_per_experiment (int): Number of contributions of each experiment
        fits (list): Gaussian process regression of each contribution
        jit_func_constrain (obj): Jitted approximation of the sum from its means and standard
                                  deviations (CGPMAP-II and CFBGP)
    """

    def __init__(
        self,
        approx_type,
        num_hyper=100,
        num_optimizations=3,
        hmc_burn_in=1000,
        hmc_steps=2000,
        prior_rate=None,
        prior_gp_mean=-1.0,
        upper_bound=None,
        quantile=0.9,
        jitter=1.0e-16,
        experiment_inputs=None,
        contribution_floor=None,
        contribution_upper_bound=None,
        simulation_threshold=0.0,
    ):
        """Initialize LogpdfGP.

        Args:
            approx_type (str): Approximation type ('GPMAP-I', 'CGPMAP-II' or 'CFBGP')
            num_hyper (int, opt): Number of hyperparameter samples (if CFBGP)
            num_optimizations (int, opt): Number of hyperparameter optimization restarts
            hmc_burn_in (int, opt): Number of HMC burn-in steps (if CFBGP)
            hmc_steps (int, opt): Number of HMC steps (if CFBGP)
            prior_rate (array-like, opt): Rates of exponential priors for hyperparameters
                                          [lengthscales, signal_std, noise_var]
            prior_gp_mean (float, opt): Transformed prior GP mean. Range: [-1, 0]
            upper_bound (float, opt): Upper bound of the log-likelihood. If None provided, the
                                      default upper bound of the likelihood model is used.
            quantile (float, opt): Confidence quantile
            jitter (float, opt): Nugget term for numerical stability of Cholesky decomposition
            experiment_inputs (callable, opt): Function that maps samples of shape
                (num_samples, num_parameters) to the list of inputs of the experiments, e.g., the
                same as for the likelihood. The experiments may have different numbers of inputs.
                If None, one Gaussian process approximates the sum of the contributions on all
                inputs.
            contribution_floor (float, opt): Lower cut-off of the training values of each
                                             contribution, None for no cut-off
            contribution_upper_bound (float, opt): Largest value a contribution can take, e.g., 0
                                                   for a scaled discrepancy; None for no cap
            simulation_threshold (float, opt): Standard deviation (in units of the log-likelihood)
                of an experiment of a new sample above which it is simulated; 0 simulates all
                experiments
        """
        if approx_type not in ["GPMAP-I", "CGPMAP-II", "CFBGP"]:
            raise ValueError(f"Invalid approximation type: {approx_type}")
        self.approx_type = approx_type
        self.num_hyper = num_hyper
        self.num_optimizations = num_optimizations
        self.hmc_burn_in = hmc_burn_in
        self.hmc_steps = hmc_steps
        self.prior_rate = np.array(prior_rate)
        if prior_rate is None:
            self.prior_rate = np.array([1e-1, 10, 1e8])
        self.prior_gp_mean = prior_gp_mean
        self.upper_bound = upper_bound
        self.quantile = quantile
        self.jitter = jitter
        self.experiment_inputs = experiment_inputs
        self.contribution_floor = contribution_floor
        self.contribution_upper_bound = contribution_upper_bound
        self.simulation_threshold = simulation_threshold
        self.num_outputs_per_experiment = 1
        self.fits = []
        self.jit_func_constrain = None

        super().__init__()

    def initialize(self, x_train, y_train, default_upper_bound):
        """Train the Gaussian processes.

        Args:
            x_train (np.ndarray): Training input samples
            y_train (np.ndarray): Training log-likelihood values, or contributions to them of shape
                                  (num_samples, num_contributions); NaN where an experiment was not
                                  simulated, which is not used for training
            default_upper_bound (float): Upper bound of the log-likelihood that is used if no
                                         upper bound was provided on construction
        """
        contributions = np.asarray(y_train, dtype=float)
        contributions = contributions.reshape(contributions.shape[0], -1)
        x_train = np.asarray(x_train).reshape(contributions.shape[0], -1)

        complete = ~np.isnan(contributions).any(axis=1)
        if self.upper_bound is None:
            self.upper_bound = default_upper_bound
        if complete.any():
            self.upper_bound = max(contributions[complete].sum(axis=1).max(), self.upper_bound)
        self.upper_bound = np.array(self.upper_bound)
        _logger.info("Upper bound: %f", self.upper_bound)

        if self.experiment_inputs is None:
            targets = [(x_train, contributions.sum(axis=1))]
        else:
            inputs = self.experiment_inputs(x_train)
            num_outputs, remainder = divmod(contributions.shape[1], len(inputs))
            if num_outputs == 0 or remainder != 0:
                raise ValueError(
                    f"experiment_inputs gives {len(inputs)} experiments, which does not fit the "
                    f"{contributions.shape[1]} contributions."
                )
            self.num_outputs_per_experiment = num_outputs
            targets = [
                (inputs[column // num_outputs], contributions[:, column])
                for column in range(contributions.shape[1])
            ]

        self.fits = []
        for i, (inputs_of_target, values) in enumerate(targets):
            if len(targets) > 1:
                _logger.info("Contribution %i of %i:", i + 1, len(targets))
            simulated = ~np.isnan(values)
            inputs_of_target, values = inputs_of_target[simulated], values[simulated]
            if self.contribution_floor is not None:
                values = np.maximum(values, self.contribution_floor)
            self.fits.append(self.fit(inputs_of_target, values))

        if self.approx_type == "CGPMAP-II":
            self.jit_func_constrain = jit(
                partial(constrained_quantile, upper_bound=self.upper_bound, quantile=self.quantile)
            )
        elif self.approx_type == "CFBGP":
            self.jit_func_constrain = jit(
                partial(
                    constrained_quantile_of_mixture,
                    upper_bound=self.upper_bound,
                    quantile=self.quantile,
                )
            )

    def fit(self, x_train, y_train):
        """Train the Gaussian process regression of one contribution.

        Args:
            x_train (np.ndarray): Training input samples of shape (num_samples, num_inputs)
            y_train (np.ndarray): Training values of shape (num_samples,)

        Returns:
            _Fit: Trained regression
        """
        y_train = y_train.reshape(-1, 1)
        num_dim = x_train.shape[1]
        scaler_x, x_scaled = init_scaler(x_train)
        scaler_y = np.max(np.abs(y_train))
        y_scaled = y_train / scaler_y - self.prior_gp_mean
        _logger.info(
            "y_min: %f, y_max: %f, num_train: %i", y_train.min(), y_train.max(), y_train.size
        )

        log_prob = jit(
            partial(
                self.hyperparameter_log_prob,
                x_train=x_scaled,
                y_train=y_scaled,
                jitter=self.jitter,
                log_likelihood_func=self.hyperparameter_log_likelihood,
                log_prior_func=self.hyperparameter_log_prior,
                prior_rate=self.prior_rate,
            )
        )
        eval_mean_and_std = partial(
            self.evaluate_mean_and_std, prior_gp_mean=self.prior_gp_mean, scaler_y=scaler_y
        )
        if self.approx_type == "CFBGP":
            batch_size = int(4e8 / (y_train.size * num_dim * self.num_hyper))
            with jax.default_device(jax.devices("cpu")[0]):
                hyperparameter_samples = self.sample_hyperparameters(log_prob, num_dim)
            _logger.info(
                "Hyperparameters mean: %s, Hyperparameters std: %s",
                np.mean(hyperparameter_samples, axis=0),
                np.std(hyperparameter_samples, axis=0),
            )
            index_choice = np.random.choice(
                np.arange(0, hyperparameter_samples.shape[0]), self.num_hyper, replace=False
            )
            hyperparameters = hyperparameter_samples[index_choice]
            chol_k_train_train = np.zeros((self.num_hyper, y_train.size, y_train.size))
            v_train = np.zeros((self.num_hyper, y_train.size, 1))
            for i, hyperparameter in enumerate(hyperparameters):
                chol_k_train_train[i], v_train[i] = self.calc_train_factor(
                    x_scaled, y_scaled, hyperparameter
                )
            eval_mean_and_std = vmap(eval_mean_and_std, in_axes=(None, 0, 0, 0))
        else:
            batch_size = int(4e8 / (y_train.size * num_dim))
            with jax.default_device(jax.devices("cpu")[0]):
                hyperparameters = self.optimize_hyperparameters(log_prob, num_dim)
            chol_k_train_train, v_train = self.calc_train_factor(
                x_scaled, y_scaled, hyperparameters
            )

        jit_func_mean_and_std = jit(
            partial(
                self.generate_mean_and_std,
                x_train=x_scaled,
                hyperparameters=hyperparameters,
                v_train=v_train,
                chol_k_train_train=chol_k_train_train,
                eval_mean_and_std=eval_mean_and_std,
            )
        )
        return _Fit(
            scaler_x=scaler_x,
            x_train=x_scaled,
            y_train=y_scaled,
            scaler_y=scaler_y,
            hyperparameters=hyperparameters,
            chol_k_train_train=chol_k_train_train,
            v_train=v_train,
            batch_size=max(batch_size, 1),
            jit_func_mean_and_std=jit_func_mean_and_std,
        )

    def calc_train_factor(self, x_train, y_train, hyperparameters):
        """Calculate training factors.

        Args:
            x_train (np.ndarray): Scaled training input samples
            y_train (np.ndarray): Scaled training output samples
            hyperparameters (np.ndarray): Hyperparameters

        Returns:
            chol_k_train_train (np.ndarray): Cholesky decomposition of Gram matrix evaluated at the
                                             training samples
            v_train (np.ndarray): Matrix product of inverse of Gram matrix evaluated at training
                                  samples and training output samples
        """
        k_train_train = rbf(x_train, x_train, hyperparameters[:-1])
        k_train_train += jnp.eye(k_train_train.shape[0]) * hyperparameters[-1]
        k_train_train = k_train_train + jnp.eye(k_train_train.shape[0]) * self.jitter
        chol_k_train_train = safe_cholesky(k_train_train, hyperparameters[-1])
        v_train = jnp.linalg.solve(
            chol_k_train_train.T, jnp.linalg.solve(chol_k_train_train, y_train)
        )
        return chol_k_train_train, v_train

    def _component_mean_and_std(self, samples):
        """Contribution means and stds per hyperparameter sample.

        Args:
            samples (np.ndarray): Input samples of shape (num_samples, num_parameters)

        Returns:
            mean (np.ndarray): Means (capped) of shape
                               (num_contributions, num_hyperparameter_samples, num_samples)
            std (np.ndarray): Standard deviations of the same shape
        """
        inputs = [samples] if self.experiment_inputs is None else self.experiment_inputs(samples)
        means, stds = [], []
        for column, fit in enumerate(self.fits):
            mean, std = fit.mean_and_std(inputs[column // self.num_outputs_per_experiment])
            if self.contribution_upper_bound is not None:
                mean = np.minimum(mean, self.contribution_upper_bound)
            means.append(mean)
            stds.append(std)
        return np.stack(means), np.stack(stds)

    def contribution_mean_and_std(self, samples):
        """Mean and standard deviation of each contribution at the samples.

        For CFBGP, those of the mixture over the hyperparameter samples.

        Args:
            samples (np.ndarray): Input samples of shape (num_samples, num_parameters)

        Returns:
            mean (np.ndarray): Means of shape (num_samples, num_contributions)
            std (np.ndarray): Standard deviations of the same shape
        """
        mean, std = self._component_mean_and_std(samples)
        mixture_mean = mean.mean(axis=1)
        mixture_var = np.mean(std**2 + mean**2, axis=1) - mixture_mean**2
        return mixture_mean.T, np.sqrt(np.maximum(mixture_var, 0.0)).T

    @property
    def is_trained(self):
        """Whether ``initialize`` has trained the surrogate."""
        return bool(self.fits)

    def experiments_to_simulate(self, samples):
        """Experiments whose contributions are not known well enough.

        Without ``experiment_inputs``, before the first training, or without a simulation
        threshold, all experiments are simulated.

        Args:
            samples (np.ndarray): Input samples of shape (num_samples, num_parameters)

        Returns:
            np.ndarray: Boolean array of shape (num_samples, num_experiments), or (num_samples, 1)
                        for all experiments
        """
        if self.experiment_inputs is None or not self.is_trained or self.simulation_threshold <= 0:
            return np.ones((len(samples), 1), dtype=bool)
        _, std = self.contribution_mean_and_std(samples)
        std = std.reshape(len(samples), -1, self.num_outputs_per_experiment)
        std = np.sqrt(np.sum(std**2, axis=2))
        return ~(std <= self.simulation_threshold)  # also simulate where the std is not finite

    def _evaluate(self, samples):
        """Evaluate model with current set of input samples.

        Args:
            samples (np.ndarray): Input samples

        Returns:
            log_likelihood (np.ndarray): Approximation of log-likelihood values at input samples
        """
        mean, std = self._component_mean_and_std(samples)
        mean = mean.sum(axis=0)
        std = np.sqrt(np.sum(std**2, axis=0))
        if self.approx_type == "GPMAP-I":
            log_likelihood = mean[0]
        elif self.approx_type == "CGPMAP-II":
            log_likelihood = self.jit_func_constrain(
                mean[0], std[0]
            )  # pylint: disable=not-callable
        else:
            log_likelihood = self.jit_func_constrain(mean, std)  # pylint: disable=not-callable
        return {"result": np.array(log_likelihood)}

    def grad(self, samples, upstream_gradient):
        """Evaluate gradient of model w.r.t.

        current set of input samples.
        """
        raise NotImplementedError

    def optimize_hyperparameters(self, log_prob, num_dim):
        """Optimize hyperparameters.

        Args:
            log_prob (obj): Log posterior probability of the transformed hyperparameters
            num_dim (int): Number of input dimensions

        Returns:
            hyperparameters (np.ndarray): Optimized hyperparameters
        """

        def loss(x):
            return -log_prob(x)

        initial_samples = np.random.exponential(
            scale=1.0e0, size=(self.num_optimizations, num_dim + 2)
        )
        initial_samples[:, :-2] = initial_samples[:, :-2] / self.prior_rate[0]
        initial_samples[:, -2] = initial_samples[:, -2] / self.prior_rate[1]
        initial_samples[:, -1] = initial_samples[:, -1] / self.prior_rate[2]
        initial_samples_unconstrained = np.log(initial_samples)
        loss(initial_samples_unconstrained[0])
        jax.grad(loss)(initial_samples_unconstrained[0])
        start = time.time()
        positions = np.zeros((self.num_optimizations, num_dim + 2))
        objectives = np.zeros(self.num_optimizations)
        for i in range(self.num_optimizations):
            result = jax_minimize_wrapper.minimize(
                loss, initial_samples_unconstrained[i], "L-BFGS-B"
            )
            positions[i] = result["x"]
            objectives[i] = result["fun"]
        _logger.info("Optimization Time: %f s", time.time() - start)
        _logger.info("Optimized Loss Value: %f", np.nanmin(np.array(objectives)))
        _logger.info(
            "Number of failed optimizations: %i / %i",
            np.sum(np.isnan(np.array(objectives))),
            self.num_optimizations,
        )
        hyperparameters = np.exp(positions[np.nanargmin(objectives)])
        _logger.info("Optimized hyperparameters: %s", hyperparameters)
        return hyperparameters

    def sample_hyperparameters(self, log_prob, num_dim):
        """Draw samples from hyperparameter posterior.

        Args:
            log_prob (obj): Log posterior probability of the transformed hyperparameters
            num_dim (int): Number of input dimensions

        Returns:
            hyperparameters (np.ndarray): Samples of hyperparameter posterior
        """
        initial_hyperparameters = self.optimize_hyperparameters(log_prob, num_dim)

        nuts = tfp.mcmc.NoUTurnSampler(
            target_log_prob_fn=log_prob,
            max_tree_depth=10,
            step_size=0.01,
        )
        adaptive_nuts = tfp.mcmc.SimpleStepSizeAdaptation(
            nuts,
            num_adaptation_steps=int(0.8 * self.hmc_burn_in),
            target_accept_prob=jnp.float64(0.75),
            adaptation_rate=0.1,
        )

        _, sample_key = jax.random.split(jax.random.PRNGKey(0))

        @jit
        def run_chain_fn(initial_state):
            return tfp.mcmc.sample_chain(
                num_results=self.hmc_steps,
                num_burnin_steps=self.hmc_burn_in,
                current_state=initial_state,
                kernel=adaptive_nuts,
                trace_fn=None,
                return_final_kernel_results=False,
                seed=sample_key,
            )

        start = time.time()
        hyperparameter_samples = run_chain_fn(np.log(initial_hyperparameters))
        _logger.info("Sampling Time: %f s", time.time() - start)
        hyperparameter_samples = np.exp(hyperparameter_samples)
        return hyperparameter_samples

    @staticmethod
    def evaluate_mean_and_std(
        dists_test_train,
        hyperparameters,
        v_train,
        chol_k_train_train,
        prior_gp_mean,
        scaler_y,
    ):
        """Mean and standard deviation of unconstrained GP at test samples.

        Args:
            dists_test_train (np.ndarray): Distance Matrix between test and train samples
            hyperparameters (np.ndarray): Hyperparameters
            v_train (np.ndarray): Matrix product of inverse of Gram matrix evaluated at training
                                  samples and training output samples
            chol_k_train_train (np.ndarray): Cholesky decomposition of Gram matrix evaluated at the
                                             training samples
            prior_gp_mean (float, opt): Transformed prior GP mean. Range: [-1, 0]
            scaler_y (float): Scaler for training likelihood output samples

        Returns:
            mean (np.ndarray): Mean of unconstrained GP at test samples
            std (np.ndarray): Standard deviation of unconstrained GP at test samples.
        """
        k_test_train = rbf_by_dists(dists_test_train, hyperparameters[:-1])
        k_test_test = hyperparameters[-2] ** 2
        mean = jnp.dot(k_test_train, v_train)
        var = k_test_test - jnp.sum(
            jsp.linalg.solve_triangular(chol_k_train_train, k_test_train.T, lower=True) ** 2,
            axis=0,
        )
        var = var * scaler_y**2
        std = var ** (1 / 2)  # + 1e-30
        std = std.reshape(-1)
        mean = (mean.reshape(-1) + prior_gp_mean) * scaler_y
        return mean, std

    @staticmethod
    def generate_mean_and_std(
        x_test, x_train, hyperparameters, v_train, chol_k_train_train, eval_mean_and_std
    ):
        """Unconstrained GP mean and standard deviation at the test samples.

        Args:
            x_test (np.ndarray): Input test samples
            x_train (np.ndarray): Training input samples
            hyperparameters (np.ndarray): Hyperparameters
            v_train (np.ndarray): Matrix product of inverse of Gram matrix evaluated at training
                                  samples and training output samples
            chol_k_train_train (np.ndarray): Cholesky decomposition of Gram matrix evaluated at the
                                             training samples
            eval_mean_and_std (obj): eval_mean_and_std function

        Returns:
            mean (np.ndarray): Mean at x_test
            std (np.ndarray): Standard deviation at x_test
        """
        dists_test_train = distances(x_test, x_train)
        return eval_mean_and_std(dists_test_train, hyperparameters, v_train, chol_k_train_train)

    @staticmethod
    def hyperparameter_log_likelihood(hyperparameters, x_train, y_train, jitter):
        """Log likelihood function for hyperparameters.

        Args:
            hyperparameters (np.ndarray): Hyperparameters
            x_train (np.ndarray): Training input samples
            y_train (np.ndarray): Training output samples
            jitter (float): Nugget term for numerical stability of Cholesky decomposition

        Returns:
            log_likelihood (np.ndarray): Log likelihood of data given hyperparameters
        """
        k_train_train = rbf(x_train, x_train, hyperparameters[:-1])
        k_train_train = k_train_train + jnp.eye(k_train_train.shape[0]) * hyperparameters[-1]
        k_train_train = k_train_train + jnp.eye(k_train_train.shape[0]) * jitter
        v_train = jsp.linalg.solve(k_train_train, y_train, assume_a="pos")
        logdet = jnp.linalg.slogdet(k_train_train)[1]
        log_likelihood = -0.5 * (jnp.sum(y_train * v_train) + logdet)
        log_likelihood = log_likelihood - v_train.size / 2 * jnp.log(2 * jnp.pi)
        return log_likelihood

    @staticmethod
    def hyperparameter_log_prior(hyperparameters, prior_rate):
        """Log prior function for hyperparameters.

        Args:
            hyperparameters (np.ndarray): Hyperparameters
            prior_rate (np.ndarray): prior_rate (np.ndarray): Rates of exponential priors for
                                                              hyperparameters

        Returns:
            joint_log_prior (np.ndarray): Joint log prior of hyperparameters
        """
        # Exponential distribution for lengthscales and signal std
        log_prior = jnp.log(prior_rate[0]) - prior_rate[0] * hyperparameters[:-2]
        joint_log_prior = jnp.sum(log_prior)
        joint_log_prior += jnp.log(prior_rate[1]) - prior_rate[1] * hyperparameters[-2]
        joint_log_prior += jnp.log(prior_rate[2]) - prior_rate[2] * hyperparameters[-1]
        return joint_log_prior

    @staticmethod
    def hyperparameter_log_prob(
        transformed_hyperparameters,
        x_train,
        y_train,
        jitter,
        log_likelihood_func,
        log_prior_func,
        prior_rate,
    ):
        """Log joint probability function for hyperparameters.

        Args:
            transformed_hyperparameters (np.ndarray): Transformed hyperparameters
            x_train (np.ndarray): Training input samples
            y_train (np.ndarray): Training output samples
            jitter (float): Nugget term for numerical stability of Cholesky decomposition
            log_likelihood_func (obj): Log likelihood function of hyperparameters
            log_prior_func (obj): log prior function of hyperparameters
            prior_rate (np.ndarray): prior_rate (np.ndarray): Rates of exponential priors for
                                                              hyperparameters

        Returns:
            np.ndarray: Log joint probability of hyperparameters
        """
        hyperparameters = jnp.exp(transformed_hyperparameters)
        log_likelihood = log_likelihood_func(hyperparameters, x_train, y_train, jitter)
        log_prior = log_prior_func(hyperparameters, prior_rate)
        forward_log_det = jnp.sum(transformed_hyperparameters)
        return log_likelihood + log_prior + forward_log_det


def constrained_quantile(mean, std, upper_bound, quantile):
    """Quantile of the GP prediction, constrained to the upper bound.

    Args:
        mean (np.ndarray): Mean of the unconstrained GP
        std (np.ndarray): Standard deviation of the unconstrained GP
        upper_bound (float): Upper bound of the log-likelihood
        quantile (float): Confidence quantile

    Returns:
        log_likelihood (np.ndarray): Approximation of the log-likelihood
    """
    erfc_arg = (mean - upper_bound) / (jnp.sqrt(2) * std)
    erfc_term = jsp.special.erfc(erfc_arg)
    log_likelihood = jnp.where(
        erfc_arg < 5, jsp.special.erfinv(quantile * erfc_term - 1), -erfc_arg
    )
    log_likelihood = log_likelihood * jnp.sqrt(2) * std + mean
    return jnp.clip(log_likelihood, min=None, max=upper_bound)


def constrained_quantile_of_mixture(mean, std, upper_bound, quantile):
    """Constrained quantile of a mixture of GP predictions (CFBGP).

    Args:
        mean (np.ndarray): Means of the components, of shape (num_components, num_samples)
        std (np.ndarray): Standard deviations of the components, of the same shape
        upper_bound (float): Upper bound of the log-likelihood
        quantile (float): Confidence quantile

    Returns:
        log_likelihood (np.ndarray): Approximation of the log-likelihood
    """

    def objective(log_like, m, s, denominator):
        numerators = jsp.special.erfc((m - log_like) / (jnp.sqrt(2) * s))
        return 1 / m.size * jnp.sum(numerators / denominator) - quantile

    def eval_log_like(m, s):
        denominator = jsp.special.erfc((m - upper_bound) / (jnp.sqrt(2) * s))
        objective_func = partial(objective, m=m, s=s, denominator=denominator)
        solution = tfp.math.find_root_chandrupatla(
            objective_func, -1e12, upper_bound, position_tolerance=1e-4, max_iterations=1e4
        )
        return solution.estimated_root

    return jax.vmap(eval_log_like, in_axes=(1, 1))(mean, std)


def distances(x1, x2):
    """Distance Matrix between two sample sets.

    Args:
         x1 (np.ndarray): input samples
         x2 (np.ndarray): input samples

    Returns:
         dists (np.ndarray): Distance Matrix
    """
    num_dim = x1.shape[1]
    dists = x1.reshape(-1, 1, num_dim) - x2.reshape(1, -1, num_dim)
    return dists


def rbf_by_dists(dists, hyperparameters):
    """Gram Matrix of RBF Kernel.

    Args:
         dists (np.ndarray): Distance Matrix
         hyperparameters (np.ndarray): hyperparameters of kernel

    Returns:
         k_x1_x2 (np.ndarray): Gram Matrix of RBF Kernel
    """
    lengthscales = hyperparameters[:-1]
    signal_std = hyperparameters[-1]
    dist_norm = jnp.sum(dists**2 / (2 * lengthscales**2), axis=2)
    k_x1_x2 = signal_std**2 * jnp.exp(-dist_norm)
    return k_x1_x2


def rbf(x1, x2, hyperparameters):
    """Gram Matrix of RBF Kernel.

    Args:
         x1 (np.ndarray): input samples
         x2 (np.ndarray): input samples
         hyperparameters (np.ndarray): hyperparameters of kernel

    Returns:
         k_x1_x2 (np.ndarray): Gram Matrix of RBF Kernel
    """
    dists = distances(x1, x2)
    k_x1_x2 = rbf_by_dists(dists, hyperparameters)
    return k_x1_x2
