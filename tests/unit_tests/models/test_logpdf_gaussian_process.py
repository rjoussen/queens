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
"""Unit tests for the Gaussian process surrogate of a log-likelihood."""

import numpy as np
import pytest

from queens.models.logpdf_gaussian_process import LogpdfGaussianProcess


def contributions_of(samples):
    """Two experiments on one input each, summing to the log-likelihood."""
    return np.column_stack([-2.0 * samples[:, 0] ** 2, -((samples[:, 1] - 0.5) ** 2)])


def separate_inputs(samples):
    """Each experiment sees one of the two inputs."""
    return [samples[:, :1], samples[:, 1:]]


def test_default_sums_contributions():
    """Test that without experiment inputs, one GP learns the complete sums."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(20, 2))
    contributions = contributions_of(x_train)
    contributions[0, 1] = np.nan  # not simulated
    surrogate = LogpdfGaussianProcess("GPMAP-I")
    surrogate.initialize(x_train, contributions, 0.0)

    assert len(surrogate.fits) == 1
    fit = surrogate.fits[0]
    np.testing.assert_allclose(
        (fit.y_train[:, 0] + surrogate.prior_gp_mean) * fit.scaler_y,
        contributions[1:].sum(axis=1),
    )
    assert surrogate.experiments_to_simulate(x_train).shape == (20, 1)


def test_single_experiment_equals_default():
    """Test that one experiment with all inputs gives the default surrogate."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(20, 2))
    x_test = rng.uniform(size=(10, 2))
    log_likelihood = contributions_of(x_train).sum(axis=1)

    with_experiment = LogpdfGaussianProcess("CGPMAP-II", experiment_inputs=lambda x: [x])
    np.random.seed(1)
    with_experiment.initialize(x_train, log_likelihood[:, None], 0.0)

    default = LogpdfGaussianProcess("CGPMAP-II")
    np.random.seed(1)
    default.initialize(x_train, log_likelihood, 0.0)

    np.testing.assert_allclose(
        with_experiment.evaluate(x_test)["result"], default.evaluate(x_test)["result"], rtol=1e-10
    )


def test_experiments_with_separate_inputs():
    """Test that separate experiment inputs reproduce an additive sum."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(30, 2))
    x_test = rng.uniform(size=(10, 2))
    surrogate = LogpdfGaussianProcess("GPMAP-I", experiment_inputs=separate_inputs)
    np.random.seed(1)
    surrogate.initialize(x_train, contributions_of(x_train), 0.0)

    assert [fit.x_train.shape[1] for fit in surrogate.fits] == [1, 1]
    np.testing.assert_allclose(
        surrogate.evaluate(x_test)["result"], contributions_of(x_test).sum(axis=1), atol=1e-3
    )


def test_experiments_with_different_numbers_of_inputs():
    """Test experiments with different numbers of inputs."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(30, 2))
    x_test = rng.uniform(size=(10, 2))
    surrogate = LogpdfGaussianProcess(
        "GPMAP-I",
        experiment_inputs=lambda samples: [samples[:, :1], samples],
        simulation_threshold=0.5,
    )
    np.random.seed(1)
    surrogate.initialize(x_train, contributions_of(x_train), 0.0)

    assert [fit.x_train.shape[1] for fit in surrogate.fits] == [1, 2]
    np.testing.assert_allclose(
        surrogate.evaluate(x_test)["result"], contributions_of(x_test).sum(axis=1), atol=0.05
    )
    assert surrogate.experiments_to_simulate(x_test).shape == (10, 2)


def test_experiments_train_on_their_simulated_samples():
    """Test that each experiment trains only where it was simulated."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(30, 2))
    contributions = contributions_of(x_train)
    contributions[10:, 1] = np.nan  # experiment 1 simulated at the first 10 samples only
    surrogate = LogpdfGaussianProcess("GPMAP-I", experiment_inputs=separate_inputs)
    np.random.seed(1)
    surrogate.initialize(x_train, contributions, 0.0)

    assert [fit.x_train.shape[0] for fit in surrogate.fits] == [30, 10]


def test_experiments_to_simulate():
    """Test that all experiments are simulated first, then uncertain ones."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(30, 2))
    contributions = 50.0 * contributions_of(x_train)
    contributions[:, 1] = np.where(x_train[:, 1] < 0.5, contributions[:, 1], np.nan)
    surrogate = LogpdfGaussianProcess(
        "GPMAP-I", experiment_inputs=separate_inputs, simulation_threshold=0.5
    )
    assert not surrogate.is_trained
    assert surrogate.experiments_to_simulate(np.zeros((3, 2))).all()
    np.random.seed(1)
    surrogate.initialize(x_train, contributions, 0.0)
    assert surrogate.is_trained

    samples = np.array([[0.3, 0.2], [0.3, 1.5]])  # experiment 1 known at 0.2, unknown at 1.5
    np.testing.assert_array_equal(
        surrogate.experiments_to_simulate(samples), [[False, False], [False, True]]
    )
    surrogate.simulation_threshold = 0.0
    assert surrogate.experiments_to_simulate(samples).all()


def test_contribution_floor_and_upper_bound():
    """Test the floor of the training values and the cap of the means."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(30, 2))
    contributions = contributions_of(x_train)
    contributions[:5, 0] = -1.0e4  # a few very bad training samples
    surrogate = LogpdfGaussianProcess(
        "GPMAP-I",
        experiment_inputs=separate_inputs,
        contribution_floor=-1.0,
        contribution_upper_bound=0.0,
    )
    np.random.seed(1)
    surrogate.initialize(x_train, contributions, 0.0)

    assert surrogate.fits[0].scaler_y == pytest.approx(1.0)
    assert surrogate.fits[0].x_train.shape[0] == 30
    assert np.all(surrogate.evaluate(rng.uniform(-1.0, 2.0, size=(200, 2)))["result"] <= 0.0)


def test_several_outputs_per_experiment():
    """Test one GP per output and the simulation decision per experiment."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(30, 2))
    single = 50.0 * contributions_of(x_train)
    contributions = np.column_stack([single[:, 0], 2.0 * single[:, 0], single[:, 1], single[:, 1]])
    contributions[:, 2:] = np.where(x_train[:, 1:] < 0.5, contributions[:, 2:], np.nan)
    surrogate = LogpdfGaussianProcess("GPMAP-I", experiment_inputs=separate_inputs)
    np.random.seed(1)
    surrogate.initialize(x_train, contributions, 0.0)

    assert surrogate.num_outputs_per_experiment == 2
    assert [fit.x_train.shape for fit in surrogate.fits] == [(30, 1)] * 2 + [
        (np.sum(x_train[:, 1] < 0.5), 1)
    ] * 2

    samples = np.array([[0.3, 0.2], [0.3, 1.5]])
    _, std = surrogate.contribution_mean_and_std(samples)
    experiment_std = np.sqrt(std[:, ::2] ** 2 + std[:, 1::2] ** 2)
    surrogate.simulation_threshold = np.median(experiment_std)
    np.testing.assert_array_equal(
        surrogate.experiments_to_simulate(samples), experiment_std > surrogate.simulation_threshold
    )


def test_cfbgp_with_several_contributions():
    """Test that CFBGP pairs the hyperparameter samples of contributions."""
    rng = np.random.default_rng(0)
    x_train = rng.uniform(size=(15, 2))
    surrogate = LogpdfGaussianProcess(
        "CFBGP",
        num_hyper=5,
        hmc_burn_in=20,
        hmc_steps=20,
        experiment_inputs=separate_inputs,
    )
    np.random.seed(1)
    surrogate.initialize(x_train, contributions_of(x_train), 0.0)

    assert [fit.hyperparameters.shape for fit in surrogate.fits] == [(5, 3), (5, 3)]
    log_likelihood = surrogate.evaluate(rng.uniform(size=(4, 2)))["result"]
    assert log_likelihood.shape == (4,)
    assert np.all(np.isfinite(log_likelihood)) and np.all(log_likelihood <= surrogate.upper_bound)


def test_invalid_input():
    """Test that invalid approximation types and experiments are rejected."""
    with pytest.raises(ValueError, match="approximation type"):
        LogpdfGaussianProcess("GPMAP-III")
    surrogate = LogpdfGaussianProcess("GPMAP-I", experiment_inputs=separate_inputs)
    with pytest.raises(ValueError, match="experiments"):
        surrogate.initialize(np.zeros((3, 2)), np.zeros((3, 3)), 0.0)
