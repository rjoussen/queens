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
"""Unit tests for the scaled-discrepancy likelihood."""

from unittest.mock import Mock

import numpy as np
import pytest

from queens.models.likelihoods.scaled_discrepancy import ScaledDiscrepancy

# Discrepancies of three samples for two experiments. The second sample has the smallest geometric
# mean; under its own scales (2, 1) it is the most likely one.
DISCREPANCIES = np.array([[1.0, 4.0], [2.0, 1.0], [3.0, 3.0]])


def experiment_inputs(samples):
    """Experiment k sees the shared first input and its own input k + 1."""
    return [samples[:, [0, k + 1]] for k in range(samples.shape[1] - 1)]


def discrepancy_of(stacked):
    """Discrepancy of experiment k: |shared - 1| + |own - k|."""
    experiment = stacked[:, 0]
    return np.abs(stacked[:, 1] - 1.0) + np.abs(stacked[:, 2] - experiment)


def two_discrepancies_of(stacked):
    """Two outputs per experiment: the discrepancy and twice it."""
    discrepancy = discrepancy_of(stacked)
    return np.column_stack([discrepancy, 2.0 * discrepancy])


def likelihood_of(num_experiments=2, **kwargs):
    """Likelihood for the scales and the log-likelihood only."""
    return ScaledDiscrepancy(Mock(), experiment_inputs, num_experiments, **kwargs)


@pytest.fixture(name="likelihood")
def fixture_likelihood():
    """Likelihood with three experiments and a mocked forward model."""
    forward_model = Mock()
    forward_model.evaluate.side_effect = lambda stacked: {"result": discrepancy_of(stacked)}
    return ScaledDiscrepancy(forward_model, experiment_inputs, num_experiments=3)


def test_observations():
    """Test that the observations are vanishing discrepancies."""
    likelihood = likelihood_of(num_experiments=3, num_outputs_per_experiment=2)
    np.testing.assert_array_equal(likelihood.observations, np.zeros(6))
    assert likelihood.num_discrepancies == 6


def test_update_scale_fixed_point():
    """Test that the scales are the discrepancies of the most likely sample."""
    likelihood = likelihood_of()
    likelihood.update_scale(None, DISCREPANCIES)
    np.testing.assert_array_equal(likelihood.scale, [2.0, 1.0])


def test_updated_parameters():
    """Test that the scales and the best sample are stored."""
    likelihood = likelihood_of()
    samples = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    likelihood.update_scale(samples, DISCREPANCIES)
    parameters = likelihood.updated_parameters()
    np.testing.assert_array_equal(parameters["scale"], [2.0, 1.0])
    np.testing.assert_array_equal(parameters["best_sample"], [0.3, 0.4])


def test_scale_with_several_fixed_points():
    """Test that the geometric mean selects among several fixed points."""
    discrepancies = np.array(
        [
            [3.2, 10.4, 4.7, 3.0, 3.9, 3.8, 38.3, 4.5],
            [10.3, 9.2, 4.1, 3.1, 2.6, 9.3, 6.6, 59.5],
        ]
    )
    # Each sample is the most likely one under its own scales.
    assert np.sum((discrepancies[1] / discrepancies[0]) ** 2) > 8
    assert np.sum((discrepancies[0] / discrepancies[1]) ** 2) > 8
    for order in [[0, 1], [1, 0]]:
        likelihood = likelihood_of(num_experiments=8)
        likelihood.update_scale(None, discrepancies[order])
        np.testing.assert_array_equal(likelihood.scale, discrepancies[0])


def test_shifted_log_likelihood():
    """Test the log-likelihood, its zero and its upper bound."""
    likelihood = likelihood_of()
    likelihood.update_scale(None, DISCREPANCIES)
    np.testing.assert_allclose(
        likelihood.shifted_log_likelihood(DISCREPANCIES),
        -0.5 * np.sum((DISCREPANCIES / [2.0, 1.0]) ** 2, axis=1),
    )
    np.testing.assert_array_equal(likelihood.shifted_log_likelihood(np.zeros((1, 2))), [0.0])
    assert likelihood.shifted_log_likelihood_upper_bound() == 0.0


def test_shifted_log_likelihood_contributions():
    """Test that the contributions add up and can be inverted."""
    likelihood = likelihood_of()
    likelihood.update_scale(None, DISCREPANCIES)
    contributions = likelihood.shifted_log_likelihood_contributions(DISCREPANCIES)
    np.testing.assert_allclose(contributions, -0.5 * (DISCREPANCIES / [2.0, 1.0]) ** 2)
    np.testing.assert_allclose(
        contributions.sum(axis=1), likelihood.shifted_log_likelihood(DISCREPANCIES)
    )
    np.testing.assert_allclose(
        likelihood.discrepancies_from_contributions(contributions), DISCREPANCIES
    )


def test_scale_factor():
    """Test that the scale factor c divides the log-likelihood by c^2."""
    likelihood = likelihood_of()
    likelihood.update_scale(None, DISCREPANCIES)
    wide = likelihood_of(scale_factor=2.0)
    wide.update_scale(None, DISCREPANCIES)
    np.testing.assert_allclose(
        wide.shifted_log_likelihood(DISCREPANCIES),
        likelihood.shifted_log_likelihood(DISCREPANCIES) / 4,
    )


@pytest.mark.parametrize("exponent", [1.0, 2.0, 3.0])
def test_exponent(exponent):
    """Test the loss of exponent q, its inverse and the fixed point."""
    likelihood = likelihood_of(exponent=exponent)
    likelihood.update_scale(None, DISCREPANCIES)
    np.testing.assert_array_equal(likelihood.scale, [2.0, 1.0])
    contributions = likelihood.shifted_log_likelihood_contributions(DISCREPANCIES)
    np.testing.assert_allclose(
        contributions, -((DISCREPANCIES / [2.0, 1.0]) ** exponent) / exponent
    )
    np.testing.assert_allclose(
        likelihood.discrepancies_from_contributions(contributions), DISCREPANCIES
    )
    log_likelihood = likelihood.shifted_log_likelihood(DISCREPANCIES)
    assert np.argmax(log_likelihood) == 1
    with pytest.raises(ValueError, match="exponent"):
        likelihood_of(exponent=0.0)


def test_fixed_scale():
    """Test that update_scale keeps fixed scales (times the factor)."""
    likelihood = likelihood_of(scale_factor=2.0, fixed_scale=[0.5, 0.25])
    likelihood.update_scale(None, DISCREPANCIES)
    np.testing.assert_array_equal(likelihood.scale, [1.0, 0.5])
    with pytest.raises(ValueError, match="fixed scales"):
        likelihood_of(fixed_scale=[1.0, 0.0])


@pytest.mark.parametrize("exponent", [1.0, 2.0])
def test_partly_fixed_scale(exponent):
    """Test that the fixed scales enter the choice of the best sample."""
    # The first scale is fixed at 1. The first sample has the smallest updated discrepancy, but
    # the second one has the maximum profile likelihood.
    discrepancies = np.array([[3.0, 0.5], [1.0, 1.0], [1.0, 2.0]])
    likelihood = likelihood_of(exponent=exponent, scale_factor=2.0, fixed_scale=[1.0, np.nan])
    assert likelihood.scale is None

    likelihood.update_scale(None, discrepancies)

    np.testing.assert_array_equal(likelihood.scale, [2.0, 2.0])
    # The best sample is the most likely one under its own scales.
    likelihood.scale = likelihood.scale / 2.0
    assert np.argmax(likelihood.shifted_log_likelihood(discrepancies)) == 1


def test_invalid_discrepancies():
    """Test that negative and vanishing discrepancies are rejected."""
    likelihood = likelihood_of()
    with pytest.raises(ValueError, match="negative"):
        likelihood.update_scale(None, [[1.0, -1.0]])
    with pytest.raises(ValueError, match="vanishing"):
        likelihood.update_scale(None, [[0.0, 1.0], [2.0, 2.0]])
    with pytest.raises(ValueError, match="update_scale"):
        likelihood.shifted_log_likelihood(DISCREPANCIES)


def test_evaluate_experiments(likelihood):
    """Test that only selected experiments are simulated, in one call."""
    samples = np.array([[1.0, 0.5, 1.0, 2.0], [2.0, 0.0, 1.5, 2.0]])
    simulate = np.array([[True, False, True], [False, True, False]])

    discrepancies = likelihood.evaluate_experiments(samples, simulate)

    likelihood.forward_model.evaluate.assert_called_once()
    stacked = likelihood.forward_model.evaluate.call_args.args[0]
    np.testing.assert_array_equal(stacked, [[0, 1.0, 0.5], [2, 1.0, 2.0], [1, 2.0, 1.5]])
    np.testing.assert_array_equal(np.isnan(discrepancies), ~simulate)
    np.testing.assert_allclose(discrepancies[simulate], [0.5, 0.0, 1.5])


def test_experiments_with_different_numbers_of_inputs():
    """Test that experiments with different numbers of inputs are rejected."""
    forward_model = Mock()
    likelihood = ScaledDiscrepancy(
        forward_model, lambda samples: [samples[:, :1], samples], num_experiments=2
    )
    with pytest.raises(ValueError, match=r"\[1, 2\] inputs"):
        likelihood.evaluate_experiments(np.zeros((2, 2)), [[True], [True]])
    forward_model.evaluate.assert_not_called()


def test_evaluate_all_experiments_with_one_column(likelihood):
    """Test that one column of the selection applies to all experiments."""
    samples = np.array([[1.0, 0.5, 1.0, 2.0], [2.0, 0.0, 1.5, 2.0]])
    discrepancies = likelihood.evaluate_experiments(samples, [[True], [False]])
    np.testing.assert_allclose(discrepancies[0], [0.5, 0.0, 0.0])
    assert np.isnan(discrepancies[1]).all()


def test_evaluate_nothing(likelihood):
    """Test that nothing is simulated without selected experiments."""
    discrepancies = likelihood.evaluate_experiments(np.zeros((2, 4)), np.zeros((2, 3), dtype=bool))
    likelihood.forward_model.evaluate.assert_not_called()
    assert np.isnan(discrepancies).all()


def test_scale_completes_the_most_likely_sample(likelihood):
    """Test that the most likely sample is completed first."""
    samples = np.array([[3.0, 0.0, 1.0, 2.0], [1.0, 0.25, 1.25, 2.25]])
    discrepancies = np.array([[2.0, 2.0, 2.0], [0.5, np.nan, np.nan]])
    predicted = np.array([[np.nan] * 3, [0.5, 0.1, 0.1]])  # sample 1 looks best

    discrepancies = likelihood.update_scale(samples, discrepancies, predicted)

    assert not np.isnan(discrepancies).any()
    np.testing.assert_allclose(discrepancies[1], [0.5, 0.25, 0.25])
    np.testing.assert_allclose(likelihood.scale, [0.5, 0.25, 0.25])
    likelihood.forward_model.evaluate.assert_called_once()  # only the two missing experiments


def test_scale_with_vanishing_prediction(likelihood):
    """Test that a vanishing prediction is simulated, not used as scale."""
    samples = np.array([[3.0, 0.0, 1.0, 2.0], [1.0, 0.25, 1.25, 2.25]])
    discrepancies = np.array([[2.0, 2.0, 2.0], [0.5, np.nan, np.nan]])
    predicted = np.array([[np.nan] * 3, [0.5, 0.0, 0.0]])

    discrepancies = likelihood.update_scale(samples, discrepancies, predicted)

    assert not np.isnan(discrepancies).any()
    np.testing.assert_allclose(likelihood.scale, [0.5, 0.25, 0.25])


def test_failed_simulations(likelihood):
    """Test that failed simulations are infinite and fail their sample."""
    likelihood.forward_model.evaluate.side_effect = lambda stacked: {
        "result": np.where(stacked[:, 1] < 0, np.nan, discrepancy_of(stacked))
    }
    samples = np.array([[3.0, 0.0, 1.0, 2.0], [-1.0, 0.0, 1.0, 2.0], [1.0, 0.5, 1.5, 2.5]])
    simulate = np.array([[True, True, True], [True, True, True], [True, False, False]])

    discrepancies = likelihood.evaluate_experiments(samples, simulate)

    np.testing.assert_array_equal(discrepancies[1], [np.inf] * 3)
    assert np.isnan(discrepancies[2, 1:]).all()
    np.testing.assert_array_equal(likelihood.failed_samples(discrepancies), [False, True, False])

    # Sample 1 failed, sample 2 looks best and is completed.
    discrepancies = likelihood.update_scale(samples, discrepancies, np.full((3, 3), 0.1))

    np.testing.assert_allclose(likelihood.scale, [0.5, 0.5, 0.5])
    np.testing.assert_allclose(
        likelihood.shifted_log_likelihood(discrepancies), [-24.0, -np.inf, -1.5]
    )


def test_scale_without_predictions(likelihood):
    """Test that without predictions, samples with gaps do not compete."""
    discrepancies = np.array([[2.0, 2.0, 2.0], [0.1, np.nan, np.nan]])
    likelihood.update_scale(np.zeros((2, 4)), discrepancies)
    np.testing.assert_array_equal(likelihood.scale, [2.0, 2.0, 2.0])
    likelihood.forward_model.evaluate.assert_not_called()


def test_evaluate_simulates_all_experiments(likelihood):
    """Test that evaluate simulates all experiments and sets the scales."""
    samples = np.array([[1.0, 0.5, 1.5, 2.5], [2.0, 0.0, 1.0, 2.0]])
    log_likelihood = likelihood.evaluate(samples)["result"]
    np.testing.assert_allclose(likelihood.scale, [0.5, 0.5, 0.5])
    np.testing.assert_allclose(log_likelihood, [-1.5, -6.0])


def test_several_outputs_per_experiment():
    """Test that outputs are simulated together and scaled separately."""
    forward_model = Mock()
    forward_model.evaluate.side_effect = lambda stacked: {"result": two_discrepancies_of(stacked)}
    likelihood = ScaledDiscrepancy(
        forward_model, experiment_inputs, num_experiments=3, num_outputs_per_experiment=2
    )
    samples = np.array([[3.0, 0.0, 1.0, 2.0], [1.0, 0.25, 1.25, 2.25]])
    simulate = np.array([[True, True, True], [True, False, False]])

    discrepancies = likelihood.evaluate_experiments(samples, simulate)

    np.testing.assert_allclose(discrepancies[0], [2.0, 4.0, 2.0, 4.0, 2.0, 4.0])
    np.testing.assert_allclose(discrepancies[1, :2], [0.25, 0.5])
    assert np.isnan(discrepancies[1, 2:]).all()

    predicted = np.full(discrepancies.shape, 0.1)  # sample 1 looks best
    discrepancies = likelihood.update_scale(samples, discrepancies, predicted)

    assert not np.isnan(discrepancies).any()
    np.testing.assert_allclose(likelihood.scale, [0.25, 0.5] * 3)
    np.testing.assert_allclose(likelihood.shifted_log_likelihood(discrepancies[1:]), [-3.0])


def test_update_from_training_data_asks_only_a_trained_surrogate(likelihood):
    """Test that only a trained surrogate predicts missing discrepancies."""
    samples = np.array([[3.0, 0.0, 1.0, 2.0], [1.0, 0.25, 1.25, 2.25]])
    discrepancies = np.array([[2.0, 2.0, 2.0], [0.25, np.nan, np.nan]])
    surrogate = Mock(is_trained=False)

    # Untrained: the sample with gaps does not compete, and nothing is simulated.
    outputs = likelihood.update_from_training_data(samples, discrepancies, surrogate)
    surrogate.contribution_mean_and_std.assert_not_called()
    likelihood.forward_model.evaluate.assert_not_called()
    np.testing.assert_array_equal(likelihood.scale, [2.0, 2.0, 2.0])
    assert np.isnan(outputs[1, 1:]).all()

    # Trained: sample 1 is predicted to be best, so its missing experiments are simulated.
    surrogate.is_trained = True
    predicted = np.array([[2.0, 2.0, 2.0], [0.25, 0.1, 0.1]])
    surrogate.contribution_mean_and_std.return_value = (-0.5 * (predicted / 2.0) ** 2, None)
    outputs = likelihood.update_from_training_data(samples, discrepancies, surrogate)
    np.testing.assert_allclose(outputs[1], [0.25, 0.25, 0.25])
    np.testing.assert_allclose(likelihood.scale, [0.25, 0.25, 0.25])
