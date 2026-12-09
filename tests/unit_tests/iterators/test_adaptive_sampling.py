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
"""Unit tests for the AdaptiveSampling iterator."""

from unittest.mock import Mock

import numpy as np
import pytest

from queens.distributions.normal import Normal
from queens.iterators.adaptive_sampling import AdaptiveSampling, normalized_ess
from queens.iterators.sequential_monte_carlo_chopin import SequentialMonteCarloChopin
from queens.models.likelihoods.gaussian import Gaussian
from queens.models.likelihoods.scaled_discrepancy import ScaledDiscrepancy
from queens.models.logpdf_gaussian_process import LogpdfGaussianProcess
from queens.parameters.parameters import Parameters
from queens.utils.io import load_result


def create_adaptive_sampling_iterator(global_settings, parameters, initial_train_samples):
    """Create an AdaptiveSampling iterator with mocked models.

    The forward model output is the sample plus the sum of its entries.
    With zero observations, the training sample closest to the origin
    has the highest log likelihood.
    """
    num_parameters = parameters.num_parameters

    def evaluate_surrogate(samples):
        surrogate.num_evaluations += len(samples)
        log_likelihood = -5.0 * np.sum((samples - 0.5) ** 2, axis=1)
        return {"result": log_likelihood.reshape(-1, 1)}

    # Mock the evaluate function of the surrogate
    surrogate = Mock(num_evaluations=0, is_trained=False)
    surrogate.evaluate.side_effect = evaluate_surrogate
    surrogate.experiments_to_simulate.side_effect = lambda samples: np.ones(
        (len(samples), 1), dtype=bool
    )

    # Mock the evaluate function of the forward model, output is (num_parameters + 1)-dimensional
    forward_model = Mock()
    forward_model.evaluate.side_effect = lambda samples: {
        "result": np.column_stack((samples, samples.sum(axis=1)))
    }

    likelihood_model = Gaussian(
        forward_model=forward_model,
        observations=np.zeros(num_parameters + 1),
        noise_type="fixed_variance",
        noise_value=1.0,
    )

    solving_iterator = SequentialMonteCarloChopin(
        model=surrogate,
        parameters=parameters,
        global_settings=global_settings,
        seed=42,
        num_particles=30,
        resampling_threshold=0.8,
        resampling_method="residual",
        feynman_kac_model="adaptive_tempering",
        waste_free=True,
        num_rejuvenation_steps=3,
        max_feval=100_000,
        result_description={},
    )

    iterator = AdaptiveSampling(
        model=surrogate,
        parameters=parameters,
        global_settings=global_settings,
        likelihood_model=likelihood_model,
        initial_train_samples=initial_train_samples,
        solving_iterator=solving_iterator,
        num_new_samples=2,
        num_steps=1,
    )

    return iterator


@pytest.fixture(name="adaptive_sampling_iterator")
def fixture_adaptive_sampling_iterator(global_settings):
    """Fixture for AdaptiveSampling iterator with a single vector parameter."""
    parameters = Parameters(x=Normal(mean=[0.0, 0.0], covariance=np.eye(2)))
    initial_train_samples = np.array([[0.1, 0.2], [0.3, 0.4]])
    return create_adaptive_sampling_iterator(global_settings, parameters, initial_train_samples)


@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param(
            Parameters(x=Normal(mean=[0.0, 0.0], covariance=np.eye(2))),
            id="vector",
        ),
        pytest.param(
            Parameters(
                x=Normal(mean=[0.0, 0.0], covariance=np.eye(2)),
                y=Normal(mean=0.0, covariance=1.0),
            ),
            id="vector_and_scalar",
        ),
    ],
)
def test_adaptive_sampling_inserts_max_likelihood_sample(global_settings, parameters):
    """Insert the max-likelihood training sample for multi-dim layouts."""
    num_parameters = parameters.num_parameters
    # The first training sample is closest to the origin and has the highest log likelihood.
    initial_train_samples = np.array(
        [0.1 * np.arange(1, num_parameters + 1), 0.1 * np.arange(1, num_parameters + 1) + 0.2]
    )
    max_likelihood_sample = initial_train_samples[0]

    iterator = create_adaptive_sampling_iterator(global_settings, parameters, initial_train_samples)
    iterator.run()

    results = load_result(global_settings.result_file(".pickle"))
    final_particles = results["particles"][-1]
    final_weights = results["weights"][-1]
    assert final_particles.shape[1] == num_parameters
    assert results["x_train_new"][-1].shape == (2, num_parameters)
    assert np.isfinite(final_particles).all()
    np.testing.assert_allclose(final_weights.sum(), 1.0)

    # The max-likelihood sample must be inserted into the particle set with all entries in the
    # right fields. Waste-free SMC keeps the chain starting points, so the inserted sample
    # remains in the final particles.
    assert (final_particles == max_likelihood_sample).all(axis=1).any()


@pytest.mark.parametrize("insert", [True, False])
def test_core_run_inserts_max_likelihood_sample_if_enabled(adaptive_sampling_iterator, insert):
    """Test that the max-likelihood sample is inserted only if enabled."""
    iterator = adaptive_sampling_iterator
    iterator.num_steps = 1
    iterator.insert_max_likelihood_sample = insert
    iterator.x_train = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    iterator.y_train = np.array([[-2.0], [np.nan], [-1.0]])
    iterator.add_training_samples = Mock()
    iterator.solving_iterator = Mock(spec=SequentialMonteCarloChopin)
    iterator.solving_iterator.get_particles_and_weights.return_value = (
        np.array([[0.1, 0.2], [0.3, 0.4]]),
        np.array([0.5, 0.5]),
        np.array([0.0, 0.0]),
    )
    iterator.choose_new_samples = Mock(return_value=np.array([[0.3, 0.4]]))
    iterator.write_results = Mock(return_value=(1.0, {"prediction_error": [None]}))

    iterator.core_run()

    insert_sample = iterator.solving_iterator.insert_sample_after_resampling
    if insert:
        insert_sample.assert_called_once()
        np.testing.assert_array_equal(insert_sample.call_args.args[0], [0.5, 0.6])
    else:
        insert_sample.assert_not_called()
    iterator.solving_iterator.core_run.assert_called_once()


def test_filter_failed_evaluations_some_failures(adaptive_sampling_iterator):
    """Test _filter_failed_evaluations when some evaluations fail."""
    # Set up test data with some NaN values (row 1 has NaN)
    adaptive_sampling_iterator.x_train = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    adaptive_sampling_iterator.model_outputs = np.array(
        [[1.0, 2.0, 3.0], [np.nan, 5.0, 6.0], [7.0, 8.0, 9.0]]
    )
    adaptive_sampling_iterator.x_train_new = np.array([[0.3, 0.4], [0.5, 0.6]])

    # Run the method
    adaptive_sampling_iterator._filter_failed_evaluations()  # pylint: disable=protected-access

    # Verify successful evaluations remain (rows 0 and 2)
    expected_x_train = np.array([[0.1, 0.2], [0.5, 0.6]])
    expected_model_outputs = np.array([[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]])

    np.testing.assert_array_equal(adaptive_sampling_iterator.x_train, expected_x_train)
    np.testing.assert_array_equal(adaptive_sampling_iterator.model_outputs, expected_model_outputs)

    # Verify failed evaluations were stored (row 1)
    expected_x_train_failed = np.array([[0.3, 0.4]])
    expected_model_outputs_failed = np.array([[np.nan, 5.0, 6.0]])

    np.testing.assert_array_equal(
        adaptive_sampling_iterator.x_train_failed, expected_x_train_failed
    )
    np.testing.assert_array_equal(
        adaptive_sampling_iterator.model_outputs_failed, expected_model_outputs_failed
    )


def test_filter_failed_evaluations_all_failures(adaptive_sampling_iterator):
    """Test _filter_failed_evaluations when all evaluations fail."""
    # Set up test data with all NaN values
    adaptive_sampling_iterator.x_train = np.array([[0.1, 0.2], [0.3, 0.4]])
    adaptive_sampling_iterator.model_outputs = np.array([[np.nan, 2.0, 3.0], [4.0, np.nan, 6.0]])
    adaptive_sampling_iterator.x_train_new = np.array([[0.1, 0.2], [0.3, 0.4]])

    # Run the method
    adaptive_sampling_iterator._filter_failed_evaluations()  # pylint: disable=protected-access

    # Verify all evaluations were filtered out
    assert adaptive_sampling_iterator.x_train.shape[0] == 0
    assert adaptive_sampling_iterator.model_outputs.shape[0] == 0

    # Verify all failed evaluations were stored
    expected_x_train_failed = np.array([[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_array_equal(
        adaptive_sampling_iterator.x_train_failed, expected_x_train_failed
    )
    assert adaptive_sampling_iterator.model_outputs_failed.shape[0] == 2


def test_filter_failed_evaluations_multiple_calls(adaptive_sampling_iterator):
    """Test _filter_failed_evaluations across multiple calls."""
    # First call with one failure
    adaptive_sampling_iterator.x_train = np.array([[0.1, 0.2], [0.3, 0.4]])
    adaptive_sampling_iterator.model_outputs = np.array([[np.nan, 2.0, 3.0], [4.0, 5.0, 6.0]])
    adaptive_sampling_iterator.x_train_new = np.array([[0.1, 0.2], [0.3, 0.4]])

    adaptive_sampling_iterator._filter_failed_evaluations()  # pylint: disable=protected-access

    # Verify first filtering
    assert adaptive_sampling_iterator.x_train_failed.shape[0] == 1
    np.testing.assert_array_equal(adaptive_sampling_iterator.x_train_failed, [[0.1, 0.2]])

    # Second call with another failure
    adaptive_sampling_iterator.x_train = np.array([[0.3, 0.4], [0.5, 0.6]])
    adaptive_sampling_iterator.model_outputs = np.array([[4.0, 5.0, 6.0], [7.0, np.nan, 9.0]])
    adaptive_sampling_iterator.x_train_new = np.array([[0.5, 0.6]])

    adaptive_sampling_iterator._filter_failed_evaluations()  # pylint: disable=protected-access

    # Verify failed evaluations were accumulated
    assert adaptive_sampling_iterator.x_train_failed.shape[0] == 2
    expected_x_train_failed = np.array([[0.1, 0.2], [0.5, 0.6]])
    np.testing.assert_array_equal(
        adaptive_sampling_iterator.x_train_failed, expected_x_train_failed
    )


def test_core_run_plots_latest_iteration_after_restart(adaptive_sampling_iterator):
    """Test that a restarted run plots the latest stored iteration."""
    adaptive_sampling_iterator.num_steps = 1
    adaptive_sampling_iterator.eval_log_likelihood = Mock(return_value=np.array([0.0, 0.0]))
    adaptive_sampling_iterator.model.initialize = Mock()
    adaptive_sampling_iterator.solving_iterator = Mock(spec=SequentialMonteCarloChopin)
    adaptive_sampling_iterator.solving_iterator.get_particles_and_weights.return_value = (
        np.array([[0.1, 0.2], [0.3, 0.4]]),
        np.array([0.5, 0.5]),
        np.array([0.0, 0.0]),
    )
    adaptive_sampling_iterator.choose_new_samples = Mock(return_value=np.array([[0.3, 0.4]]))
    # Restart after two iterations: write_results appends the first step of this run to them.
    num_previous_iterations = 2
    results = {"particles": [np.empty((2, 2))] * (num_previous_iterations + 1)}
    adaptive_sampling_iterator.write_results = Mock(return_value=(1.0, results))
    adaptive_sampling_iterator.visualization = Mock()

    adaptive_sampling_iterator.core_run()

    # The first step of this run is stored at index 2, not 0.
    adaptive_sampling_iterator.visualization.plot.assert_called_once_with(
        results,
        num_previous_iterations,
        adaptive_sampling_iterator.parameters,
        global_settings=adaptive_sampling_iterator.global_settings,
    )


def test_add_training_samples(adaptive_sampling_iterator):
    """Test that the surrogate is trained on successful contributions."""
    iterator = adaptive_sampling_iterator
    iterator.x_train = np.array([[0.5, 0.6]])
    iterator.model_outputs = np.array([[1.0, 2.0, 3.0]])
    iterator.model.experiments_to_simulate.return_value = np.ones((2, 1), dtype=bool)
    likelihood_model = Mock()
    likelihood_model.failed_samples.side_effect = lambda outputs: np.isnan(outputs).any(axis=1)
    iterator.likelihood_model = likelihood_model
    likelihood_model.evaluate_experiments.return_value = np.array(
        [[4.0, 5.0, 6.0], [np.nan, 5.0, 6.0]]
    )
    likelihood_model.update_from_training_data.side_effect = lambda x, outputs, surrogate: outputs
    likelihood_model.shifted_log_likelihood_contributions.return_value = np.array([[-1.0], [-2.0]])
    likelihood_model.shifted_log_likelihood_upper_bound.return_value = 0.0

    iterator.add_training_samples()

    np.testing.assert_array_equal(iterator.x_train, [[0.5, 0.6], [0.1, 0.2]])
    np.testing.assert_array_equal(iterator.x_train_failed, [[0.3, 0.4]])
    np.testing.assert_array_equal(
        likelihood_model.shifted_log_likelihood_contributions.call_args.args[0],
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    )
    np.testing.assert_array_equal(iterator.y_train, [[-1.0], [-2.0]])
    iterator.model.initialize.assert_called_once()


def test_prediction_error(adaptive_sampling_iterator):
    """Test the prediction errors at the new samples that were simulated."""
    iterator = adaptive_sampling_iterator
    iterator.x_train = np.array([[0.5, 0.6]])
    iterator.model_outputs = np.ones((1, 3))
    iterator.x_train_new = np.array([[0.1, 0.2], [0.3, 0.4], [0.7, 0.8], [0.9, 1.0]])
    iterator.model.is_trained = True
    iterator.model.contribution_mean_and_std.return_value = (
        np.array([[-0.4, -1.0, -1.5], [0.0, 0.0, 0.0], [-1.2, -3.0, -3.0], [0.0, 0.0, 0.0]]),
        np.ones((4, 3)),
    )
    likelihood_model = Mock()
    likelihood_model.failed_samples.side_effect = lambda outputs: np.isinf(outputs).any(axis=1)
    iterator.likelihood_model = likelihood_model
    # Sample 1 fails, sample 2 simulates one experiment, sample 3 none.
    likelihood_model.evaluate_experiments.return_value = np.array(
        [[1.0, 1.0, 1.0], [np.inf, 1.0, 1.0], [1.0, np.nan, np.nan], [np.nan, np.nan, np.nan]]
    )
    likelihood_model.update_from_training_data.side_effect = lambda x, outputs, surrogate: outputs
    likelihood_model.shifted_log_likelihood_contributions.return_value = np.array(
        [
            [-1.0, -1.0, -1.0],
            [-0.5, -1.0, -2.0],
            [-0.2, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
        ]
    )
    likelihood_model.shifted_log_likelihood_upper_bound.return_value = 0.0

    iterator.add_training_samples()

    np.testing.assert_allclose(iterator.prediction_error, [-0.6, 1.0])
    assert iterator.prediction_ess == pytest.approx(normalized_ess(np.array([-0.6, 1.0])))


def test_normalized_ess():
    """Test the normalized effective sample size."""
    assert normalized_ess(np.array([])) == 1.0
    assert normalized_ess(np.full(4, 0.3)) == pytest.approx(1.0)
    assert normalized_ess(np.array([0.0, -np.inf, -np.inf, -np.inf])) == pytest.approx(0.25)


def test_conditional_ess():
    """Test the normalized ESS of particles that already carry weights."""
    previous_weights = np.array([0.5, 0.3, 0.2, 0.0])
    # Incremental weights that even out the previous weights still lower the ESS.
    evening_out = -np.log([0.5, 0.3, 0.2, 1.0])
    assert normalized_ess(evening_out, previous_weights) == pytest.approx(9 / (2 + 10 / 3 + 5))
    # Constant incremental weights where the previous weights are positive leave it at 1.
    assert normalized_ess(np.array([1.0, 1.0, 1.0, 50.0]), previous_weights) == pytest.approx(1.0)
    # A shift of a standard normal by delta gives exp(-delta^2).
    x = np.linspace(-10.0, 10.0, 2001)
    delta = 0.5
    assert normalized_ess(delta * x, np.exp(-0.5 * x**2)) == pytest.approx(np.exp(-(delta**2)))


def test_posterior_change_ess(adaptive_sampling_iterator):
    """Test the posterior change by the update of the surrogate."""
    iterator = adaptive_sampling_iterator
    iterator.particles = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    iterator.weights = np.array([0.5, 0.3, 0.2])
    iterator.x_train_new = np.array([[0.7, 0.8]])
    iterator.model.is_trained = True
    iterator.model.contribution_mean_and_std.return_value = (np.zeros((1, 1)), np.ones((1, 1)))
    before, after = np.array([-1.0, -2.0, -3.0]), np.array([-1.0, -1.0, -1.0])
    iterator.model.evaluate.side_effect = [{"result": before}, {"result": after}]
    likelihood_model = Mock()
    likelihood_model.failed_samples.side_effect = lambda outputs: np.isnan(outputs).any(axis=1)
    likelihood_model.evaluate_experiments.return_value = np.ones((1, 3))
    likelihood_model.update_from_training_data.side_effect = lambda x, outputs, surrogate: outputs
    likelihood_model.shifted_log_likelihood_contributions.return_value = np.array([[-1.0]])
    likelihood_model.shifted_log_likelihood_upper_bound.return_value = 0.0
    iterator.likelihood_model = likelihood_model

    iterator.add_training_samples()

    # The particles are evaluated before and after the training.
    assert iterator.model.evaluate.call_count == 2
    iterator.model.initialize.assert_called_once()
    assert iterator.posterior_change_ess == pytest.approx(
        normalized_ess(after - before, iterator.weights)
    )
    assert iterator.posterior_change_ess < 1.0


def test_no_posterior_change_without_trained_surrogate(adaptive_sampling_iterator):
    """Test that the first step has no posterior change."""
    iterator = adaptive_sampling_iterator
    iterator.particles = np.array([[0.1, 0.2]])
    iterator.weights = np.array([1.0])
    likelihood_model = Mock()
    likelihood_model.failed_samples.side_effect = lambda outputs: np.isnan(outputs).any(axis=1)
    likelihood_model.evaluate_experiments.return_value = np.ones((2, 3))
    likelihood_model.update_from_training_data.side_effect = lambda x, outputs, surrogate: outputs
    likelihood_model.shifted_log_likelihood_contributions.return_value = np.array([[-1.0], [-2.0]])
    likelihood_model.shifted_log_likelihood_upper_bound.return_value = 0.0
    iterator.likelihood_model = likelihood_model

    iterator.add_training_samples()

    assert iterator.posterior_change_ess is None
    iterator.model.evaluate.assert_not_called()


def test_ess_converged(adaptive_sampling_iterator):
    """Test that the given criteria must be met in two consecutive steps."""
    iterator = adaptive_sampling_iterator

    def converged(posterior_change_ess, prediction_ess):
        results = {"posterior_change_ess": posterior_change_ess, "prediction_ess": prediction_ess}
        return iterator.ess_converged(results)

    assert not converged([0.9, 0.9], [0.9, 0.9])  # no criterion given

    iterator.posterior_change_ess_criterion = 0.8
    assert converged([0.5, 0.9, 0.9], [None, 0.9, 0.1])
    assert not converged([0.9], [0.9])
    assert not converged([None, 0.9], [None, 0.9])
    assert not converged([0.9, 0.7], [0.9, 0.9])

    iterator.prediction_ess_criterion = 0.5
    assert converged([0.9, 0.9], [0.6, 1.0])
    assert not converged([0.9, 0.9], [0.6, 0.4])


def mock_steps(iterator, cs_div, results):
    """Mock everything in core_run except the stopping."""
    iterator.x_train = np.array([[0.1, 0.2]])
    iterator.y_train = np.array([[-1.0]])
    iterator.add_training_samples = Mock()
    iterator.solving_iterator = Mock(spec=SequentialMonteCarloChopin)
    iterator.solving_iterator.get_particles_and_weights.return_value = (
        np.array([[0.1, 0.2], [0.3, 0.4]]),
        np.array([0.5, 0.5]),
        np.array([0.0, 0.0]),
    )
    iterator.choose_new_samples = Mock(return_value=np.array([[0.3, 0.4]]))
    iterator.write_results = Mock(return_value=(cs_div, results))


def test_core_run_stops_by_ess(adaptive_sampling_iterator):
    """Test that the sampling stops once the ESS criteria are met."""
    iterator = adaptive_sampling_iterator
    iterator.num_steps = 5
    iterator.posterior_change_ess_criterion = 0.8
    iterator.prediction_ess_criterion = 0.5
    results = {"posterior_change_ess": [0.9, 0.95], "prediction_ess": [0.6, 0.7]}
    mock_steps(iterator, 1.0, results)

    iterator.core_run()

    iterator.write_results.assert_called_once()
    np.testing.assert_array_equal(iterator.particles, [[0.1, 0.2], [0.3, 0.4]])


def test_core_run_without_cs_div_criterion(adaptive_sampling_iterator):
    """Test that a disabled CS divergence does not stop the sampling."""
    iterator = adaptive_sampling_iterator
    iterator.num_steps = 3
    iterator.cs_div_criterion = None
    mock_steps(iterator, 0.0, {"posterior_change_ess": [], "prediction_ess": []})

    iterator.core_run()

    assert iterator.write_results.call_count == 3


def test_map_noise_from_all_successful_outputs(global_settings, default_parameters_uniform_2d):
    """Test that the MAP noise is estimated from all successful outputs."""
    observations = np.array([1.0, 2.0, 3.0])
    forward_model = Mock()
    forward_model.evaluate.return_value = {
        "result": np.array([[1.5, 2.0, 3.0], [np.nan, 2.0, 3.0]])
    }
    likelihood_model = Gaussian(forward_model, observations, noise_type="MAP_jeffrey_variance")
    model = Mock(is_trained=False)
    model.experiments_to_simulate.return_value = np.ones((2, 1), dtype=bool)
    iterator = AdaptiveSampling(
        model=model,
        parameters=default_parameters_uniform_2d,
        global_settings=global_settings,
        likelihood_model=likelihood_model,
        initial_train_samples=np.array([[0.3, 0.4], [0.5, 0.6]]),
        solving_iterator=Mock(spec=SequentialMonteCarloChopin),
        num_new_samples=2,
        num_steps=1,
    )
    # State of the second step: one earlier output.
    iterator.x_train = np.array([[0.1, 0.2]])
    iterator.model_outputs = np.array([[1.0, 3.0, 3.0]])

    iterator.add_training_samples()

    expected = Gaussian(Mock(), observations, noise_type="MAP_jeffrey_variance")
    expected.update_covariance(np.array([[1.0, 3.0, 3.0], [1.5, 2.0, 3.0]]))
    np.testing.assert_allclose(
        likelihood_model.normal_distribution.covariance, expected.normal_distribution.covariance
    )
    assert np.isfinite(iterator.y_train).all()


def experiment_inputs(samples):
    """Experiment k sees the shared first input and its own input k + 1."""
    return [samples[:, [0, k + 1]] for k in range(3)]


def discrepancy_of(stacked):
    """|shared - 1| + |own - k| for experiment k; NaN if shared < 0."""
    discrepancy = np.abs(stacked[:, 1] - 1.0) + np.abs(stacked[:, 2] - stacked[:, 0])
    return np.where(stacked[:, 1] < 0, np.nan, discrepancy)


def test_add_training_samples_selectively(global_settings, default_parameters_uniform_2d):
    """Test selective simulation and completing the most likely sample."""
    forward_model = Mock()
    forward_model.evaluate.side_effect = lambda stacked: {"result": discrepancy_of(stacked)}
    likelihood_model = ScaledDiscrepancy(forward_model, experiment_inputs, 3)
    model = Mock(spec=LogpdfGaussianProcess)
    iterator = AdaptiveSampling(
        model=model,
        parameters=default_parameters_uniform_2d,
        global_settings=global_settings,
        likelihood_model=likelihood_model,
        initial_train_samples=np.array(
            [[2.0, 0.0, 1.0, 2.0], [1.5, 0.0, 1.0, 2.0], [-1.0, 0.0, 1.0, 2.0]]
        ),
        solving_iterator=Mock(spec=SequentialMonteCarloChopin),
        num_new_samples=2,
        num_steps=1,
    )
    iterator.x_train = np.empty((0, 4))
    iterator.x_train_failed = np.empty((0, 4))

    # Step 1: everything is simulated; the simulations of the third sample fail.
    model.is_trained = False
    model.experiments_to_simulate.return_value = np.ones((3, 3), dtype=bool)
    iterator.add_training_samples()
    np.testing.assert_array_equal(iterator.x_train_failed, [[-1.0, 0.0, 1.0, 2.0]])
    np.testing.assert_allclose(likelihood_model.scale, [0.5, 0.5, 0.5])
    assert np.argmax(iterator.y_train[:, 0]) == 1

    # Step 2: the surrogate selects experiment 2 of the first new sample only. Its simulation is
    # better than all others, which makes this sample the most likely one (its predictions count
    # like the best simulations), so its experiments 0 and 1 are simulated for the scales.
    forward_model.evaluate.reset_mock()
    model.is_trained = True
    model.experiments_to_simulate.return_value = np.array([[False, False, True], [False] * 3])
    predicted = np.array([[1.0] * 3, [0.5] * 3, [0.1, 0.1, 0.25], [2.0] * 3])
    model.contribution_mean_and_std.return_value = (-0.5 * (predicted / 0.5) ** 2, None)
    iterator.x_train_new = np.array([[1.0, 0.25, 1.25, 2.25], [3.0, 0.0, 1.0, 2.0]])
    iterator.add_training_samples()

    assert forward_model.evaluate.call_count == 2
    np.testing.assert_allclose(iterator.model_outputs[2], [0.25, 0.25, 0.25])
    assert np.isnan(iterator.model_outputs[3]).all()
    np.testing.assert_allclose(likelihood_model.scale, [0.25, 0.25, 0.25])
    assert np.nanargmax(iterator.y_train[:, 0]) == 2 and np.isnan(iterator.y_train[3, 0])
    contributions = model.initialize.call_args.args[1]
    assert np.isnan(contributions[3]).all() and np.isfinite(contributions[:3]).all()

    # Step 3: the new sample looks best, but the simulations that complete it fail, so it is
    # dropped and the scales stay.
    forward_model.evaluate.reset_mock()
    forward_model.evaluate.side_effect = lambda stacked: {
        "result": np.where(stacked[:, 0] == 0, np.nan, discrepancy_of(stacked))
    }
    model.experiments_to_simulate.return_value = np.array([[False, False, True]])
    predicted = np.vstack([predicted, [0.05, 0.05, 0.1]])
    model.contribution_mean_and_std.return_value = (-0.5 * (predicted / 0.25) ** 2, None)
    iterator.x_train_new = np.array([[1.0, 0.1, 1.1, 2.1]])
    iterator.add_training_samples()

    assert forward_model.evaluate.call_count == 2
    np.testing.assert_array_equal(iterator.x_train_failed[-1], [1.0, 0.1, 1.1, 2.1])
    assert iterator.x_train.shape[0] == 4 and not np.isinf(iterator.model_outputs).any()
    np.testing.assert_allclose(likelihood_model.scale, [0.25, 0.25, 0.25])


def adaptive_sampling_of(likelihood_model, model, initial_train_samples, parameters, settings):
    """Adaptive sampling with real likelihood and surrogate, no solver."""
    iterator = AdaptiveSampling(
        model=model,
        parameters=parameters,
        global_settings=settings,
        likelihood_model=likelihood_model,
        initial_train_samples=initial_train_samples,
        solving_iterator=Mock(spec=SequentialMonteCarloChopin),
        num_new_samples=2,
        num_steps=1,
    )
    iterator.x_train = np.empty((0, initial_train_samples.shape[1]))
    iterator.x_train_failed = np.empty((0, initial_train_samples.shape[1]))
    return iterator


def test_scaled_discrepancy_with_plain_surrogate(global_settings, default_parameters_uniform_2d):
    """Test that a plain surrogate simulates everything and drops failures."""
    forward_model = Mock()
    forward_model.evaluate.side_effect = lambda stacked: {"result": discrepancy_of(stacked)}
    likelihood_model = ScaledDiscrepancy(forward_model, experiment_inputs, 3)
    samples = np.random.default_rng(0).uniform(0.0, 2.0, size=(8, 4))
    samples[0, 0] = -1.0  # fails
    iterator = adaptive_sampling_of(
        likelihood_model,
        LogpdfGaussianProcess("GPMAP-I"),
        samples,
        default_parameters_uniform_2d,
        global_settings,
    )

    iterator.add_training_samples()

    np.testing.assert_array_equal(iterator.x_train_failed, samples[:1])
    assert np.isfinite(iterator.model_outputs).all()
    fit = iterator.model.fits[0]
    assert fit.x_train.shape[0] == 7
    np.testing.assert_allclose(
        (fit.y_train[:, 0] + iterator.model.prior_gp_mean) * fit.scaler_y, iterator.y_train[:, 0]
    )


def test_gaussian_with_additive_surrogate(global_settings, default_parameters_uniform_2d):
    """Test a Gaussian likelihood as the single experiment of the surrogate."""
    forward_model = Mock()
    forward_model.evaluate.side_effect = lambda samples: {"result": samples}
    likelihood_model = Gaussian(
        forward_model=forward_model,
        observations=np.array([0.5, 0.5]),
        noise_type="fixed_variance",
        noise_value=0.1,
    )
    samples = np.random.default_rng(0).uniform(size=(8, 2))
    iterator = adaptive_sampling_of(
        likelihood_model,
        LogpdfGaussianProcess("GPMAP-I", experiment_inputs=lambda x: [x]),
        samples,
        default_parameters_uniform_2d,
        global_settings,
    )

    iterator.add_training_samples()

    assert len(iterator.model.fits) == 1
    np.testing.assert_allclose(
        iterator.y_train[:, 0], likelihood_model.shifted_log_likelihood_contributions(samples)[:, 0]
    )
