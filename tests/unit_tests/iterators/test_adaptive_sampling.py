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

import logging
from unittest.mock import Mock

import numpy as np
import pytest

from queens.distributions.normal import Normal
from queens.iterators.adaptive_sampling import (
    AdaptiveSampling,
    normalized_ess,
    parameters_changed,
    posterior_change_and_noise,
    systematic_resampling,
)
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


def mocked_solving_iterator():
    """SMC iterator with two particles and their evidence."""
    solving_iterator = Mock(spec=SequentialMonteCarloChopin)
    solving_iterator.get_particles_and_weights.return_value = (
        np.array([[0.1, 0.2], [0.3, 0.4]]),
        np.array([0.5, 0.5]),
        np.array([0.0, 0.0]),
    )
    solving_iterator.get_log_evidence_and_mean_log_likelihood.return_value = (-3.0, -1.0)
    return solving_iterator


@pytest.mark.parametrize("insert", [True, False])
def test_core_run_inserts_max_likelihood_sample_if_enabled(adaptive_sampling_iterator, insert):
    """Test that the max-likelihood sample is inserted only if enabled."""
    iterator = adaptive_sampling_iterator
    iterator.num_steps = 1
    iterator.insert_max_likelihood_sample = insert
    iterator.x_train = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    iterator.y_train = np.array([[-2.0], [np.nan], [-1.0]])
    iterator.add_training_samples = Mock()
    iterator.solving_iterator = mocked_solving_iterator()
    iterator.choose_new_samples = Mock(return_value=np.array([[0.3, 0.4]]))
    iterator.write_results = Mock(return_value=(1.0, {"prediction_error": [None]}))

    iterator.core_run()

    assert (iterator.log_evidence, iterator.mean_log_likelihood) == (-3.0, -1.0)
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
    adaptive_sampling_iterator.solving_iterator = mocked_solving_iterator()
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
    contributions = np.array(
        [
            [-1.0, -1.0, -1.0],
            [-0.5, -1.0, -2.0],
            [-0.2, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
        ]
    )
    # Before and after the update of the likelihood's parameters, e.g., the scales.
    likelihood_model.shifted_log_likelihood_contributions.side_effect = [
        contributions,
        2.0 * contributions,
    ]
    likelihood_model.shifted_log_likelihood_upper_bound.return_value = 0.0

    iterator.add_training_samples()

    # The errors refer to the likelihood that the surrogate learned, before the update; the
    # surrogate learns the likelihood after the update.
    np.testing.assert_allclose(iterator.prediction_error, [-0.6, 1.0])
    assert iterator.prediction_ess == pytest.approx(normalized_ess(np.array([-0.6, 1.0])))
    np.testing.assert_array_equal(iterator.model.initialize.call_args.args[1], 2.0 * contributions)
    # The predictions at all new samples are kept, also at those that failed or were not simulated.
    np.testing.assert_array_equal(
        iterator.predicted_samples, [[0.1, 0.2], [0.3, 0.4], [0.7, 0.8], [0.9, 1.0]]
    )
    np.testing.assert_array_equal(
        iterator.predicted_contributions,
        iterator.model.contribution_mean_and_std.return_value[0],
    )
    np.testing.assert_array_equal(iterator.predicted_contribution_std, np.ones((4, 3)))


def test_parameters_changed():
    """Test the comparison of likelihood parameters."""
    before = {"scale": np.array([1.0, 2.0]), "best_sample": np.array([0.1, 0.2])}
    assert not parameters_changed(before, {key: value.copy() for key, value in before.items()})
    assert parameters_changed(before, {**before, "scale": np.array([1.0, 2.5])})
    assert parameters_changed(before, {"scale": before["scale"]})
    assert not parameters_changed({}, {})


def test_log_step_summary(adaptive_sampling_iterator, caplog):
    """Test that one log line summarizes the diagnostics of a step."""
    iterator = adaptive_sampling_iterator
    iterator.x_train = np.zeros((7, 2))
    iterator.likelihood_parameters_changed = True
    iterator.prediction_error = np.array([-0.5, 2.0])
    iterator.prediction_ess = 0.6
    iterator.log_evidence, iterator.mean_log_likelihood = -3.0, -1.0

    with caplog.at_level(logging.INFO):
        iterator.log_step_summary()

    assert caplog.messages == [
        "Step summary: 7 training samples; likelihood parameters changed: True; prediction "
        "errors: median |e| 1.25, max |e| 2 at 2 samples; prediction ESS: 0.6; energy distance "
        "change: -, noise: -; information gain: 2"
    ]


def test_normalized_ess():
    """Test the normalized effective sample size."""
    assert normalized_ess(np.array([])) == 1.0
    assert normalized_ess(np.full(4, 0.3)) == pytest.approx(1.0)
    assert normalized_ess(np.array([0.0, -np.inf, -np.inf, -np.inf])) == pytest.approx(0.25)


def test_systematic_resampling():
    """Test that the deterministic resampling follows the weights."""
    particles = np.array([[0.0], [1.0], [2.0]])
    resampled = systematic_resampling(particles, np.array([0.5, 0.0, 0.5]), 4)
    np.testing.assert_array_equal(resampled, [[0.0], [0.0], [2.0], [2.0]])


def gaussian_runs(rng, num_runs, mean=0.0, correlation=0.0, num_samples=2000):
    """Equally weighted particle sets of runs on a 2D Gaussian."""
    covariance = [[1.0, correlation], [correlation, 1.0]]
    return [
        (rng.multivariate_normal([mean, 0.0], covariance, num_samples), np.ones(num_samples))
        for _ in range(num_runs)
    ]


def test_posterior_change_and_noise():
    """Test the energy distances across and within steps."""
    rng = np.random.default_rng(1)
    before = gaussian_runs(rng, 2)

    change, noise = posterior_change_and_noise(before, gaussian_runs(rng, 2), num_samples=2000)
    assert change <= noise

    # The distances do not depend on the units of the parameters.
    def scaled(runs):
        return [(samples * np.array([1.0e3, 1.0e-2]), weights) for samples, weights in runs]

    after = gaussian_runs(rng, 2, mean=0.3)
    assert posterior_change_and_noise(
        scaled(before), scaled(after), num_samples=2000
    ) == pytest.approx(posterior_change_and_noise(before, after, num_samples=2000))

    # A shift and a change of the correlation, which leaves the marginals unchanged, are seen.
    for after in (gaussian_runs(rng, 2, mean=0.3), gaussian_runs(rng, 2, correlation=0.5)):
        change, noise = posterior_change_and_noise(before, after, num_samples=2000)
        assert change > 2 * noise


def test_converged(adaptive_sampling_iterator):
    """Test that the given criteria must be met in two consecutive steps."""
    iterator = adaptive_sampling_iterator

    def converged(prediction_ess, change, noise):
        return iterator.converged(
            {
                "prediction_ess": prediction_ess,
                "energy_distance_change": change,
                "energy_distance_noise": noise,
            }
        )

    assert not converged([0.9, 0.9], [0.1, 0.1], [0.2, 0.2])  # no criterion given

    iterator.stop_by_energy_distance = True
    assert converged([None, 0.1, 0.1], [0.5, 0.1, 0.2], [0.2, 0.2, 0.2])
    assert not converged([0.9], [0.1], [0.2])
    assert not converged([None, 0.9], [None, 0.1], [None, 0.2])
    assert not converged([0.9, 0.9], [0.1, 0.3], [0.2, 0.2])

    iterator.prediction_ess_criterion = 0.5
    assert converged([0.6, 1.0], [0.1, 0.1], [0.2, 0.2])
    assert not converged([0.6, 0.4], [0.1, 0.1], [0.2, 0.2])


def test_energy_distance_needs_two_runs(global_settings, default_parameters_uniform_2d):
    """Test that stopping by the energy distance needs two SMC runs."""
    with pytest.raises(ValueError, match="two SMC runs"):
        AdaptiveSampling(
            model=Mock(),
            parameters=default_parameters_uniform_2d,
            global_settings=global_settings,
            likelihood_model=Mock(),
            initial_train_samples=np.zeros((1, 2)),
            solving_iterator=Mock(spec=SequentialMonteCarloChopin),
            num_new_samples=1,
            num_steps=1,
            stop_by_energy_distance=True,
        )


def test_core_run_pools_smc_runs(adaptive_sampling_iterator):
    """Test that the SMC runs are pooled with equal weights."""
    iterator = adaptive_sampling_iterator
    iterator.num_smc_runs = 2
    iterator.insert_max_likelihood_sample = False
    iterator.add_training_samples = Mock()
    iterator.solving_iterator = mocked_solving_iterator()
    iterator.solving_iterator.get_particles_and_weights.side_effect = [
        (np.array([[0.1, 0.2], [0.3, 0.4]]), np.array([0.25, 0.75]), np.array([0.0, 1.0])),
        (np.array([[0.5, 0.6]]), np.array([1.0]), np.array([2.0])),
    ]
    iterator.solving_iterator.get_log_evidence_and_mean_log_likelihood.side_effect = [
        (-3.0, -1.0),
        (-5.0, -2.0),
    ]
    iterator.choose_new_samples = Mock(return_value=np.array([[0.3, 0.4]]))
    iterator.write_results = Mock(return_value=(1.0, {}))

    iterator.core_run()

    particles, weights, log_posterior, _ = iterator.write_results.call_args.args
    np.testing.assert_array_equal(particles, [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    np.testing.assert_allclose(weights, [0.125, 0.375, 0.5])
    np.testing.assert_array_equal(log_posterior, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(iterator.smc_run, [0, 0, 1])
    assert iterator.log_evidence == pytest.approx(np.log((np.exp(-3.0) + np.exp(-5.0)) / 2))
    assert iterator.mean_log_likelihood == pytest.approx(-1.5)


def test_energy_distances_in_results(adaptive_sampling_iterator, global_settings):
    """Test that the energy distances are stored from the second step on."""
    iterator = adaptive_sampling_iterator
    iterator.num_steps = 2
    iterator.num_smc_runs = 2
    iterator.cs_div_criterion = None

    iterator.run()

    results = load_result(global_settings.result_file(".pickle"))
    assert set(results["smc_run"][-1]) == {0, 1}
    assert results["energy_distance_change"][0] is None
    assert results["likelihood_parameters"] == [{}, {}]  # fixed noise
    assert len(results["predicted_contributions"]) == 2
    assert results["energy_distance_change"][1] > 0
    assert results["energy_distance_noise"][1] > 0


def mock_steps(iterator, cs_div, results):
    """Mock everything in core_run except the stopping."""
    iterator.x_train = np.array([[0.1, 0.2]])
    iterator.y_train = np.array([[-1.0]])
    iterator.add_training_samples = Mock()
    iterator.solving_iterator = mocked_solving_iterator()
    iterator.choose_new_samples = Mock(return_value=np.array([[0.3, 0.4]]))
    iterator.write_results = Mock(return_value=(cs_div, results))


def test_core_run_stops_once_converged(adaptive_sampling_iterator):
    """Test that the sampling stops once the criteria are met."""
    iterator = adaptive_sampling_iterator
    iterator.num_steps = 5
    iterator.prediction_ess_criterion = 0.5
    results = {"prediction_ess": [0.6, 0.7]}
    mock_steps(iterator, 1.0, results)

    iterator.core_run()

    iterator.write_results.assert_called_once()


def test_core_run_without_cs_div_criterion(adaptive_sampling_iterator):
    """Test that a disabled CS divergence does not stop the sampling."""
    iterator = adaptive_sampling_iterator
    iterator.num_steps = 3
    iterator.cs_div_criterion = None
    mock_steps(iterator, 0.0, {"prediction_ess": []})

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


def test_initial_training_data(global_settings, default_parameters_uniform_2d):
    """Test that known training data are used without simulating them again."""
    likelihood_model = Mock(observations=np.zeros(2))
    likelihood_model.failed_samples.side_effect = lambda outputs: np.isinf(outputs).any(axis=1)
    likelihood_model.evaluate_experiments.return_value = np.array([[1.0, 2.0]])
    likelihood_model.update_from_training_data.side_effect = lambda x, outputs, surrogate: outputs
    likelihood_model.shifted_log_likelihood_contributions.side_effect = lambda outputs: -outputs
    likelihood_model.shifted_log_likelihood_upper_bound.return_value = 0.0
    model = Mock(is_trained=False)
    model.experiments_to_simulate.return_value = np.ones((1, 1), dtype=bool)

    def create(initial_training_data):
        return AdaptiveSampling(
            model=model,
            parameters=default_parameters_uniform_2d,
            global_settings=global_settings,
            likelihood_model=likelihood_model,
            initial_train_samples=np.array([[0.5, 0.6]]),
            solving_iterator=Mock(spec=SequentialMonteCarloChopin),
            num_new_samples=1,
            num_steps=1,
            initial_training_data=initial_training_data,
        )

    known_samples = np.array([[0.1, 0.2], [0.3, 0.4]])
    iterator = create((known_samples, np.array([[0.5, np.nan], [np.inf, 1.0]])))
    iterator.add_training_samples()

    # Only the initial train samples are simulated; the known sample with a failed simulation is
    # dropped.
    np.testing.assert_array_equal(
        likelihood_model.evaluate_experiments.call_args.args[0], [[0.5, 0.6]]
    )
    np.testing.assert_array_equal(iterator.x_train, [[0.1, 0.2], [0.5, 0.6]])
    np.testing.assert_array_equal(iterator.model_outputs, [[0.5, np.nan], [1.0, 2.0]])
    model.initialize.assert_called_once()

    with pytest.raises(ValueError, match="initial_training_data"):
        create((known_samples, np.zeros((2, 3))))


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
