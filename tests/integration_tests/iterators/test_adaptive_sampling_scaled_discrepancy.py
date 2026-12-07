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
"""Integration test of adaptive sampling with selective simulation."""

import numpy as np

from queens.distributions.uniform import Uniform
from queens.drivers.function import Function
from queens.iterators.adaptive_sampling import AdaptiveSampling
from queens.iterators.sequential_monte_carlo_chopin import SequentialMonteCarloChopin
from queens.main import run_iterator
from queens.models.likelihoods.scaled_discrepancy import ScaledDiscrepancy
from queens.models.logpdf_gaussian_process import LogpdfGaussianProcess
from queens.models.simulation import Simulation
from queens.parameters.parameters import Parameters
from queens.schedulers.pool import Pool
from queens.utils.io import load_result

SHARED_OPTIMUM = 0.4
OWN_OPTIMA = (0.3, 0.6)
MIN_DISCREPANCY = 0.02


def discrepancy(experiment, shared, own):
    """Discrepancy of an experiment, at least MIN_DISCREPANCY."""
    own_optimum = OWN_OPTIMA[int(round(experiment))]
    return MIN_DISCREPANCY + (shared - SHARED_OPTIMUM) ** 2 + (own - own_optimum) ** 2


def experiment_inputs(samples):
    """Each experiment sees the shared parameter and its own parameter."""
    return [samples[:, [0, 1]], samples[:, [0, 2]]]


def exact_posterior_mean_and_std(scale, num_points=61):
    """Exact posterior mean and standard deviation for the given scales."""
    grid = np.linspace(0.0, 1.0, num_points)
    shared, own_0, own_1 = np.meshgrid(grid, grid, grid, indexing="ij")
    samples = np.column_stack([shared.ravel(), own_0.ravel(), own_1.ravel()])
    log_likelihood = sum(
        -0.5 * (discrepancy(k, samples[:, 0], samples[:, k + 1]) / scale[k]) ** 2
        for k in range(len(OWN_OPTIMA))
    )
    weights = np.exp(log_likelihood - log_likelihood.max())
    mean = np.average(samples, weights=weights, axis=0)
    std = np.average((samples - mean) ** 2, weights=weights, axis=0) ** (1 / 2)
    return mean, std


def test_adaptive_sampling_scaled_discrepancy(global_settings):
    """Test that selective simulation recovers the exact posterior."""
    parameters = Parameters(
        shared=Uniform(lower_bound=0, upper_bound=1),
        own_0=Uniform(lower_bound=0, upper_bound=1),
        own_1=Uniform(lower_bound=0, upper_bound=1),
    )
    # One forward model evaluation simulates one experiment: (experiment, shared, own).
    experiment_parameters = Parameters(
        experiment=Uniform(lower_bound=0, upper_bound=len(OWN_OPTIMA)),
        shared=Uniform(lower_bound=0, upper_bound=1),
        own=Uniform(lower_bound=0, upper_bound=1),
    )
    driver = Function(parameters=experiment_parameters, function=discrepancy)
    scheduler = Pool(experiment_name=global_settings.experiment_name)
    forward_model = Simulation(scheduler=scheduler, driver=driver)
    likelihood_model = ScaledDiscrepancy(forward_model, experiment_inputs, len(OWN_OPTIMA))

    num_new_samples = 6
    np.random.seed(41)
    initial_train_samples = parameters.draw_samples(2 * num_new_samples)

    logpdf_gp_model = LogpdfGaussianProcess(
        approx_type="GPMAP-I",
        num_optimizations=3,
        prior_rate=[1.0e-1, 10.0, 1.0e8],
        prior_gp_mean=-1.0,
        experiment_inputs=experiment_inputs,
        simulation_threshold=0.5,
    )

    solving_iterator = SequentialMonteCarloChopin(
        model=logpdf_gp_model,
        parameters=parameters,
        global_settings=global_settings,
        seed=42,
        waste_free=True,
        feynman_kac_model="adaptive_tempering",
        max_feval=1_000_000_000,
        num_particles=3000,
        num_rejuvenation_steps=30,
        resampling_method="residual",
        resampling_threshold=0.5,
        result_description={},
    )

    adaptive_sampling_iterator = AdaptiveSampling(
        model=logpdf_gp_model,
        parameters=parameters,
        global_settings=global_settings,
        likelihood_model=likelihood_model,
        initial_train_samples=initial_train_samples,
        solving_iterator=solving_iterator,
        num_new_samples=num_new_samples,
        num_steps=10,
    )

    run_iterator(adaptive_sampling_iterator, global_settings)

    results = load_result(global_settings.result_file(".pickle"))
    model_outputs = results["model_outputs"][-1]
    particles = results["particles"][-1]
    weights = results["weights"][-1]

    # Some experiments were left out, and the scales are simulated discrepancies.
    simulated = ~np.isnan(model_outputs)
    assert not simulated.all()
    complete = model_outputs[simulated.all(axis=1)]
    assert np.any(np.all(complete == likelihood_model.scale, axis=1))
    np.testing.assert_array_less(MIN_DISCREPANCY - 1e-12, likelihood_model.scale)

    expected_mean, expected_std = exact_posterior_mean_and_std(likelihood_model.scale)
    mean = np.average(particles, weights=weights, axis=0)
    std = np.average((particles - mean) ** 2, weights=weights, axis=0) ** (1 / 2)
    np.testing.assert_allclose(mean, expected_mean, atol=0.01)
    np.testing.assert_allclose(std, expected_std, rtol=0.1)
