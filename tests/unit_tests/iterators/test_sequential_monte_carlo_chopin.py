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
"""Unit tests for the evidence estimate of the Chopin SMC iterator."""

from unittest.mock import Mock

import numpy as np
import pytest
from scipy.stats import norm

from queens.distributions.normal import Normal
from queens.iterators.sequential_monte_carlo_chopin import SequentialMonteCarloChopin
from queens.parameters.parameters import Parameters

OBSERVATION = 1.0


def run_smc(global_settings, noise, max_feval=100_000):
    """Run the SMC for a Gaussian prior and likelihood of x."""
    model = Mock()
    model.num_evaluations = 0
    model.evaluate.side_effect = lambda samples: {
        "result": norm.logpdf(OBSERVATION, loc=samples[:, 0], scale=noise)
    }
    iterator = SequentialMonteCarloChopin(
        model=model,
        parameters=Parameters(x=Normal(mean=0.0, covariance=1.0)),
        global_settings=global_settings,
        result_description={},
        num_particles=2000,
        max_feval=max_feval,
        seed=42,
        resampling_threshold=0.5,
        resampling_method="systematic",
        feynman_kac_model="adaptive_tempering",
        num_rejuvenation_steps=9,
        waste_free=True,
    )
    iterator.pre_run()
    iterator.core_run()
    return iterator


def test_log_evidence_and_information_gain(global_settings):
    """Test the evidence and the information gain of a conjugate Gaussian."""
    iterator = run_smc(global_settings, noise=1.0)

    log_evidence, mean_log_likelihood = iterator.get_log_evidence_and_mean_log_likelihood()

    # Posterior N(1/2, 1/2): Z = N(1; 0, 2), KL = (1/2 + 1/4 - 1 + log 2) / 2.
    assert log_evidence == pytest.approx(norm.logpdf(OBSERVATION, scale=np.sqrt(2)), abs=0.03)
    information_gain = mean_log_likelihood - log_evidence
    assert information_gain == pytest.approx(0.5 * (0.75 - 1 + np.log(2)), abs=0.03)


def test_no_evidence_before_the_posterior(global_settings):
    """Test that a run stopped before the posterior gives no evidence."""
    iterator = run_smc(global_settings, noise=0.01, max_feval=0)

    assert np.isnan(iterator.get_log_evidence_and_mean_log_likelihood()).all()
