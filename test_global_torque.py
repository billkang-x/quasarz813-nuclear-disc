"""Regression checks for the independent global-torque transport closure."""
from __future__ import annotations

import model_global_torque as global_torque


def test_global_torque_mass_closure():
    for efficiency in (1.0e-4, 1.0e-3, 1.0e-2, 1.0):
        result = global_torque.run_global_torque(
            torque_efficiency=efficiency,
            stellar_retention=1.0,
            stellar_scale_pc=10.0,
        )
        assert abs(result["mass_closure_fraction"]) < 1.0e-8


def test_global_torque_is_sensitive_to_transport_efficiency():
    slow = global_torque.run_global_torque(torque_efficiency=1.0e-4)
    fast = global_torque.run_global_torque(torque_efficiency=1.0e-2)
    assert fast["m_bh_final"] > slow["m_bh_final"]
    assert fast["m_accreted_gas"] > slow["m_accreted_gas"]


def test_global_torque_fuelled_solution_is_eddington_limited():
    result = global_torque.run_global_torque(torque_efficiency=1.0e-3)
    assert result["m_accreted_gas"] > 0.0
    assert 0.99 < result["lambda_edd_final"] <= 1.01


def test_global_torque_profile_has_q_unity_where_gas_is_present():
    result = global_torque.run_global_torque(
        torque_efficiency=1.0e-3,
        stellar_retention=1.0,
        stellar_scale_pc=10.0,
        return_profile=True,
    )
    occupied = [row for row in result["profile"] if row["mass_msun"] > 1.0]
    assert occupied
    assert max(abs(row["q"] - 1.0) for row in occupied) < 1.0e-8
