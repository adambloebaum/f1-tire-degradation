"""Unit, schema, and data-integrity tests for f1-tire-degradation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from f1_deg.evaluate import online_student_t_irls, sim_plan_draws
from f1_deg.paths import COMPOUND_ORDER, DATA_DIR, EXPLORER_DIR, RESULTS_DIR


def test_pirelli_nominations_schema_and_counts():
    df = pd.read_csv(DATA_DIR / "pirelli_nominations_2023_2026.csv")
    assert len(df) == 94
    assert set(df["Year"].unique()) == {2023, 2024, 2025, 2026}
    for col in ("Year", "Circuit", "HardC", "MediumC", "SoftC", "HardNum", "MedNum", "SoftNum", "NonConsecutive"):
        assert col in df.columns
    # Verify known non-consecutive 2025-2026 allocations (Belgium 2025, Austin 2025, Mexico 2025)
    non_consec = df[df["NonConsecutive"].astype(bool)]
    assert len(non_consec) >= 3
    assert set(non_consec["Circuit"]).issuperset({"Belgium", "United States", "Mexico City"})


def test_pirelli_circuit_ratings_bounds():
    df = pd.read_csv(DATA_DIR / "pirelli_circuit_ratings.csv")
    assert len(df) == 24
    assert df["Circuit"].nunique() == 24
    for col in ("TyreStress", "AsphaltAbrasion", "AsphaltGrip", "TrackEvolution"):
        assert df[col].between(1, 5).all()
    assert (df["CombinedSeverity"] == df["TyreStress"] + df["AsphaltAbrasion"]).all()


def test_clean_parquets_invariants():
    train = pd.read_parquet(DATA_DIR / "clean_laps_train_2023_2025.parquet")
    ood = pd.read_parquet(DATA_DIR / "clean_laps_ood_2026.parquet")
    assert set(train["Year"].unique()) == {2023, 2024, 2025}
    assert set(ood["Year"].unique()) == {2026}
    assert train["NoTraffic_15"].sum() > 35000
    assert ood["NoTraffic_15"].sum() > 10000
    assert set(train["Compound"].unique()) == set(COMPOUND_ORDER)
    assert "Madrid" in set(ood["Circuit"].unique())
    assert "Madrid" not in set(train["Circuit"].unique())


def test_online_student_t_irls_downweights_outliers():
    """Verify IRLS Student-t filter resists heavy-tailed outlier corruption compared to Gaussian OLS."""
    rng = np.random.default_rng(42)
    n = 40
    x = np.linspace(-10.0, 10.0, n)
    Z = np.column_stack([np.ones(n), x])
    w_true = np.array([0.5, -0.06])
    y = Z @ w_true + rng.normal(0.0, 0.25, size=n)

    # Inject 3 severe outlier laps (+6 s slowdowns) near the end of the stint
    y_corrupt = y.copy()
    y_corrupt[-3:] += 6.0

    prior_mean = np.array([0.0, -0.06])
    prior_var = np.array([4.0, 0.05**2])

    # Gaussian limit (nu = 1e6) vs Student-t (nu = 2.5)
    w_gauss, _, _ = online_student_t_irls(Z, y_corrupt, prior_mean, prior_var, sigma_eps=0.35, nu=1e6, n_iter=5)
    w_robust, cov_robust, weights = online_student_t_irls(
        Z, y_corrupt, prior_mean, prior_var, sigma_eps=0.35, nu=2.5, n_iter=6
    )

    err_gauss = abs(w_gauss[1] - w_true[1])
    err_robust = abs(w_robust[1] - w_true[1])
    assert err_robust < err_gauss * 0.5
    assert weights[-3:].mean() < 0.05
    assert np.all(np.linalg.eigvalsh(cov_robust) > 0.0)


def test_strategy_simulator_monotonic_physics():
    """High degradation favors 2-stop; low degradation + high pit loss favors 1-stop."""
    S = 50
    L = 57
    alpha = np.tile(np.array([-0.7, -0.3, 0.0]), (S, 1))
    phi = np.full(S, -0.06)

    # High-deg scenario (e.g., Bahrain) with 21s pit loss
    high_slopes = np.tile(np.array([0.16, 0.12, 0.095]), (S, 1))
    pit_low = np.full(S, 21.0)
    t1_high = sim_plan_draws(L, [1, 2], [28], high_slopes, alpha, phi, pit_low)
    t2_high = sim_plan_draws(L, [0, 2, 2], [15, 36], high_slopes, alpha, phi, pit_low)
    assert np.mean(t2_high) < np.mean(t1_high)

    # Low-deg scenario (e.g., Monza/Jeddah) with 24s pit loss
    low_slopes = np.tile(np.array([0.05, 0.025, 0.02]), (S, 1))
    pit_high = np.full(S, 24.0)
    t1_low = sim_plan_draws(L, [1, 2], [26], low_slopes, alpha, phi, pit_high)
    t2_low = sim_plan_draws(L, [0, 2, 2], [15, 36], low_slopes, alpha, phi, pit_high)
    assert np.mean(t1_low) < np.mean(t2_low)


def test_explorer_payload_complete():
    payload_path = EXPLORER_DIR / "posterior_payload.json"
    assert payload_path.exists(), "Run `f1-deg explorer` to generate explorer payload"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert len(payload["circuits"]) == 24
    assert payload["meta"]["n_draws"] == 200
    for c in payload["circuits"]:
        assert len(c["u_draws"]) == 200
        assert len(c["u_draws"][0]) == 3
        assert 1 <= c["pirelli"]["asphalt_abrasion"] <= 5


def test_results_artifacts_present():
    for fname in ("eda_summary.json", "frequentist_results.json", "bayesian_results.json", "evaluation_and_simulator.json"):
        assert (RESULTS_DIR / fname).exists(), f"Missing {fname}"
