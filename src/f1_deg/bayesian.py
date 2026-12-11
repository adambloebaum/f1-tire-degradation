"""Stage 2 hierarchical Bayesian models (PyMC + nutpie), PSIS-LOO comparison, PPCs, and circuit clustering."""

from __future__ import annotations

import json
import time

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.interpolate import BSpline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from f1_deg.paths import COMPOUND_ORDER, DATA_DIR, DEFAULT_SEED, RESULTS_DIR


def bspline_basis(age: np.ndarray, max_age: float = 45.0, n_internal: int = 5, degree: int = 3) -> np.ndarray:
    internal = np.linspace(4.0, 32.0, n_internal)
    knots = np.concatenate([np.repeat(0.0, degree + 1), internal, np.repeat(max_age, degree + 1)])
    a_clip = np.clip(age, 0.0, max_age)
    n_basis = len(knots) - degree - 1
    B = np.column_stack(
        [BSpline.basis_element(knots[i : i + degree + 2], extrapolate=True)(a_clip) for i in range(n_basis)]
    )
    B0 = np.array(
        [BSpline.basis_element(knots[i : i + degree + 2], extrapolate=True)(0.0) for i in range(n_basis)]
    )
    return (B - B0)[:, 1:]


def bspline_orth_basis(age: np.ndarray, max_age: float = 45.0, n_internal: int = 5, degree: int = 3) -> np.ndarray:
    """Orthonormal cubic B-spline nonlinear basis anchored at age=0 and orthogonal to linear age."""
    B = bspline_basis(age, max_age=max_age, n_internal=n_internal, degree=degree)
    grid = np.arange(0, int(max_age) + 1, dtype=np.float64)
    Bg = bspline_basis(grid, max_age=max_age, n_internal=n_internal, degree=degree)
    proj = (grid @ Bg) / (grid @ grid)
    Bg_nl = Bg - np.outer(grid, proj)
    B_nl = B - np.outer(age, proj)
    _, S, Vt = np.linalg.svd(Bg_nl, full_matrices=False)
    keep = S > 1e-4 * S[0]
    W = Vt[keep].T / (S[keep] / np.sqrt(len(grid)))
    return B_nl @ W


def encode_data(df: pd.DataFrame) -> dict:
    """Create integer index arrays and race-median-centered response for fast PyMC sampling."""
    races = sorted(df["RaceId"].unique())
    circuits = sorted(df["Circuit"].unique())
    drv_races = sorted(df["DriverRaceId"].unique())
    season_comps = sorted(df["SeasonCompound"].unique())

    race_idx = pd.Categorical(df["RaceId"], categories=races).codes.astype(np.int32)
    circ_idx = pd.Categorical(df["Circuit"], categories=circuits).codes.astype(np.int32)
    dr_idx = pd.Categorical(df["DriverRaceId"], categories=drv_races).codes.astype(np.int32)
    comp_idx = pd.Categorical(df["Compound"], categories=COMPOUND_ORDER).codes.astype(np.int32)
    sc_idx = pd.Categorical(df["SeasonCompound"], categories=season_comps).codes.astype(np.int32)

    race_meds = df.groupby("RaceId")["LapTimeSec"].median().reindex(races).to_numpy(dtype=np.float64)
    y_raw = df["LapTimeSec"].to_numpy(dtype=np.float64)
    y_cent = y_raw - race_meds[race_idx]

    dr_race_map = df.groupby("DriverRaceId")["RaceId"].first().reindex(drv_races)
    dr_race_idx = pd.Categorical(dr_race_map, categories=races).codes.astype(np.int32)

    # Observed (compound, race) cells for clean nested race-within-circuit slope geometry
    rc_keys = sorted(set(zip(comp_idx.tolist(), race_idx.tolist())))
    rc_map = {k: i for i, k in enumerate(rc_keys)}
    rc_idx = np.array([rc_map[(c, r)] for c, r in zip(comp_idx, race_idx)], dtype=np.int32)
    rc_comp = np.array([k[0] for k in rc_keys], dtype=np.int32)
    rc_race = np.array([k[1] for k in rc_keys], dtype=np.int32)
    race_to_circ = df.groupby("RaceId")["Circuit"].first().reindex(races)
    race_circ_idx = pd.Categorical(race_to_circ, categories=circuits).codes.astype(np.int32)
    rc_circ = race_circ_idx[rc_race]
    race_temp = df.groupby("RaceId")["RaceTempCentered"].first().reindex(races).to_numpy(dtype=np.float64) / 10.0
    rc_temp = race_temp[rc_race]
    rc_counts = np.bincount(rc_idx, minlength=len(rc_keys))

    return {
        "races": races,
        "circuits": circuits,
        "drv_races": drv_races,
        "season_comps": season_comps,
        "race_idx": race_idx,
        "circ_idx": circ_idx,
        "dr_idx": dr_idx,
        "dr_race_idx": dr_race_idx,
        "comp_idx": comp_idx,
        "sc_idx": sc_idx,
        "rc_idx": rc_idx,
        "rc_comp": rc_comp,
        "rc_race": rc_race,
        "rc_circ": rc_circ,
        "rc_temp": rc_temp,
        "rc_counts": rc_counts,
        "race_meds": race_meds,
        "y_raw": y_raw,
        "y_cent": y_cent,
        "age": df["TyreAge"].to_numpy(dtype=np.float64),
        "age_int": np.clip(df["TyreAge"].to_numpy(dtype=np.int32), 0, 45),
        "lap_c": df["LapCentered"].to_numpy(dtype=np.float64),
        "temp_r": df["RaceTempCentered"].to_numpy(dtype=np.float64) / 10.0,
        "temp_within": df["TrackTempWithinRace"].to_numpy(dtype=np.float64) / 10.0,
    }


def sample_model(
    model: pm.Model,
    draws: int = 800,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.90,
    seed: int = DEFAULT_SEED,
):
    """Sample a PyMC model with nutpie (compiled Rust NUTS) and compute pointwise log-likelihood."""
    t0 = time.time()
    idata = pm.sample(
        draws=draws,
        tune=tune,
        chains=chains,
        nuts_sampler="nutpie",
        random_seed=seed,
        target_accept=target_accept,
        progressbar=False,
        model=model,
    )
    elapsed = time.time() - t0
    with model:
        pm.compute_log_likelihood(idata, progressbar=False)
    return idata, elapsed


def diag_summary(idata, var_names: list[str]) -> dict:
    summ = az.summary(idata, var_names=var_names)
    rhat_col = "r_hat" if "r_hat" in summ.columns else next(c for c in summ.columns if "hat" in c.lower())
    ess_b_col = "ess_bulk" if "ess_bulk" in summ.columns else next(c for c in summ.columns if "bulk" in c.lower())
    ess_t_col = "ess_tail" if "ess_tail" in summ.columns else next(c for c in summ.columns if "tail" in c.lower())
    div = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        div = int(idata.sample_stats["diverging"].sum().values)
    return {
        "max_rhat": float(summ[rhat_col].max()),
        "min_ess_bulk": float(summ[ess_b_col].min()),
        "min_ess_tail": float(summ[ess_t_col].min()),
        "divergences": div,
    }


def build_base_linear_predictor(d: dict):
    """Shared hierarchical driver-race intercepts, per-race lap slopes, compound offset, within-race temp."""
    n_races = len(d["races"])
    n_dr = len(d["drv_races"])

    mu_r = pm.Normal("mu_r", mu=0.0, sigma=1.5, shape=n_races)
    sigma_b = pm.HalfNormal("sigma_b", sigma=1.5)
    b_ir_total = pm.Normal("b_ir_total", mu=mu_r[d["dr_race_idx"]], sigma=sigma_b, shape=n_dr)

    phi_mean = pm.Normal("phi_mean", mu=-0.06, sigma=0.05)
    sigma_phi = pm.HalfNormal("sigma_phi", sigma=0.05)
    phi_r = pm.Normal("phi_r", mu=phi_mean, sigma=sigma_phi, shape=n_races)

    alpha_sm = pm.Normal("alpha_sm", mu=-0.5, sigma=1.0, shape=2)
    alpha_c = pm.Deterministic("alpha_c", pt.concatenate([alpha_sm, pt.zeros(1)]))

    beta_temp = pm.Normal("beta_temp", mu=0.0, sigma=0.5)

    base = (
        b_ir_total[d["dr_idx"]]
        + phi_r[d["race_idx"]] * d["lap_c"]
        + alpha_c[d["comp_idx"]]
        + beta_temp * d["temp_within"]
    )
    return base, {
        "mu_r": mu_r,
        "b_ir_total": b_ir_total,
        "phi_r": phi_r,
        "alpha_c": alpha_c,
        "beta_temp": beta_temp,
        "sigma_b": sigma_b,
    }


def fit_b1_linear_relative(d: dict, seed: int = DEFAULT_SEED):
    """Model B1: Hierarchical linear degradation on relative compounds (Normal likelihood)."""
    n_c = 3
    n_k = len(d["circuits"])
    with pm.Model() as model:
        base, _ = build_base_linear_predictor(d)
        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=n_c)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=n_c)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=n_c)
        u_ck = pm.ZeroSumNormal("u_ck", sigma=tau_c[:, None], shape=(n_c, n_k), n_zerosum_axes=1)

        slope_obs = theta_c[d["comp_idx"]] + gamma_c[d["comp_idx"]] * d["temp_r"] + u_ck[d["comp_idx"], d["circ_idx"]]
        mu = base + slope_obs * d["age"]

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma_eps, observed=d["y_cent"])

    return sample_model(model, draws=800, tune=1000, chains=4, seed=seed)


def fit_b1t_student_t_relative(d: dict, seed: int = DEFAULT_SEED):
    """Model B1-t: Hierarchical linear degradation with Student-t likelihood (circuit-level slopes)."""
    n_c = 3
    n_k = len(d["circuits"])
    with pm.Model() as model:
        base, _ = build_base_linear_predictor(d)
        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=n_c)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=n_c)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=n_c)
        u_ck = pm.ZeroSumNormal("u_ck", sigma=tau_c[:, None], shape=(n_c, n_k), n_zerosum_axes=1)

        slope_obs = theta_c[d["comp_idx"]] + gamma_c[d["comp_idx"]] * d["temp_r"] + u_ck[d["comp_idx"], d["circ_idx"]]
        mu = base + slope_obs * d["age"]

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        nu = pm.Gamma("nu", alpha=2.0, beta=0.2)
        pm.StudentT("y_obs", nu=nu, mu=mu, sigma=sigma_eps, observed=d["y_cent"])

    return sample_model(model, draws=1000, tune=1500, chains=4, seed=seed)


def fit_b1_nested_student_t(d: dict, seed: int = DEFAULT_SEED):
    """Primary Model (B1-nested-t): Student-t likelihood + nested race-within-circuit degradation slope.

    Uses non-centered circuit shifts u_ck (2-3 races/circuit) and hybrid centered/non-centered
    observed compound-race slopes s_rc (>=20 laps centered, <20 laps non-centered) for funnel-free NUTS.
    """
    n_c = 3
    n_k = len(d["circuits"])
    n_rc = len(d["rc_comp"])
    dense_ids = np.where(d["rc_counts"] >= 20)[0]
    sparse_ids = np.where(d["rc_counts"] < 20)[0]

    with pm.Model() as model:
        base, _ = build_base_linear_predictor(d)
        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=n_c)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=n_c)

        # Non-centered circuit-level persistent degradation shift u_ck (zero-sum across circuits)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=n_c)
        z_u = pm.ZeroSumNormal("z_u", sigma=1.0, shape=(n_c, n_k), n_zerosum_axes=1)
        u_ck = pm.Deterministic("u_ck", tau_c[:, None] * z_u)

        # Nested race-within-circuit degradation slope s_rc ~ N(theta_c + gamma_c * T_r + u_ck, tau_race^2)
        tau_race = pm.HalfNormal("tau_race", sigma=0.04, shape=n_c)
        s_rc_mu = theta_c[d["rc_comp"]] + gamma_c[d["rc_comp"]] * d["rc_temp"] + u_ck[d["rc_comp"], d["rc_circ"]]

        s_rc_vec = pt.zeros(n_rc)
        if len(dense_ids) > 0:
            s_dense = pm.Normal(
                "s_dense",
                mu=s_rc_mu[dense_ids],
                sigma=tau_race[d["rc_comp"][dense_ids]],
                shape=len(dense_ids),
            )
            s_rc_vec = pt.set_subtensor(s_rc_vec[dense_ids], s_dense)
        if len(sparse_ids) > 0:
            z_sparse = pm.Normal("z_sparse", mu=0.0, sigma=1.0, shape=len(sparse_ids))
            s_sparse = s_rc_mu[sparse_ids] + tau_race[d["rc_comp"][sparse_ids]] * z_sparse
            s_rc_vec = pt.set_subtensor(s_rc_vec[sparse_ids], s_sparse)

        s_rc = pm.Deterministic("s_rc", s_rc_vec)
        mu = base + s_rc[d["rc_idx"]] * d["age"]

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        nu = pm.Gamma("nu", alpha=2.0, beta=0.2)
        pm.StudentT("y_obs", nu=nu, mu=mu, sigma=sigma_eps, observed=d["y_cent"])

    return sample_model(model, draws=800, tune=1000, chains=4, target_accept=0.90, seed=seed)


def fit_b2_linear_season_c(d: dict, seed: int = DEFAULT_SEED):
    """Model B2: Hierarchical linear degradation on season-specific Pirelli C-compounds (e.g. 2023_C1..2025_C6)."""
    n_sc = len(d["season_comps"])
    n_k = len(d["circuits"])
    n_races = len(d["races"])
    n_dr = len(d["drv_races"])

    with pm.Model() as model:
        mu_r = pm.Normal("mu_r", mu=0.0, sigma=1.5, shape=n_races)
        sigma_b = pm.HalfNormal("sigma_b", sigma=1.5)
        b_ir_total = pm.Normal("b_ir_total", mu=mu_r[d["dr_race_idx"]], sigma=sigma_b, shape=n_dr)

        phi_mean = pm.Normal("phi_mean", mu=-0.06, sigma=0.05)
        sigma_phi = pm.HalfNormal("sigma_phi", sigma=0.05)
        phi_r = pm.Normal("phi_r", mu=phi_mean, sigma=sigma_phi, shape=n_races)

        alpha_rest = pm.Normal("alpha_rest", mu=-0.5, sigma=1.5, shape=n_sc - 1)
        alpha_sc = pm.Deterministic("alpha_sc", pt.concatenate([pt.zeros(1), alpha_rest]))
        beta_temp = pm.Normal("beta_temp", mu=0.0, sigma=0.5)

        theta_global = pm.Normal("theta_global", mu=0.05, sigma=0.08)
        tau_sc = pm.HalfNormal("tau_sc", sigma=0.05)
        z_sc = pm.ZeroSumNormal("z_sc", sigma=1.0, shape=n_sc, n_zerosum_axes=1)
        theta_sc = pm.Deterministic("theta_sc", theta_global + tau_sc * z_sc)

        gamma_global = pm.Normal("gamma_global", mu=0.0, sigma=0.05)
        tau_circ = pm.HalfNormal("tau_circ", sigma=0.05)
        u_circ = pm.ZeroSumNormal("u_circ", sigma=tau_circ, shape=n_k, n_zerosum_axes=1)

        slope_obs = theta_sc[d["sc_idx"]] + gamma_global * d["temp_r"] + u_circ[d["circ_idx"]]
        mu = (
            b_ir_total[d["dr_idx"]]
            + phi_r[d["race_idx"]] * d["lap_c"]
            + alpha_sc[d["sc_idx"]]
            + beta_temp * d["temp_within"]
            + slope_obs * d["age"]
        )
        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma_eps, observed=d["y_cent"])

    return sample_model(model, draws=1000, tune=1500, chains=4, seed=seed)


def fit_b3_piecewise_cliff(d: dict, seed: int = DEFAULT_SEED):
    """Model B3: Hierarchical piecewise-linear ('cliff') model with smooth softplus hinge per compound."""
    n_c = 3
    n_k = len(d["circuits"])
    eta = 0.75
    with pm.Model() as model:
        base, _ = build_base_linear_predictor(d)
        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=n_c)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=n_c)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=n_c)
        u_ck = pm.ZeroSumNormal("u_ck", sigma=tau_c[:, None], shape=(n_c, n_k), n_zerosum_axes=1)

        kappa_raw = pm.Beta("kappa_raw", alpha=2.0, beta=2.0, shape=n_c)
        lo = pt.as_tensor_variable(np.array([6.0, 10.0, 12.0]))
        hi = pt.as_tensor_variable(np.array([22.0, 28.0, 34.0]))
        kappa_c = pm.Deterministic("kappa_c", lo + (hi - lo) * kappa_raw)
        delta_c = pm.Normal("delta_c", mu=0.0, sigma=0.10, shape=n_c)

        age_t = d["age"]
        c_idx = d["comp_idx"]
        hinge = eta * pm.math.log1pexp((age_t - kappa_c[c_idx]) / eta) - eta * pm.math.log1pexp(-kappa_c[c_idx] / eta)

        slope_obs = theta_c[c_idx] + gamma_c[c_idx] * d["temp_r"] + u_ck[c_idx, d["circ_idx"]]
        mu = base + slope_obs * age_t + delta_c[c_idx] * hinge

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma_eps, observed=d["y_cent"])

    return sample_model(model, draws=800, tune=1000, chains=4, target_accept=0.90, seed=seed)


def fit_b4_quadratic(d: dict, seed: int = DEFAULT_SEED):
    """Model B4: Hierarchical quadratic degradation model."""
    n_c = 3
    n_k = len(d["circuits"])
    with pm.Model() as model:
        base, _ = build_base_linear_predictor(d)
        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=n_c)
        quad_c = pm.Normal("quad_c", mu=0.0, sigma=0.05, shape=n_c)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=n_c)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=n_c)
        u_ck = pm.ZeroSumNormal("u_ck", sigma=tau_c[:, None], shape=(n_c, n_k), n_zerosum_axes=1)

        c_idx = d["comp_idx"]
        slope_obs = theta_c[c_idx] + gamma_c[c_idx] * d["temp_r"] + u_ck[c_idx, d["circ_idx"]]
        mu = base + slope_obs * d["age"] + quad_c[c_idx] * ((d["age"] / 10.0) ** 2)

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma_eps, observed=d["y_cent"])

    return sample_model(model, draws=800, tune=1000, chains=4, seed=seed)


def fit_b5_pspline(d: dict, seed: int = DEFAULT_SEED):
    """Model B5: Hierarchical Bayesian penalized B-spline (linear trend + orthonormal penalized B-spline)."""
    n_c = 3
    n_k = len(d["circuits"])
    B_orth = bspline_orth_basis(d["age"], max_age=45.0, n_internal=5, degree=3)
    n_basis = B_orth.shape[1]

    with pm.Model() as model:
        base, _ = build_base_linear_predictor(d)
        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=n_c)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=n_c)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=n_c)
        u_ck = pm.ZeroSumNormal("u_ck", sigma=tau_c[:, None], shape=(n_c, n_k), n_zerosum_axes=1)

        tau_sp = pm.HalfNormal("tau_sp", sigma=0.25, shape=n_c)
        w_sp = pm.Normal("w_sp", mu=0.0, sigma=tau_sp[:, None], shape=(n_c, n_basis))

        c_idx = d["comp_idx"]
        slope_obs = theta_c[c_idx] + gamma_c[c_idx] * d["temp_r"] + u_ck[c_idx, d["circ_idx"]]
        spline_nl = pt.sum(w_sp[c_idx] * B_orth, axis=1)
        mu = base + slope_obs * d["age"] + spline_nl

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma_eps, observed=d["y_cent"])

    return sample_model(model, draws=800, tune=1000, chains=4, seed=seed)


def fit_b6_gp_age_grid(d: dict, seed: int = DEFAULT_SEED):
    """Model B6: Hierarchical Gaussian Process over discrete tire-age grid (0..45 laps) per compound."""
    n_c = 3
    n_k = len(d["circuits"])
    age_grid = np.arange(46, dtype=np.float64)
    dist = np.abs(age_grid[:, None] - age_grid[None, :])

    with pm.Model() as model:
        base, _ = build_base_linear_predictor(d)
        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=n_c)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=n_c)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=n_c)
        u_ck = pm.ZeroSumNormal("u_ck", sigma=tau_c[:, None], shape=(n_c, n_k), n_zerosum_axes=1)

        ell = 10.0
        s5 = np.sqrt(5.0) * dist / ell
        K_base = (1.0 + s5 + (s5**2) / 3.0) * np.exp(-s5)
        eigvals, eigvecs = np.linalg.eigh(K_base)
        top = np.argsort(eigvals)[::-1][:10]
        Phi = eigvecs[:, top] * np.sqrt(np.maximum(eigvals[top], 1e-10))[None, :]
        # Anchor at age=0, project out linear age, and drop rank-deficient mode via SVD
        Phi = Phi - Phi[0:1, :]
        proj = (age_grid @ Phi) / (age_grid @ age_grid)
        Phi_nl = Phi - np.outer(age_grid, proj)
        U_nl, S_nl, _ = np.linalg.svd(Phi_nl, full_matrices=False)
        keep_nl = S_nl > 1e-4 * S_nl[0]
        Phi = U_nl[:, keep_nl] * S_nl[keep_nl][None, :]
        Phi = Phi - Phi[0:1, :]

        amp_gp = pm.HalfNormal("amp_gp", sigma=0.35, shape=n_c)
        z_gp = pm.Normal("z_gp", mu=0.0, sigma=1.0, shape=(n_c, Phi.shape[1]))
        f_gp = pm.Deterministic("f_gp", pt.dot(z_gp * amp_gp[:, None], Phi.T))

        c_idx = d["comp_idx"]
        slope_obs = theta_c[c_idx] + gamma_c[c_idx] * d["temp_r"] + u_ck[c_idx, d["circ_idx"]]
        mu = base + slope_obs * d["age"] + f_gp[c_idx, d["age_int"]]

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma_eps, observed=d["y_cent"])

    return sample_model(model, draws=1000, tune=1500, chains=4, target_accept=0.92, seed=seed)


def interval_summary(arr: np.ndarray) -> dict:
    flat = np.asarray(arr).ravel()
    return {
        "mean": float(np.mean(flat)),
        "sd": float(np.std(flat)),
        "q025": float(np.quantile(flat, 0.025)),
        "q05": float(np.quantile(flat, 0.05)),
        "q50": float(np.quantile(flat, 0.50)),
        "q95": float(np.quantile(flat, 0.95)),
        "q975": float(np.quantile(flat, 0.975)),
        "prob_gt_0": float(np.mean(flat > 0.0)),
    }


def analyze_circuit_clustering(
    u_ck_draws: np.ndarray,
    circuits: list[str],
    ratings: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Cluster posterior circuit effects u_ck and compare clusters/ranks with Pirelli 1-5 ratings."""
    u_mean = u_ck_draws.mean(axis=0).T  # (n_circuits, 3)
    u_sd = u_ck_draws.std(axis=0).T
    df_u = pd.DataFrame(
        {
            "Circuit": circuits,
            "u_SOFT": u_mean[:, 0],
            "u_MEDIUM": u_mean[:, 1],
            "u_HARD": u_mean[:, 2],
            "sd_SOFT": u_sd[:, 0],
            "sd_MEDIUM": u_sd[:, 1],
            "sd_HARD": u_sd[:, 2],
            "u_mean_all": u_mean.mean(axis=1),
        }
    ).merge(ratings, on="Circuit", how="left")

    X = df_u[["u_SOFT", "u_MEDIUM", "u_HARD"]].to_numpy()
    X_std = (X - X.mean(axis=0)) / X.std(axis=0)

    sil_scores = {}
    km_labels = {}
    for k in (2, 3, 4):
        km = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(X_std)
        sil_scores[str(k)] = float(silhouette_score(X_std, km.labels_))
        km_labels[k] = km.labels_

    best_k = max((2, 3, 4), key=lambda k: sil_scores[str(k)])
    Z = linkage(X_std, method="ward")
    ward_labels = fcluster(Z, t=best_k, criterion="maxclust") - 1
    ward_sil = float(silhouette_score(X_std, ward_labels))

    raw_lbl = km_labels[best_k]
    order = np.argsort([df_u.loc[raw_lbl == c, "u_mean_all"].mean() for c in range(best_k)])
    remap = {old: new for new, old in enumerate(order)}
    df_u["cluster"] = [remap[c] for c in raw_lbl]

    corrs = {}
    for col in ("TyreStress", "AsphaltAbrasion", "AsphaltGrip", "TrackEvolution", "CombinedSeverity"):
        rho, pval = stats.spearmanr(df_u["u_mean_all"], df_u[col])
        rho_m, pval_m = stats.spearmanr(df_u["u_MEDIUM"], df_u[col])
        corrs[col] = {
            "spearman_u_mean": float(rho),
            "p_u_mean": float(pval),
            "spearman_u_med": float(rho_m),
            "p_u_med": float(pval_m),
        }

    cluster_summ = []
    for c in range(best_k):
        sub = df_u[df_u["cluster"] == c]
        cluster_summ.append(
            {
                "cluster": int(c),
                "n_circuits": len(sub),
                "circuits": sorted(sub["Circuit"].tolist()),
                "mean_u_all": float(sub["u_mean_all"].mean()),
                "mean_u_soft": float(sub["u_SOFT"].mean()),
                "mean_u_medium": float(sub["u_MEDIUM"].mean()),
                "mean_u_hard": float(sub["u_HARD"].mean()),
                "mean_tyre_stress": float(sub["TyreStress"].mean()),
                "mean_abrasion": float(sub["AsphaltAbrasion"].mean()),
                "mean_grip": float(sub["AsphaltGrip"].mean()),
                "mean_evolution": float(sub["TrackEvolution"].mean()),
                "mean_combined_severity": float(sub["CombinedSeverity"].mean()),
            }
        )

    groups_sev = [df_u.loc[df_u["cluster"] == c, "CombinedSeverity"].to_numpy() for c in range(best_k)]
    kw_sev_stat, kw_sev_p = stats.kruskal(*groups_sev)
    groups_abr = [df_u.loc[df_u["cluster"] == c, "AsphaltAbrasion"].to_numpy() for c in range(best_k)]
    kw_abr_stat, kw_abr_p = stats.kruskal(*groups_abr)

    return {
        "best_k": int(best_k),
        "kmeans_silhouettes": sil_scores,
        "ward_silhouette_at_best_k": ward_sil,
        "correlations_with_pirelli": corrs,
        "kruskal_combined_severity": {"stat": float(kw_sev_stat), "p": float(kw_sev_p)},
        "kruskal_asphalt_abrasion": {"stat": float(kw_abr_stat), "p": float(kw_abr_p)},
        "clusters": cluster_summ,
        "per_circuit_table": df_u.sort_values("u_mean_all", ascending=False).to_dict("records"),
    }


def compute_ppc_and_residuals(
    idata,
    d: dict,
    df: pd.DataFrame,
    student_t: bool = False,
    has_race_slope: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Compute posterior predictive check metrics and binned residuals vs tire age by compound."""
    post = idata.posterior
    rng = np.random.default_rng(seed)
    b_ir_total = post["b_ir_total"].stack(s=("chain", "draw")).values
    phi_r = post["phi_r"].stack(s=("chain", "draw")).values
    alpha_c = post["alpha_c"].stack(s=("chain", "draw")).values
    beta_temp = post["beta_temp"].stack(s=("chain", "draw")).values
    theta_c = post["theta_c"].stack(s=("chain", "draw")).values
    gamma_c = post["gamma_c"].stack(s=("chain", "draw")).values
    u_ck = post["u_ck"].stack(s=("chain", "draw")).values
    sigma_eps = post["sigma_eps"].stack(s=("chain", "draw")).values
    s_rc = post["s_rc"].stack(s=("chain", "draw")).values if has_race_slope else None
    nu = post["nu"].stack(s=("chain", "draw")).values if student_t else None

    S = b_ir_total.shape[1]
    idx = rng.choice(S, size=min(400, S), replace=False)

    if s_rc is not None:
        slope_mean = s_rc.mean(axis=1)[d["rc_idx"]]
    else:
        slope_mean = (
            theta_c.mean(axis=1)[d["comp_idx"]]
            + gamma_c.mean(axis=1)[d["comp_idx"]] * d["temp_r"]
            + u_ck.mean(axis=2)[d["comp_idx"], d["circ_idx"]]
        )

    mu_mean = (
        b_ir_total.mean(axis=1)[d["dr_idx"]]
        + phi_r.mean(axis=1)[d["race_idx"]] * d["lap_c"]
        + alpha_c.mean(axis=1)[d["comp_idx"]]
        + beta_temp.mean() * d["temp_within"]
        + slope_mean * d["age"]
    )
    resid = d["y_cent"] - mu_mean

    n_obs = len(d["y_cent"])
    y_rep_q = np.zeros((len(idx), 5))
    y_rep_draws = np.empty((len(idx), n_obs), dtype=np.float32)
    for ii, s in enumerate(idx):
        if s_rc is not None:
            slope_s = s_rc[d["rc_idx"], s]
        else:
            slope_s = (
                theta_c[d["comp_idx"], s]
                + gamma_c[d["comp_idx"], s] * d["temp_r"]
                + u_ck[d["comp_idx"], d["circ_idx"], s]
            )
        mu_s = (
            b_ir_total[d["dr_idx"], s]
            + phi_r[d["race_idx"], s] * d["lap_c"]
            + alpha_c[d["comp_idx"], s]
            + beta_temp[s] * d["temp_within"]
            + slope_s * d["age"]
        )
        if nu is not None:
            eps = sigma_eps[s] * rng.standard_t(nu[s], size=n_obs)
        else:
            eps = rng.normal(0.0, sigma_eps[s], size=n_obs)
        y_rep = mu_s + eps
        y_rep_draws[ii] = y_rep
        y_rep_q[ii] = np.quantile(y_rep, [0.05, 0.25, 0.50, 0.75, 0.95])

    lo90 = np.quantile(y_rep_draws, 0.05, axis=0)
    hi90 = np.quantile(y_rep_draws, 0.95, axis=0)
    in_sample_cov90 = float(np.mean((d["y_cent"] >= lo90) & (d["y_cent"] <= hi90)))

    obs_q = np.quantile(d["y_cent"], [0.05, 0.25, 0.50, 0.75, 0.95])

    tmp = pd.DataFrame({"Compound": df["Compound"].to_numpy(), "TyreAge": d["age"], "Resid": resid})
    binned = {}
    bins = [0, 3, 6, 9, 12, 15, 18, 22, 26, 32, 46]
    for c in COMPOUND_ORDER:
        sub = tmp[tmp["Compound"] == c].copy()
        sub["bin"] = pd.cut(sub["TyreAge"], bins=bins, right=False)
        rows = []
        for _, g in sub.groupby("bin", observed=True):
            if len(g) >= 20:
                rows.append(
                    {
                        "age_mid": float(g["TyreAge"].mean()),
                        "n": len(g),
                        "mean_resid": float(g["Resid"].mean()),
                        "se_resid": float(g["Resid"].std() / np.sqrt(len(g))),
                        "sd_resid": float(g["Resid"].std()),
                    }
                )
        binned[c] = rows

    return {
        "in_sample_rmse": float(np.sqrt(np.mean(resid**2))),
        "in_sample_mae": float(np.mean(np.abs(resid))),
        "in_sample_90_ppi_coverage": in_sample_cov90,
        "obs_quantiles_05_25_50_75_95": [float(v) for v in obs_q],
        "ppc_mean_quantiles_05_25_50_75_95": [float(v) for v in y_rep_q.mean(axis=0)],
        "ppc_sd_obs": float(np.std(d["y_cent"])),
        "ppc_sd_rep_mean": float(np.mean(np.std(y_rep_draws, axis=1))),
        "resid_kurtosis": float(stats.kurtosis(resid)),
        "binned_residuals_by_age": binned,
    }


def extract_loo(idata, name: str) -> dict:
    loo = az.loo(idata, pointwise=True)
    elpd = float(getattr(loo, "elpd", getattr(loo, "elpd_loo", np.nan)))
    p_eff = float(getattr(loo, "p", getattr(loo, "p_loo", np.nan)))
    pk = np.asarray(loo.pareto_k)
    return {
        "model": name,
        "elpd_loo": elpd,
        "se": float(loo.se),
        "p_loo": p_eff,
        "pareto_k_bad": int(np.sum(pk > 0.7)),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_DIR / "clean_laps_train_2023_2025.parquet")
    df_15 = df[df["NoTraffic_15"]].copy().reset_index(drop=True)
    ratings = pd.read_csv(DATA_DIR / "pirelli_circuit_ratings.csv")
    d = encode_data(df_15)

    print(f"Sampling Stage 2 Bayesian models on {len(df_15):,} clean laps...", flush=True)

    print("  [1/8] Fitting B1 (Hierarchical Linear - Relative, Normal)...", flush=True)
    id_b1, t_b1 = fit_b1_linear_relative(d)
    diag_b1 = diag_summary(id_b1, ["theta_c", "gamma_c", "tau_c", "alpha_sm", "beta_temp", "sigma_b", "sigma_eps"])
    loo_b1 = extract_loo(id_b1, "B1_linear_normal")
    print(f"        Done in {t_b1:.1f}s | diag={diag_b1} | elpd_loo={loo_b1['elpd_loo']:.1f}", flush=True)

    print("  [2/8] Fitting B1-t (Hierarchical Linear - Relative, Student-t)...", flush=True)
    id_b1t, t_b1t = fit_b1t_student_t_relative(d)
    diag_b1t = diag_summary(id_b1t, ["theta_c", "gamma_c", "tau_c", "sigma_eps", "nu"])
    loo_b1t = extract_loo(id_b1t, "B1t_linear_student_t")
    print(f"        Done in {t_b1t:.1f}s | diag={diag_b1t} | elpd_loo={loo_b1t['elpd_loo']:.1f}", flush=True)

    print("  [3/8] Fitting B1-nested-t (Primary: Nested Race-Within-Circuit Slope + Student-t)...", flush=True)
    id_b1nt, t_b1nt = fit_b1_nested_student_t(d)
    diag_b1nt = diag_summary(
        id_b1nt, ["theta_c", "gamma_c", "tau_c", "tau_race", "alpha_sm", "beta_temp", "sigma_b", "sigma_eps", "nu"]
    )
    loo_b1nt = extract_loo(id_b1nt, "B1_nested_student_t")
    print(f"        Done in {t_b1nt:.1f}s | diag={diag_b1nt} | elpd_loo={loo_b1nt['elpd_loo']:.1f}", flush=True)

    print("  [4/8] Fitting B2 (Hierarchical Linear - Season-Specific C-Compounds)...", flush=True)
    id_b2, t_b2 = fit_b2_linear_season_c(d)
    diag_b2 = diag_summary(id_b2, ["theta_sc", "gamma_global", "tau_circ", "sigma_eps"])
    loo_b2 = extract_loo(id_b2, "B2_linear_season_C")
    print(f"        Done in {t_b2:.1f}s | diag={diag_b2} | elpd_loo={loo_b2['elpd_loo']:.1f}", flush=True)

    print("  [5/8] Fitting B3 (Hierarchical Piecewise-Linear Cliff)...", flush=True)
    id_b3, t_b3 = fit_b3_piecewise_cliff(d)
    diag_b3 = diag_summary(id_b3, ["theta_c", "delta_c", "kappa_c", "gamma_c", "tau_c", "sigma_eps"])
    loo_b3 = extract_loo(id_b3, "B3_piecewise_cliff")
    print(f"        Done in {t_b3:.1f}s | diag={diag_b3} | elpd_loo={loo_b3['elpd_loo']:.1f}", flush=True)

    print("  [6/8] Fitting B4 (Hierarchical Quadratic)...", flush=True)
    id_b4, t_b4 = fit_b4_quadratic(d)
    diag_b4 = diag_summary(id_b4, ["theta_c", "quad_c", "gamma_c", "tau_c", "sigma_eps"])
    loo_b4 = extract_loo(id_b4, "B4_quadratic")
    print(f"        Done in {t_b4:.1f}s | diag={diag_b4} | elpd_loo={loo_b4['elpd_loo']:.1f}", flush=True)

    print("  [7/8] Fitting B5 (Hierarchical Bayesian P-Spline)...", flush=True)
    id_b5, t_b5 = fit_b5_pspline(d)
    diag_b5 = diag_summary(id_b5, ["tau_sp", "gamma_c", "tau_c", "sigma_eps"])
    loo_b5 = extract_loo(id_b5, "B5_pspline_rw2")
    print(f"        Done in {t_b5:.1f}s | diag={diag_b5} | elpd_loo={loo_b5['elpd_loo']:.1f}", flush=True)

    print("  [8/8] Fitting B6 (Hierarchical GP Age Grid)...", flush=True)
    id_b6, t_b6 = fit_b6_gp_age_grid(d)
    diag_b6 = diag_summary(id_b6, ["theta_c", "amp_gp", "gamma_c", "tau_c", "sigma_eps"])
    loo_b6 = extract_loo(id_b6, "B6_gp_matern52")
    print(f"        Done in {t_b6:.1f}s | diag={diag_b6} | elpd_loo={loo_b6['elpd_loo']:.1f}", flush=True)

    # Extract B1 (Normal) draws
    post1 = id_b1.posterior
    theta_draws = post1["theta_c"].stack(s=("chain", "draw")).values.T
    gamma_draws = post1["gamma_c"].stack(s=("chain", "draw")).values.T
    tau_draws = post1["tau_c"].stack(s=("chain", "draw")).values.T
    alpha_draws = post1["alpha_c"].stack(s=("chain", "draw")).values.T
    u_ck_draws = post1["u_ck"].stack(s=("chain", "draw")).values.transpose(2, 0, 1)
    phi_draws = post1["phi_r"].stack(s=("chain", "draw")).values.T
    phi_mean_draws = post1["phi_mean"].stack(s=("chain", "draw")).values
    sigma_phi_draws = post1["sigma_phi"].stack(s=("chain", "draw")).values
    sigma_eps_draws = post1["sigma_eps"].stack(s=("chain", "draw")).values
    sigma_b_draws = post1["sigma_b"].stack(s=("chain", "draw")).values
    beta_temp_draws = post1["beta_temp"].stack(s=("chain", "draw")).values

    # Extract B1-t draws
    post1t = id_b1t.posterior
    theta_t_draws = post1t["theta_c"].stack(s=("chain", "draw")).values.T
    gamma_t_draws = post1t["gamma_c"].stack(s=("chain", "draw")).values.T
    nu_draws = post1t["nu"].stack(s=("chain", "draw")).values

    # Extract Primary B1-nested-t draws
    post_nt = id_b1nt.posterior
    nt_theta_draws = post_nt["theta_c"].stack(s=("chain", "draw")).values.T
    nt_gamma_draws = post_nt["gamma_c"].stack(s=("chain", "draw")).values.T
    nt_tau_draws = post_nt["tau_c"].stack(s=("chain", "draw")).values.T
    nt_tau_race_draws = post_nt["tau_race"].stack(s=("chain", "draw")).values.T
    nt_alpha_draws = post_nt["alpha_c"].stack(s=("chain", "draw")).values.T
    nt_u_ck_draws = post_nt["u_ck"].stack(s=("chain", "draw")).values.transpose(2, 0, 1)
    nt_s_rc_draws = post_nt["s_rc"].stack(s=("chain", "draw")).values.T
    nt_phi_draws = post_nt["phi_r"].stack(s=("chain", "draw")).values.T
    nt_phi_mean_draws = post_nt["phi_mean"].stack(s=("chain", "draw")).values
    nt_sigma_phi_draws = post_nt["sigma_phi"].stack(s=("chain", "draw")).values
    nt_sigma_eps_draws = post_nt["sigma_eps"].stack(s=("chain", "draw")).values
    nt_sigma_b_draws = post_nt["sigma_b"].stack(s=("chain", "draw")).values
    nt_beta_temp_draws = post_nt["beta_temp"].stack(s=("chain", "draw")).values
    nt_nu_draws = post_nt["nu"].stack(s=("chain", "draw")).values

    # Extract B2 season-C draws
    post2 = id_b2.posterior
    theta_sc_draws = post2["theta_sc"].stack(s=("chain", "draw")).values.T
    gamma_sc_draws = post2["gamma_global"].stack(s=("chain", "draw")).values
    tau_circ_sc_draws = post2["tau_circ"].stack(s=("chain", "draw")).values

    # Extract B3 cliff draws
    post3 = id_b3.posterior
    theta3_draws = post3["theta_c"].stack(s=("chain", "draw")).values.T
    delta3_draws = post3["delta_c"].stack(s=("chain", "draw")).values.T
    kappa3_draws = post3["kappa_c"].stack(s=("chain", "draw")).values.T

    # Extract B5 spline & B6 GP curves on age 0..35
    age_grid = np.arange(0, 36, dtype=np.float64)
    B_grid = bspline_orth_basis(age_grid, max_age=45.0, n_internal=5, degree=3)
    th5_draws = id_b5.posterior["theta_c"].stack(s=("chain", "draw")).values.T
    w_sp_draws = id_b5.posterior["w_sp"].stack(s=("chain", "draw")).values.transpose(2, 0, 1)
    f_gp_draws = id_b6.posterior["f_gp"].stack(s=("chain", "draw")).values.transpose(2, 0, 1)
    th6_draws = id_b6.posterior["theta_c"].stack(s=("chain", "draw")).values.T

    bayes_curves = {}
    for ci, cname in enumerate(COMPOUND_ORDER):
        lin_g = theta_draws[:, ci : ci + 1] * age_grid[None, :]
        nt_g = nt_theta_draws[:, ci : ci + 1] * age_grid[None, :]
        sp_g = th5_draws[:, ci : ci + 1] * age_grid[None, :] + w_sp_draws[:, ci, :] @ B_grid.T
        gp_g = th6_draws[:, ci : ci + 1] * age_grid[None, :] + f_gp_draws[:, ci, :36]
        eta = 0.75
        hinge_g = eta * np.log1p(np.exp((age_grid[None, :] - kappa3_draws[:, ci : ci + 1]) / eta)) - eta * np.log1p(
            np.exp(-kappa3_draws[:, ci : ci + 1] / eta)
        )
        pw_g = theta3_draws[:, ci : ci + 1] * age_grid[None, :] + delta3_draws[:, ci : ci + 1] * hinge_g
        bayes_curves[cname] = {
            "age": age_grid.tolist(),
            "linear_mean": lin_g.mean(axis=0).tolist(),
            "linear_q05": np.quantile(lin_g, 0.05, axis=0).tolist(),
            "linear_q95": np.quantile(lin_g, 0.95, axis=0).tolist(),
            "nested_t_mean": nt_g.mean(axis=0).tolist(),
            "nested_t_q05": np.quantile(nt_g, 0.05, axis=0).tolist(),
            "nested_t_q95": np.quantile(nt_g, 0.95, axis=0).tolist(),
            "piecewise_mean": pw_g.mean(axis=0).tolist(),
            "piecewise_q05": np.quantile(pw_g, 0.05, axis=0).tolist(),
            "piecewise_q95": np.quantile(pw_g, 0.95, axis=0).tolist(),
            "pspline_mean": sp_g.mean(axis=0).tolist(),
            "pspline_q05": np.quantile(sp_g, 0.05, axis=0).tolist(),
            "pspline_q95": np.quantile(sp_g, 0.95, axis=0).tolist(),
            "gp_mean": gp_g.mean(axis=0).tolist(),
            "gp_q05": np.quantile(gp_g, 0.05, axis=0).tolist(),
            "gp_q95": np.quantile(gp_g, 0.95, axis=0).tolist(),
        }

    # Circuit clustering & Pirelli comparison on both primary (nested-t) and baseline (Normal)
    h4_nested_t = analyze_circuit_clustering(nt_u_ck_draws, d["circuits"], ratings)
    h4_normal = analyze_circuit_clustering(u_ck_draws, d["circuits"], ratings)

    # PPC & residuals on both B1 and B1-nested-t
    ppc_b1 = compute_ppc_and_residuals(id_b1, d, df_15, student_t=False, has_race_slope=False)
    ppc_b1nt = compute_ppc_and_residuals(id_b1nt, d, df_15, student_t=True, has_race_slope=True)

    # Save compact posterior draws for simulator, OOD evaluation, explorer, and plotting
    np.savez_compressed(
        RESULTS_DIR / "bayes_posterior_draws.npz",
        circuits=np.array(d["circuits"]),
        races=np.array(d["races"]),
        season_comps=np.array(d["season_comps"]),
        # B1 Normal
        theta_c=theta_draws,
        gamma_c=gamma_draws,
        tau_c=tau_draws,
        alpha_c=alpha_draws,
        u_ck=u_ck_draws,
        phi_r=phi_draws,
        phi_mean=phi_mean_draws,
        sigma_phi=sigma_phi_draws,
        sigma_eps=sigma_eps_draws,
        sigma_b=sigma_b_draws,
        beta_temp=beta_temp_draws,
        # B1-t
        theta_t_c=theta_t_draws,
        gamma_t_c=gamma_t_draws,
        nu_t=nu_draws,
        # Primary B1-nested-t
        nt_theta_c=nt_theta_draws,
        nt_gamma_c=nt_gamma_draws,
        nt_tau_c=nt_tau_draws,
        nt_tau_race=nt_tau_race_draws,
        nt_alpha_c=nt_alpha_draws,
        nt_u_ck=nt_u_ck_draws,
        nt_s_rc=nt_s_rc_draws,
        nt_phi_r=nt_phi_draws,
        nt_phi_mean=nt_phi_mean_draws,
        nt_sigma_phi=nt_sigma_phi_draws,
        nt_sigma_eps=nt_sigma_eps_draws,
        nt_sigma_b=nt_sigma_b_draws,
        nt_beta_temp=nt_beta_temp_draws,
        nt_nu=nt_nu_draws,
        # B2 Season-C
        theta_sc=theta_sc_draws,
    )

    loo_table = [loo_b1, loo_b3, loo_b4, loo_b5, loo_b6, loo_b2, loo_b1t, loo_b1nt]

    results = {
        "sampling_times_sec": {
            "B1": t_b1,
            "B1t": t_b1t,
            "B1_nested_t": t_b1nt,
            "B2": t_b2,
            "B3": t_b3,
            "B4": t_b4,
            "B5": t_b5,
            "B6": t_b6,
        },
        "diagnostics": {
            "B1": diag_b1,
            "B1t": diag_b1t,
            "B1_nested_t": diag_b1nt,
            "B2": diag_b2,
            "B3": diag_b3,
            "B4": diag_b4,
            "B5": diag_b5,
            "B6": diag_b6,
        },
        "loo_comparison": loo_table,
        "B1_nested_t_params": {
            "theta_c": {c: interval_summary(nt_theta_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "gamma_c_per_10C": {c: interval_summary(nt_gamma_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "tau_c": {c: interval_summary(nt_tau_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "tau_race": {c: interval_summary(nt_tau_race_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "alpha_c": {c: interval_summary(nt_alpha_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "sigma_eps": interval_summary(nt_sigma_eps_draws),
            "sigma_b": interval_summary(nt_sigma_b_draws),
            "beta_temp_within_per_10C": interval_summary(nt_beta_temp_draws),
            "phi_mean": interval_summary(nt_phi_mean_draws),
            "sigma_phi": interval_summary(nt_sigma_phi_draws),
            "nu": interval_summary(nt_nu_draws),
            "H1_contrasts": {
                "soft_minus_medium": interval_summary(nt_theta_draws[:, 0] - nt_theta_draws[:, 1]),
                "medium_minus_hard": interval_summary(nt_theta_draws[:, 1] - nt_theta_draws[:, 2]),
                "soft_minus_hard": interval_summary(nt_theta_draws[:, 0] - nt_theta_draws[:, 2]),
                "prob_full_order_S_gt_M_gt_H": float(
                    np.mean(
                        (nt_theta_draws[:, 0] > nt_theta_draws[:, 1])
                        & (nt_theta_draws[:, 1] > nt_theta_draws[:, 2])
                    )
                ),
            },
        },
        "B1_params": {
            "theta_c": {c: interval_summary(theta_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "gamma_c_per_10C": {c: interval_summary(gamma_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "tau_c": {c: interval_summary(tau_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "alpha_c": {c: interval_summary(alpha_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "sigma_eps": interval_summary(sigma_eps_draws),
            "sigma_b": interval_summary(sigma_b_draws),
            "beta_temp_within_per_10C": interval_summary(beta_temp_draws),
            "H1_contrasts": {
                "soft_minus_medium": interval_summary(theta_draws[:, 0] - theta_draws[:, 1]),
                "medium_minus_hard": interval_summary(theta_draws[:, 1] - theta_draws[:, 2]),
                "soft_minus_hard": interval_summary(theta_draws[:, 0] - theta_draws[:, 2]),
                "prob_full_order_S_gt_M_gt_H": float(
                    np.mean((theta_draws[:, 0] > theta_draws[:, 1]) & (theta_draws[:, 1] > theta_draws[:, 2]))
                ),
            },
        },
        "B1t_params": {
            "theta_c": {c: interval_summary(theta_t_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "gamma_c_per_10C": {c: interval_summary(gamma_t_draws[:, i]) for i, c in enumerate(COMPOUND_ORDER)},
            "nu": interval_summary(nu_draws),
            "H1_contrasts": {
                "soft_minus_medium": interval_summary(theta_t_draws[:, 0] - theta_t_draws[:, 1]),
                "medium_minus_hard": interval_summary(theta_t_draws[:, 1] - theta_t_draws[:, 2]),
            },
        },
        "B2_season_C_params": {
            "theta_sc": {sc: interval_summary(theta_sc_draws[:, i]) for i, sc in enumerate(d["season_comps"])},
            "gamma_global_per_10C": interval_summary(gamma_sc_draws),
            "tau_circ": interval_summary(tau_circ_sc_draws),
        },
        "B3_cliff_params": {
            c: {
                "pre_slope": interval_summary(theta3_draws[:, i]),
                "delta_slope": interval_summary(delta3_draws[:, i]),
                "kappa": interval_summary(kappa3_draws[:, i]),
            }
            for i, c in enumerate(COMPOUND_ORDER)
        },
        "H4_clustering": h4_nested_t,
        "H4_clustering_normal": h4_normal,
        "PPC_B1": ppc_b1,
        "PPC_B1_nested_t": ppc_b1nt,
        "bayes_curves": bayes_curves,
    }

    (RESULTS_DIR / "bayesian_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Stage 2 Primary (B1-nested-t) Headline Summary ===")
    for c in COMPOUND_ORDER:
        th = results["B1_nested_t_params"]["theta_c"][c]
        ga = results["B1_nested_t_params"]["gamma_c_per_10C"][c]
        ta = results["B1_nested_t_params"]["tau_c"][c]
        tr = results["B1_nested_t_params"]["tau_race"][c]
        print(
            f"  {c:<6}: theta={th['mean']:+.4f} [{th['q025']:+.4f}, {th['q975']:+.4f}] | "
            f"gamma/10C={ga['mean']:+.4f} (P>0={ga['prob_gt_0']:.3f}) | "
            f"tau_circ={ta['mean']:.4f} | tau_race={tr['mean']:.4f}"
        )
    print(f"  nu = {results['B1_nested_t_params']['nu']['mean']:.2f} | "
          f"sigma_eps = {results['B1_nested_t_params']['sigma_eps']['mean']:.3f}s")
    print("  H1 P(S>M>H):", results["B1_nested_t_params"]["H1_contrasts"]["prob_full_order_S_gt_M_gt_H"])
    print("  H4 best_k:", h4_nested_t["best_k"], "silhouettes:", h4_nested_t["kmeans_silhouettes"])
    print("  H4 Spearman vs AsphaltAbrasion (Med):", h4_nested_t["correlations_with_pirelli"]["AsphaltAbrasion"])


if __name__ == "__main__":
    main()
