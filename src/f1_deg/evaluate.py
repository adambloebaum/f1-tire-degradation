"""Out-of-sample evaluation (grouped CV, unseen-circuit CV, 2026 OOD) and posterior pit-strategy simulator."""

from __future__ import annotations

import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy import stats
from sklearn.model_selection import GroupKFold

from f1_deg.paths import COMPOUND_ORDER, DATA_DIR, DEFAULT_SEED, RAW_DIR, RESULTS_DIR


def _encode_fold(train_df: pd.DataFrame, circuits_all: list[str]) -> dict:
    races = sorted(train_df["RaceId"].unique())
    drv_races = sorted(train_df["DriverRaceId"].unique())
    race_idx = pd.Categorical(train_df["RaceId"], categories=races).codes.astype(np.int32)
    circ_idx = pd.Categorical(train_df["Circuit"], categories=circuits_all).codes.astype(np.int32)
    dr_idx = pd.Categorical(train_df["DriverRaceId"], categories=drv_races).codes.astype(np.int32)
    dr_race_map = train_df.groupby("DriverRaceId")["RaceId"].first().reindex(drv_races)
    dr_race_idx = pd.Categorical(dr_race_map, categories=races).codes.astype(np.int32)
    comp_idx = pd.Categorical(train_df["Compound"], categories=COMPOUND_ORDER).codes.astype(np.int32)

    race_meds = train_df.groupby("RaceId")["LapTimeSec"].median().reindex(races).to_numpy(dtype=np.float64)
    y_cent = train_df["LapTimeSec"].to_numpy(dtype=np.float64) - race_meds[race_idx]

    rc_keys = sorted(set(zip(comp_idx.tolist(), race_idx.tolist())))
    rc_map = {k: i for i, k in enumerate(rc_keys)}
    rc_idx = np.array([rc_map[(c, r)] for c, r in zip(comp_idx, race_idx)], dtype=np.int32)
    rc_comp = np.array([k[0] for k in rc_keys], dtype=np.int32)
    rc_race = np.array([k[1] for k in rc_keys], dtype=np.int32)
    race_to_circ = train_df.groupby("RaceId")["Circuit"].first().reindex(races)
    race_circ_idx = pd.Categorical(race_to_circ, categories=circuits_all).codes.astype(np.int32)
    rc_circ = race_circ_idx[rc_race]
    race_temp = (
        train_df.groupby("RaceId")["RaceTempCentered"].first().reindex(races).to_numpy(dtype=np.float64) / 10.0
    )
    rc_temp = race_temp[rc_race]
    rc_counts = np.bincount(rc_idx, minlength=len(rc_keys))

    return {
        "races": races,
        "drv_races": drv_races,
        "race_idx": race_idx,
        "circ_idx": circ_idx,
        "dr_idx": dr_idx,
        "dr_race_idx": dr_race_idx,
        "comp_idx": comp_idx,
        "rc_idx": rc_idx,
        "rc_comp": rc_comp,
        "rc_circ": rc_circ,
        "rc_temp": rc_temp,
        "rc_counts": rc_counts,
        "y_cent": y_cent,
        "age": train_df["TyreAge"].to_numpy(dtype=np.float64),
        "lap_c": train_df["LapCentered"].to_numpy(dtype=np.float64),
        "temp_r": train_df["RaceTempCentered"].to_numpy(dtype=np.float64) / 10.0,
        "temp_w": train_df["TrackTempWithinRace"].to_numpy(dtype=np.float64) / 10.0,
    }


def fit_bayes_linear_fold(
    train_df: pd.DataFrame,
    circuits_all: list[str],
    draws: int = 400,
    tune: int = 400,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Fit baseline hierarchical Normal model (B1) on a training fold."""
    d = _encode_fold(train_df, circuits_all)
    n_k = len(circuits_all)
    with pm.Model():
        mu_r = pm.Normal("mu_r", mu=0.0, sigma=1.5, shape=len(d["races"]))
        sigma_b = pm.HalfNormal("sigma_b", sigma=1.5)
        b_ir_total = pm.Normal("b_ir_total", mu=mu_r[d["dr_race_idx"]], sigma=sigma_b, shape=len(d["drv_races"]))

        phi_mean = pm.Normal("phi_mean", mu=-0.06, sigma=0.05)
        sigma_phi = pm.HalfNormal("sigma_phi", sigma=0.05)
        phi_r = pm.Normal("phi_r", mu=phi_mean, sigma=sigma_phi, shape=len(d["races"]))

        alpha_sm = pm.Normal("alpha_sm", mu=-0.5, sigma=1.0, shape=2)
        alpha_c = pm.Deterministic("alpha_c", pt.concatenate([alpha_sm, pt.zeros(1)]))
        beta_temp = pm.Normal("beta_temp", mu=0.0, sigma=0.5)

        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=3)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=3)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=3)
        u_ck = pm.ZeroSumNormal("u_ck", sigma=tau_c[:, None], shape=(3, n_k), n_zerosum_axes=1)

        slope = theta_c[d["comp_idx"]] + gamma_c[d["comp_idx"]] * d["temp_r"] + u_ck[d["comp_idx"], d["circ_idx"]]
        mu = (
            b_ir_total[d["dr_idx"]]
            + phi_r[d["race_idx"]] * d["lap_c"]
            + alpha_c[d["comp_idx"]]
            + beta_temp * d["temp_w"]
            + slope * d["age"]
        )
        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma_eps, observed=d["y_cent"])

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=seed,
            target_accept=0.90,
            progressbar=False,
        )

    post = idata.posterior
    return {
        "circuits": circuits_all,
        "seen_circuits": set(train_df["Circuit"].unique()),
        "theta_c": post["theta_c"].stack(s=("chain", "draw")).values.T,
        "gamma_c": post["gamma_c"].stack(s=("chain", "draw")).values.T,
        "tau_c": post["tau_c"].stack(s=("chain", "draw")).values.T,
        "u_ck": post["u_ck"].stack(s=("chain", "draw")).values.transpose(2, 0, 1),
        "alpha_c": post["alpha_c"].stack(s=("chain", "draw")).values.T,
        "beta_temp": post["beta_temp"].stack(s=("chain", "draw")).values,
        "phi_mean": post["phi_mean"].stack(s=("chain", "draw")).values,
        "sigma_phi": post["sigma_phi"].stack(s=("chain", "draw")).values,
        "sigma_b": post["sigma_b"].stack(s=("chain", "draw")).values,
        "sigma_eps": post["sigma_eps"].stack(s=("chain", "draw")).values,
    }


def fit_bayes_nested_t_fold(
    train_df: pd.DataFrame,
    circuits_all: list[str],
    draws: int = 400,
    tune: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Fit primary hierarchical Student-t model with nested race-within-circuit slopes (B1-nested-t)."""
    d = _encode_fold(train_df, circuits_all)
    n_k = len(circuits_all)
    n_r = len(d["races"])
    n_rc = len(d["rc_comp"])
    dense_ids = np.where(d["rc_counts"] >= 20)[0]
    sparse_ids = np.where(d["rc_counts"] < 20)[0]

    with pm.Model():
        mu_r = pm.Normal("mu_r", mu=0.0, sigma=1.5, shape=n_r)
        sigma_b = pm.HalfNormal("sigma_b", sigma=1.5)
        b_ir_total = pm.Normal("b_ir_total", mu=mu_r[d["dr_race_idx"]], sigma=sigma_b, shape=len(d["drv_races"]))

        phi_mean = pm.Normal("phi_mean", mu=-0.06, sigma=0.05)
        sigma_phi = pm.HalfNormal("sigma_phi", sigma=0.05)
        phi_r = pm.Normal("phi_r", mu=phi_mean, sigma=sigma_phi, shape=n_r)

        alpha_sm = pm.Normal("alpha_sm", mu=-0.5, sigma=1.0, shape=2)
        alpha_c = pm.Deterministic("alpha_c", pt.concatenate([alpha_sm, pt.zeros(1)]))
        beta_temp = pm.Normal("beta_temp", mu=0.0, sigma=0.5)

        theta_c = pm.Normal("theta_c", mu=0.05, sigma=0.10, shape=3)
        gamma_c = pm.Normal("gamma_c", mu=0.0, sigma=0.05, shape=3)
        tau_c = pm.HalfNormal("tau_c", sigma=0.05, shape=3)
        z_u = pm.ZeroSumNormal("z_u", sigma=1.0, shape=(3, n_k), n_zerosum_axes=1)
        u_ck = pm.Deterministic("u_ck", tau_c[:, None] * z_u)

        tau_race = pm.HalfNormal("tau_race", sigma=0.04, shape=3)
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

        c_idx = d["comp_idx"]
        mu = (
            b_ir_total[d["dr_idx"]]
            + phi_r[d["race_idx"]] * d["lap_c"]
            + alpha_c[c_idx]
            + beta_temp * d["temp_w"]
            + s_rc_vec[d["rc_idx"]] * d["age"]
        )
        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0)
        nu = pm.Gamma("nu", alpha=2.0, beta=0.2)
        pm.StudentT("y_obs", nu=nu, mu=mu, sigma=sigma_eps, observed=d["y_cent"])

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=seed,
            target_accept=0.90,
            progressbar=False,
        )

    post = idata.posterior
    return {
        "circuits": circuits_all,
        "seen_circuits": set(train_df["Circuit"].unique()),
        "theta_c": post["theta_c"].stack(s=("chain", "draw")).values.T,
        "gamma_c": post["gamma_c"].stack(s=("chain", "draw")).values.T,
        "tau_c": post["tau_c"].stack(s=("chain", "draw")).values.T,
        "tau_race": post["tau_race"].stack(s=("chain", "draw")).values.T,
        "u_ck": post["u_ck"].stack(s=("chain", "draw")).values.transpose(2, 0, 1),
        "alpha_c": post["alpha_c"].stack(s=("chain", "draw")).values.T,
        "beta_temp": post["beta_temp"].stack(s=("chain", "draw")).values,
        "phi_mean": post["phi_mean"].stack(s=("chain", "draw")).values,
        "sigma_phi": post["sigma_phi"].stack(s=("chain", "draw")).values,
        "sigma_b": post["sigma_b"].stack(s=("chain", "draw")).values,
        "sigma_eps": post["sigma_eps"].stack(s=("chain", "draw")).values,
        "nu": post["nu"].stack(s=("chain", "draw")).values,
    }


def online_student_t_irls(
    Z: np.ndarray,
    r: np.ndarray,
    prior_mean: np.ndarray,
    prior_var: np.ndarray,
    sigma_eps: float,
    nu: float,
    n_iter: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-mixture IRLS Laplace approximation for linear regression under Student-t(nu, 0, sigma_eps) errors.

    Returns (w_hat, post_cov, weights). Reduces identically to conjugate Gaussian regression as nu -> inf.
    """
    prior_prec = np.diag(1.0 / prior_var)
    prior_rhs = prior_prec @ prior_mean
    weights = np.ones(len(r), dtype=float)
    inv_sig2 = 1.0 / (sigma_eps**2)

    w_hat = prior_mean.copy()
    post_prec = prior_prec.copy()
    for _ in range(n_iter):
        prec_obs = weights * inv_sig2
        post_prec = prior_prec + (Z.T * prec_obs) @ Z
        rhs = prior_rhs + Z.T @ (prec_obs * r)
        w_hat = np.linalg.solve(post_prec, rhs)
        resid = r - Z @ w_hat
        weights = (nu + 1.0) / (nu + (resid / sigma_eps) ** 2)

    prec_obs = weights * inv_sig2
    post_prec = prior_prec + (Z.T * prec_obs) @ Z
    post_cov = np.linalg.inv(post_prec)
    return w_hat, post_cov, weights


def fit_lmm_params_fold(train_df: pd.DataFrame) -> dict:
    """Fast Frisch-Waugh-Lovell fixed-effects equivalent of Stage 1 LMM for CV fold benchmarking."""
    d = train_df.copy()
    age = d["TyreAge"].to_numpy(dtype=float)
    lap_c = d["LapCentered"].to_numpy(dtype=float)
    temp_r = d["RaceTempCentered"].to_numpy(dtype=float) / 10.0
    temp_w = d["TrackTempWithinRace"].to_numpy(dtype=float) / 10.0

    X_cols = {
        "alpha_S": (d["Compound"] == "SOFT").to_numpy(dtype=float),
        "alpha_M": (d["Compound"] == "MEDIUM").to_numpy(dtype=float),
        "temp_w": temp_w,
        "lap_c": lap_c,
    }
    for c in COMPOUND_ORDER:
        m = (d["Compound"] == c).to_numpy(dtype=float)
        X_cols[f"age_{c}"] = m * age
        X_cols[f"ageT_{c}"] = m * age * temp_r
    X = pd.DataFrame(X_cols, index=d.index)
    y = d["LapTimeSec"].copy()

    X_dm = X - X.groupby(d["DriverRaceId"]).transform("mean")
    y_dm = y - y.groupby(d["DriverRaceId"]).transform("mean")

    beta, *_ = np.linalg.lstsq(X_dm.to_numpy(), y_dm.to_numpy(), rcond=None)
    params = dict(zip(X.columns, beta))

    resid = y_dm.to_numpy() - X_dm.to_numpy() @ beta
    d["resid"] = resid
    d["age_dm"] = d["TyreAge"] - d.groupby("DriverRaceId")["TyreAge"].transform("mean")
    cc_adj = {}
    for (c, k), g in d.groupby(["Compound", "Circuit"]):
        if len(g) >= 25 and (g["age_dm"] ** 2).sum() > 50.0:
            adj = float((g["age_dm"] * g["resid"]).sum() / ((g["age_dm"] ** 2).sum() + 1e-6))
            cc_adj[(c, k)] = adj

    return {
        "alpha": np.array([params["alpha_S"], params["alpha_M"], 0.0]),
        "beta_temp": float(params["temp_w"]),
        "phi_global": float(params["lap_c"]),
        "theta": np.array([params["age_SOFT"], params["age_MEDIUM"], params["age_HARD"]]),
        "gamma": np.array([params["ageT_SOFT"], params["ageT_MEDIUM"], params["ageT_HARD"]]),
        "cc_adj": cc_adj,
    }


def predict_race_final_stint_bayes(
    race_df: pd.DataFrame,
    ctx_mask: np.ndarray,
    tgt_mask: np.ndarray,
    post: dict,
    rng: np.random.Generator,
    n_draws: int = 350,
    unseen_circuit: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact conjugate Gaussian mid-race update of (b_ir, phi_r) from context laps (baseline B1)."""
    S_total = post["theta_c"].shape[0]
    draw_idx = rng.choice(S_total, size=min(n_draws, S_total), replace=False)

    circuit = str(race_df["Circuit"].iloc[0])
    circ_list = post["circuits"]
    k_idx = (
        circ_list.index(circuit)
        if (circuit in circ_list and not unseen_circuit and circuit in post["seen_circuits"])
        else None
    )

    ctx = race_df.loc[ctx_mask].reset_index(drop=True)
    tgt = race_df.loc[tgt_mask].reset_index(drop=True)

    drvs_all = sorted(set(ctx["Driver"].unique()) | set(tgt["Driver"].unique()))
    drv_to_i = {d: i for i, d in enumerate(drvs_all)}
    n_d = len(drvs_all)

    c_ctx = pd.Categorical(ctx["Compound"], categories=COMPOUND_ORDER).codes
    a_ctx = ctx["TyreAge"].to_numpy(dtype=float)
    l_ctx = ctx["LapCentered"].to_numpy(dtype=float)
    tr_ctx = ctx["RaceTempCentered"].to_numpy(dtype=float) / 10.0
    tw_ctx = ctx["TrackTempWithinRace"].to_numpy(dtype=float) / 10.0
    d_ctx = np.array([drv_to_i[x] for x in ctx["Driver"]], dtype=int)
    y_ctx = ctx["LapTimeSec"].to_numpy(dtype=float)

    y_med = float(np.median(y_ctx))
    y_ctx_c = y_ctx - y_med

    c_tgt = pd.Categorical(tgt["Compound"], categories=COMPOUND_ORDER).codes
    a_tgt = tgt["TyreAge"].to_numpy(dtype=float)
    l_tgt = tgt["LapCentered"].to_numpy(dtype=float)
    tr_tgt = tgt["RaceTempCentered"].to_numpy(dtype=float) / 10.0
    tw_tgt = tgt["TrackTempWithinRace"].to_numpy(dtype=float) / 10.0
    d_tgt = np.array([drv_to_i[x] for x in tgt["Driver"]], dtype=int)

    Z_ctx = np.zeros((len(ctx), n_d + 1), dtype=float)
    Z_ctx[np.arange(len(ctx)), d_ctx] = 1.0
    Z_ctx[:, n_d] = l_ctx
    ZtZ = Z_ctx.T @ Z_ctx

    Z_tgt = np.zeros((len(tgt), n_d + 1), dtype=float)
    Z_tgt[np.arange(len(tgt)), d_tgt] = 1.0
    Z_tgt[:, n_d] = l_tgt

    mu_samples = np.empty((len(draw_idx), len(tgt)), dtype=float)
    y_pred_samples = np.empty((len(draw_idx), len(tgt)), dtype=float)

    for ii, s in enumerate(draw_idx):
        th = post["theta_c"][s]
        ga = post["gamma_c"][s]
        al = post["alpha_c"][s]
        bt = post["beta_temp"][s]
        sig_e = post["sigma_eps"][s]
        sig_b = post["sigma_b"][s]
        phi_m = post["phi_mean"][s]
        sig_p = post["sigma_phi"][s]

        if k_idx is not None:
            u_k = post["u_ck"][s, :, k_idx]
        else:
            u_k = rng.normal(0.0, post["tau_c"][s])

        known_ctx = al[c_ctx] + bt * tw_ctx + (th[c_ctx] + ga[c_ctx] * tr_ctx + u_k[c_ctx]) * a_ctx
        known_tgt = al[c_tgt] + bt * tw_tgt + (th[c_tgt] + ga[c_tgt] * tr_tgt + u_k[c_tgt]) * a_tgt
        r_ctx = y_ctx_c - known_ctx

        prior_var = np.full(n_d + 1, sig_b**2 + 4.0)
        prior_var[n_d] = sig_p**2
        prior_prec = np.diag(1.0 / prior_var)
        prior_mean = np.zeros(n_d + 1)
        prior_mean[n_d] = phi_m

        post_prec = prior_prec + ZtZ / (sig_e**2)
        post_cov = np.linalg.inv(post_prec)
        rhs = prior_prec @ prior_mean + (Z_ctx.T @ r_ctx) / (sig_e**2)
        post_mean = post_cov @ rhs

        w_draw = rng.multivariate_normal(post_mean, post_cov)
        mu_tgt = y_med + known_tgt + Z_tgt @ w_draw
        mu_samples[ii] = mu_tgt
        y_pred_samples[ii] = mu_tgt + rng.normal(0.0, sig_e, size=len(tgt))

    return (
        mu_samples.mean(axis=0),
        np.quantile(y_pred_samples, 0.05, axis=0),
        np.quantile(y_pred_samples, 0.95, axis=0),
    )


def predict_race_final_stint_nested_t(
    race_df: pd.DataFrame,
    ctx_mask: np.ndarray,
    tgt_mask: np.ndarray,
    post: dict,
    rng: np.random.Generator,
    n_draws: int = 350,
    unseen_circuit: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust Student-t IRLS mid-race update of (b_ir, phi_r, v_Sr, v_Mr, v_Hr) for B1-nested-t.

    Propagates both nested race-within-circuit slope drift (tau_race) and heavy-tailed lap noise (nu),
    updating race-weekend degradation shifts online from Stint 1+2 laps without letting outlier laps
    corrupt phi_r or v_cr.
    """
    S_total = post["theta_c"].shape[0]
    draw_idx = rng.choice(S_total, size=min(n_draws, S_total), replace=False)

    circuit = str(race_df["Circuit"].iloc[0])
    circ_list = post["circuits"]
    k_idx = (
        circ_list.index(circuit)
        if (circuit in circ_list and not unseen_circuit and circuit in post["seen_circuits"])
        else None
    )

    ctx = race_df.loc[ctx_mask].reset_index(drop=True)
    tgt = race_df.loc[tgt_mask].reset_index(drop=True)

    drvs_all = sorted(set(ctx["Driver"].unique()) | set(tgt["Driver"].unique()))
    drv_to_i = {d: i for i, d in enumerate(drvs_all)}
    n_d = len(drvs_all)

    c_ctx = pd.Categorical(ctx["Compound"], categories=COMPOUND_ORDER).codes
    a_ctx = ctx["TyreAge"].to_numpy(dtype=float)
    l_ctx = ctx["LapCentered"].to_numpy(dtype=float)
    tr_ctx = ctx["RaceTempCentered"].to_numpy(dtype=float) / 10.0
    tw_ctx = ctx["TrackTempWithinRace"].to_numpy(dtype=float) / 10.0
    d_ctx = np.array([drv_to_i[x] for x in ctx["Driver"]], dtype=int)
    y_ctx = ctx["LapTimeSec"].to_numpy(dtype=float)

    y_med = float(np.median(y_ctx))
    y_ctx_c = y_ctx - y_med

    c_tgt = pd.Categorical(tgt["Compound"], categories=COMPOUND_ORDER).codes
    a_tgt = tgt["TyreAge"].to_numpy(dtype=float)
    l_tgt = tgt["LapCentered"].to_numpy(dtype=float)
    tr_tgt = tgt["RaceTempCentered"].to_numpy(dtype=float) / 10.0
    tw_tgt = tgt["TrackTempWithinRace"].to_numpy(dtype=float) / 10.0
    d_tgt = np.array([drv_to_i[x] for x in tgt["Driver"]], dtype=int)

    # State vector w = [b_0..b_{D-1}, phi_r, v_SOFT, v_MEDIUM, v_HARD]
    Z_ctx = np.zeros((len(ctx), n_d + 4), dtype=float)
    Z_ctx[np.arange(len(ctx)), d_ctx] = 1.0
    Z_ctx[:, n_d] = l_ctx
    for ci in range(3):
        Z_ctx[:, n_d + 1 + ci] = a_ctx * (c_ctx == ci)

    Z_tgt = np.zeros((len(tgt), n_d + 4), dtype=float)
    Z_tgt[np.arange(len(tgt)), d_tgt] = 1.0
    Z_tgt[:, n_d] = l_tgt
    for ci in range(3):
        Z_tgt[:, n_d + 1 + ci] = a_tgt * (c_tgt == ci)

    mu_samples = np.empty((len(draw_idx), len(tgt)), dtype=float)
    y_pred_samples = np.empty((len(draw_idx), len(tgt)), dtype=float)

    for ii, s in enumerate(draw_idx):
        th = post["theta_c"][s]
        ga = post["gamma_c"][s]
        al = post["alpha_c"][s]
        bt = post["beta_temp"][s]
        sig_e = post["sigma_eps"][s]
        sig_b = post["sigma_b"][s]
        phi_m = post["phi_mean"][s]
        sig_p = post["sigma_phi"][s]
        tau_c = post["tau_c"][s]
        tau_r = post["tau_race"][s]
        nu_s = post["nu"][s]

        prior_var = np.full(n_d + 4, sig_b**2 + 4.0)
        prior_var[n_d] = sig_p**2

        if k_idx is not None:
            u_k = post["u_ck"][s, :, k_idx]
            prior_var[n_d + 1 :] = np.maximum(tau_r**2, 1e-6)
        else:
            # Unseen circuit: absorb unknown u_ck + v_cr directly into online-updated state v
            u_k = np.zeros(3, dtype=float)
            prior_var[n_d + 1 :] = np.maximum(tau_c**2 + tau_r**2, 1e-6)

        prior_mean = np.zeros(n_d + 4, dtype=float)
        prior_mean[n_d] = phi_m

        known_ctx = al[c_ctx] + bt * tw_ctx + (th[c_ctx] + ga[c_ctx] * tr_ctx + u_k[c_ctx]) * a_ctx
        known_tgt = al[c_tgt] + bt * tw_tgt + (th[c_tgt] + ga[c_tgt] * tr_tgt + u_k[c_tgt]) * a_tgt
        r_ctx = y_ctx_c - known_ctx

        w_hat, post_cov, _ = online_student_t_irls(
            Z_ctx, r_ctx, prior_mean, prior_var, sigma_eps=sig_e, nu=nu_s, n_iter=5
        )
        w_draw = rng.multivariate_normal(w_hat, post_cov)
        mu_tgt = y_med + known_tgt + Z_tgt @ w_draw
        mu_samples[ii] = mu_tgt
        y_pred_samples[ii] = mu_tgt + sig_e * rng.standard_t(nu_s, size=len(tgt))

    return (
        mu_samples.mean(axis=0),
        np.quantile(y_pred_samples, 0.05, axis=0),
        np.quantile(y_pred_samples, 0.95, axis=0),
    )


def predict_race_final_stint_baselines(
    race_df: pd.DataFrame,
    ctx_mask: np.ndarray,
    tgt_mask: np.ndarray,
    lmm_p: dict,
    gbm_model,
    feature_cols: list[str],
    circuit_cats: list[str],
) -> dict[str, np.ndarray]:
    """Compute predictions for Stint-Mean, Lap-Only Linear, Stage-1 LMM, and LightGBM baselines."""
    ctx = race_df.loc[ctx_mask].copy().reset_index(drop=True)
    tgt = race_df.loc[tgt_mask].copy().reset_index(drop=True)

    # 1. Stint-mean baseline
    drv_means = ctx.groupby("Driver")["LapTimeSec"].mean().to_dict()
    race_ctx_mean = float(ctx["LapTimeSec"].mean())
    pred_stint_mean = tgt["Driver"].map(lambda d: drv_means.get(d, race_ctx_mean)).to_numpy(dtype=float)

    # 2. Race-lap-only linear baseline
    drvs = sorted(set(ctx["Driver"].unique()) | set(tgt["Driver"].unique()))
    drv_to_i = {d: i for i, d in enumerate(drvs)}
    n_d = len(drvs)
    Z_ctx = np.zeros((len(ctx), n_d + 1), dtype=float)
    Z_ctx[np.arange(len(ctx)), [drv_to_i[d] for d in ctx["Driver"]]] = 1.0
    Z_ctx[:, n_d] = ctx["LapCentered"].to_numpy(dtype=float)
    Z_tgt = np.zeros((len(tgt), n_d + 1), dtype=float)
    Z_tgt[np.arange(len(tgt)), [drv_to_i[d] for d in tgt["Driver"]]] = 1.0
    Z_tgt[:, n_d] = tgt["LapCentered"].to_numpy(dtype=float)

    y_med = float(ctx["LapTimeSec"].median())
    P = np.diag(np.concatenate([np.full(n_d, 1e-4), [1.0 / (0.05**2)]]))
    m0 = np.zeros(n_d + 1)
    m0[n_d] = -0.06
    w_lap = np.linalg.solve(Z_ctx.T @ Z_ctx + P, Z_ctx.T @ (ctx["LapTimeSec"].to_numpy() - y_med) + P @ m0)
    pred_lap_only = y_med + Z_tgt @ w_lap

    # 3. Frequentist LMM
    circ = str(race_df["Circuit"].iloc[0])

    def known_lmm(sub: pd.DataFrame) -> np.ndarray:
        c_idx = pd.Categorical(sub["Compound"], categories=COMPOUND_ORDER).codes
        adj = np.array([lmm_p["cc_adj"].get((c, circ), 0.0) for c in sub["Compound"]], dtype=float)
        slope = lmm_p["theta"][c_idx] + lmm_p["gamma"][c_idx] * (sub["RaceTempCentered"].to_numpy() / 10.0) + adj
        return (
            lmm_p["alpha"][c_idx]
            + lmm_p["beta_temp"] * (sub["TrackTempWithinRace"].to_numpy() / 10.0)
            + slope * sub["TyreAge"].to_numpy()
        )

    k_ctx = known_lmm(ctx)
    k_tgt = known_lmm(tgt)
    P_lmm = np.diag(np.concatenate([np.full(n_d, 0.05), [1.0 / (0.04**2)]]))
    m0_lmm = np.zeros(n_d + 1)
    m0_lmm[n_d] = lmm_p["phi_global"]
    w_lmm = np.linalg.solve(
        Z_ctx.T @ Z_ctx + P_lmm,
        Z_ctx.T @ (ctx["LapTimeSec"].to_numpy() - y_med - k_ctx) + P_lmm @ m0_lmm,
    )
    pred_lmm = y_med + k_tgt + Z_tgt @ w_lmm

    # 4. LightGBM black-box baseline
    def build_gbm_X(sub: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(
            {
                "Circuit": pd.Categorical(sub["Circuit"], categories=circuit_cats).codes,
                "Compound": pd.Categorical(sub["Compound"], categories=COMPOUND_ORDER).codes,
                "AbsCompoundNum": sub["AbsCompoundNum"].to_numpy(dtype=float),
                "TyreAge": sub["TyreAge"].to_numpy(dtype=float),
                "FreshTyre": sub["FreshTyre"].astype(int).to_numpy(dtype=float),
                "LapNumber": sub["LapNumber"].to_numpy(dtype=float),
                "LapFrac": sub["LapFrac"].to_numpy(dtype=float),
                "TotalRaceLaps": sub["TotalRaceLaps"].to_numpy(dtype=float),
                "TrackTemp": sub["TrackTemp"].to_numpy(dtype=float),
                "RaceMeanTrackTemp": sub["RaceMeanTrackTemp"].to_numpy(dtype=float),
                "TrackTempWithinRace": sub["TrackTempWithinRace"].to_numpy(dtype=float),
            }
        )
        return X[feature_cols]

    gbm_ctx_eff = gbm_model.predict(build_gbm_X(ctx), num_threads=1)
    gbm_tgt_eff = gbm_model.predict(build_gbm_X(tgt), num_threads=1)
    ctx_off = ctx["LapTimeSec"].to_numpy() - gbm_ctx_eff
    off_map = pd.Series(ctx_off).groupby(ctx["Driver"]).mean().to_dict()
    default_off = float(np.mean(ctx_off))
    drv_off = tgt["Driver"].map(lambda d: off_map.get(d, default_off)).to_numpy(dtype=float)
    pred_gbm = drv_off + gbm_tgt_eff

    return {
        "stint_mean": pred_stint_mean,
        "lap_only": pred_lap_only,
        "lmm": pred_lmm,
        "gbm": pred_gbm,
    }


def fit_gbm_fold(
    train_df: pd.DataFrame,
    circuit_cats: list[str],
    seed: int = DEFAULT_SEED,
) -> tuple[lgb.LGBMRegressor, list[str]]:
    """Train LightGBM on driver-race-demeaned lap times using the same race/tire features."""
    feature_cols = [
        "Circuit",
        "Compound",
        "AbsCompoundNum",
        "TyreAge",
        "FreshTyre",
        "LapNumber",
        "LapFrac",
        "TotalRaceLaps",
        "TrackTemp",
        "RaceMeanTrackTemp",
        "TrackTempWithinRace",
    ]
    X = pd.DataFrame(
        {
            "Circuit": pd.Categorical(train_df["Circuit"], categories=circuit_cats).codes,
            "Compound": pd.Categorical(train_df["Compound"], categories=COMPOUND_ORDER).codes,
            "AbsCompoundNum": train_df["AbsCompoundNum"].to_numpy(dtype=float),
            "TyreAge": train_df["TyreAge"].to_numpy(dtype=float),
            "FreshTyre": train_df["FreshTyre"].astype(int).to_numpy(dtype=float),
            "LapNumber": train_df["LapNumber"].to_numpy(dtype=float),
            "LapFrac": train_df["LapFrac"].to_numpy(dtype=float),
            "TotalRaceLaps": train_df["TotalRaceLaps"].to_numpy(dtype=float),
            "TrackTemp": train_df["TrackTemp"].to_numpy(dtype=float),
            "RaceMeanTrackTemp": train_df["RaceMeanTrackTemp"].to_numpy(dtype=float),
            "TrackTempWithinRace": train_df["TrackTempWithinRace"].to_numpy(dtype=float),
        }
    )[feature_cols]
    y_dm = (
        train_df["LapTimeSec"] - train_df.groupby("DriverRaceId")["LapTimeSec"].transform("mean")
    ).to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )
        model.fit(X, y_dm)
    return model, feature_cols


def summarize_eval(records: list[dict], label: str) -> dict:
    """Aggregate overall RMSE/MAE, 90% PPI coverage, and paired per-race tests vs primary B1-nested-t."""
    df_p = pd.DataFrame(records)
    models = ["stint_mean", "lap_only", "gbm", "lmm", "bayes_normal", "bayes_nested_t"]
    overall = {}
    for m in models:
        err = df_p[f"pred_{m}"] - df_p["y_true"]
        overall[m] = {
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)),
        }

    for bm in ("bayes_normal", "bayes_nested_t"):
        lo_col = f"{bm}_lo90"
        hi_col = f"{bm}_hi90"
        overall[bm]["ppi90_coverage"] = float(
            np.mean((df_p["y_true"] >= df_p[lo_col]) & (df_p["y_true"] <= df_p[hi_col]))
        )
        overall[bm]["ppi90_mean_width"] = float(np.mean(df_p[hi_col] - df_p[lo_col]))

    race_rows = []
    for rid, g in df_p.groupby("RaceId"):
        row = {"RaceId": rid, "Circuit": str(g["Circuit"].iloc[0]), "n_laps": len(g)}
        for m in models:
            e = g[f"pred_{m}"] - g["y_true"]
            row[f"rmse_{m}"] = float(np.sqrt(np.mean(e**2)))
            row[f"mae_{m}"] = float(np.mean(np.abs(e)))
        for bm in ("bayes_normal", "bayes_nested_t"):
            row[f"cov90_{bm}"] = float(
                np.mean((g["y_true"] >= g[f"{bm}_lo90"]) & (g["y_true"] <= g[f"{bm}_hi90"]))
            )
        race_rows.append(row)
    rdf = pd.DataFrame(race_rows)

    for m in models:
        overall[m]["median_race_rmse"] = float(rdf[f"rmse_{m}"].median())

    paired = {}
    for m in ["stint_mean", "lap_only", "gbm", "lmm", "bayes_normal"]:
        diff_rmse = rdf[f"rmse_{m}"] - rdf["rmse_bayes_nested_t"]
        diff_mae = rdf[f"mae_{m}"] - rdf["mae_bayes_nested_t"]
        t_stat, t_p = stats.ttest_rel(rdf[f"rmse_{m}"], rdf["rmse_bayes_nested_t"])
        w_stat, w_p = stats.wilcoxon(diff_rmse)
        paired[f"{m}_vs_bayes_nested_t"] = {
            "mean_rmse_diff_sec": float(diff_rmse.mean()),
            "median_rmse_diff_sec": float(diff_rmse.median()),
            "mean_mae_diff_sec": float(diff_mae.mean()),
            "nested_t_win_rate_races": float((diff_rmse > 0).mean()),
            "n_races": len(rdf),
            "paired_t_stat": float(t_stat),
            "paired_t_p": float(t_p),
            "wilcoxon_stat": float(w_stat),
            "wilcoxon_p": float(w_p),
        }

    return {
        "label": label,
        "forecast_protocol": "driver_stint_start_prior_completed_laps",
        "n_target_laps": len(df_p),
        "n_races": len(rdf),
        "overall": overall,
        "paired_tests": paired,
        "per_race_summary": race_rows,
    }


def forecast_windows(
    race: pd.DataFrame,
    history: pd.DataFrame,
    ref_temp: float,
    estimated_laps: int,
):
    """Score clean final stints, issuing one forecast per driver at the actual stint start."""
    # Eligibility and the eventual scoring mask are retrospective. Neither selects
    # the drivers whose observations can inform the pace update.
    counts = race.groupby("Driver")["IsFinalStint"].agg(["sum", "size"])
    eligible = counts.index[(counts["sum"] >= 3) & (counts["size"] - counts["sum"] >= 3)]
    if len(eligible) < 3:
        return
    targets = race[race["IsFinalStint"] & race["Driver"].isin(eligible)]
    starts = history.groupby(["Driver", "Stint"])["StintStartTS"].first()
    for driver, actual in targets.groupby("Driver"):
        first = actual.iloc[0]
        cutoff = starts.get((driver, first["Stint"]))
        if pd.isna(cutoff):
            continue
        prior = history[
            (history["LapEndTS"] < cutoff)
            & (history["ExcludedAtTS"].isna() | (history["ExcludedAtTS"] > cutoff))
        ]
        median = prior["LapTimeSec"].median()
        ctx = prior[prior["NoTraffic_15"] & prior["LapTimeSec"].between(0.90 * median, 1.07 * median)]
        if (ctx["Driver"] == driver).sum() < 3:
            continue
        weather = prior.sort_values("LapStartTS")["TrackTempAsOf"].dropna()
        mean_temp = float(weather.mean()) if len(weather) else ref_temp
        latest = float(weather.iloc[-1]) if len(weather) else ref_temp

        # Forecast the whole planned stint before selecting which laps to score.
        # Neither the number of later clean laps nor their times change the draws.
        start_lap = int(first["LapNumber"] - first["TyreLife"] + first["TyreAgeAtStart"] + 1)
        # A fixed horizon covers every race here, including ones that run
        # longer than the training estimate. Only observed clean laps are scored.
        laps = np.arange(start_lap, start_lap + 100)
        plan = pd.DataFrame(
            {
                **{k: first[k] for k in ("Circuit", "Driver", "Compound", "AbsCompoundNum", "FreshTyre")},
                "LapNumber": laps,
                "TyreLife": first["TyreAgeAtStart"] + 1 + laps - start_lap,
                "TrackTemp": latest,
            }
        )
        observed = ctx[list(plan.columns.drop("TrackTemp")) + ["LapTimeSec"]].copy()
        observed["TrackTemp"] = ctx["TrackTempAsOf"].fillna(mean_temp)
        frame = pd.concat([observed, plan], ignore_index=True)
        frame["TotalRaceLaps"] = max(estimated_laps, start_lap)
        frame["TyreAge"] = frame["TyreLife"] - 1.0
        frame["LapFrac"] = frame["LapNumber"] / frame["TotalRaceLaps"]
        frame["LapCentered"] = frame["LapNumber"] - frame["TotalRaceLaps"] / 2.0
        frame["RaceMeanTrackTemp"] = mean_temp
        frame["RaceTempCentered"] = mean_temp - ref_temp
        frame["TrackTempWithinRace"] = frame["TrackTemp"] - mean_temp
        yield frame, frame.index.to_numpy() < len(ctx), actual, start_lap


def score_forecasts(
    held_out: pd.DataFrame,
    post_norm: dict,
    post_nt: dict,
    lmm_p: dict,
    gbm_m: lgb.LGBMRegressor,
    feat_cols: list[str],
    circuits_all: list[str],
    training: pd.DataFrame,
    n_draws: int,
    seed: int,
    unseen_circuit: bool = False,
) -> list[dict]:
    """Apply the same timestamped context and planned lap features to all six models."""
    history = pd.read_parquet(DATA_DIR / "forecast_laps.parquet").groupby("RaceId")
    ref_temp = float(training["TrackTemp"].mean())
    # The feed's TotalRaceLaps is the maximum recorded lap. Estimate race
    # distance from training races only, including for unseen circuits.
    distances = training.drop_duplicates("RaceId")
    by_circuit = distances.groupby("Circuit")["TotalRaceLaps"].median()
    typical = distances["TotalRaceLaps"].median()
    records = []
    for rid, race in held_out.groupby("RaceId"):
        circ = str(race["Circuit"].iloc[0])
        unseen = unseen_circuit or circ not in post_norm["seen_circuits"]
        estimated_laps = round(by_circuit.get(circ, typical))
        for frame, ctx, actual, start_lap in forecast_windows(
            race, history.get_group(rid), ref_temp, estimated_laps
        ):
            rng = np.random.default_rng(
                [seed, int(actual["SessionKey"].iloc[0]), int(actual["DriverNumber"].iloc[0])]
            )
            bn_pred, bn_lo, bn_hi = predict_race_final_stint_bayes(
                frame, ctx, ~ctx, post_norm, rng, n_draws=n_draws, unseen_circuit=unseen
            )
            nt_pred, nt_lo, nt_hi = predict_race_final_stint_nested_t(
                frame, ctx, ~ctx, post_nt, rng, n_draws=n_draws, unseen_circuit=unseen
            )
            base_preds = predict_race_final_stint_baselines(
                frame, ctx, ~ctx, lmm_p, gbm_m, feat_cols, circuits_all
            )
            for lap in actual.itertuples():
                i = int(lap.LapNumber) - start_lap
                records.append(
                    {
                        "RaceId": rid,
                        "Circuit": circ,
                        "Driver": lap.Driver,
                        "Compound": lap.Compound,
                        "TyreAge": float(lap.TyreAge),
                        "y_true": float(lap.LapTimeSec),
                        "pred_bayes_normal": float(bn_pred[i]),
                        "bayes_normal_lo90": float(bn_lo[i]),
                        "bayes_normal_hi90": float(bn_hi[i]),
                        "pred_bayes_nested_t": float(nt_pred[i]),
                        "bayes_nested_t_lo90": float(nt_lo[i]),
                        "bayes_nested_t_hi90": float(nt_hi[i]),
                        **{f"pred_{name}": float(pred[i]) for name, pred in base_preds.items()},
                    }
                )
    return records


def evaluate_cv(
    df_train: pd.DataFrame,
    group_col: str,
    label: str,
    unseen_circuit: bool,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Run 5-fold grouped CV by RaceId (forecasting) or Circuit (unseen-circuit generalization)."""
    gkf = GroupKFold(n_splits=5)
    circuits_all = sorted(df_train["Circuit"].unique())
    records = []

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df_train, groups=df_train[group_col])):
        t0 = time.time()
        tr = df_train.iloc[tr_idx].copy()
        te = df_train.iloc[te_idx].copy()
        ref_temp = float(tr["TrackTemp"].mean())
        tr["RaceTempCentered"] = tr["RaceMeanTrackTemp"] - ref_temp

        post_norm = fit_bayes_linear_fold(tr, circuits_all, draws=400, tune=400, seed=seed + fold)
        post_nt = fit_bayes_nested_t_fold(tr, circuits_all, draws=400, tune=500, seed=seed + 100 + fold)
        lmm_p = fit_lmm_params_fold(tr)
        gbm_m, feat_cols = fit_gbm_fold(tr, circuits_all, seed=seed + fold)

        fold_records = score_forecasts(
            te, post_norm, post_nt, lmm_p, gbm_m, feat_cols, circuits_all,
            tr, 300, seed + fold, unseen_circuit,
        )
        records.extend(fold_records)
        n_eval_races = len({row["RaceId"] for row in fold_records})
        print(f"  [{label}] fold {fold + 1}/5 done ({n_eval_races} races, {time.time() - t0:.1f}s)", flush=True)

    return summarize_eval(records, label)


def evaluate_2026_ood(df_train: pd.DataFrame, df_ood: pd.DataFrame, seed: int = DEFAULT_SEED) -> dict:
    """Evaluate models trained on all 2023-2025 races on the unseen 2026 regulation era."""
    circuits_all = sorted(df_train["Circuit"].unique())

    npz = np.load(RESULTS_DIR / "bayes_posterior_draws.npz", allow_pickle=True)
    post_norm = {
        "circuits": list(npz["circuits"]),
        "seen_circuits": set(npz["circuits"]),
        "theta_c": npz["theta_c"],
        "gamma_c": npz["gamma_c"],
        "tau_c": npz["tau_c"],
        "u_ck": npz["u_ck"],
        "alpha_c": npz["alpha_c"],
        "beta_temp": npz["beta_temp"],
        "phi_mean": npz["phi_mean"],
        "sigma_phi": npz["sigma_phi"],
        "sigma_b": npz["sigma_b"],
        "sigma_eps": npz["sigma_eps"],
    }
    post_nt = {
        "circuits": list(npz["circuits"]),
        "seen_circuits": set(npz["circuits"]),
        "theta_c": npz["nt_theta_c"],
        "gamma_c": npz["nt_gamma_c"],
        "tau_c": npz["nt_tau_c"],
        "tau_race": npz["nt_tau_race"],
        "u_ck": npz["nt_u_ck"],
        "alpha_c": npz["nt_alpha_c"],
        "beta_temp": npz["nt_beta_temp"],
        "phi_mean": npz["nt_phi_mean"],
        "sigma_phi": npz["nt_sigma_phi"],
        "sigma_b": npz["nt_sigma_b"],
        "sigma_eps": npz["nt_sigma_eps"],
        "nu": npz["nt_nu"],
    }
    lmm_p = fit_lmm_params_fold(df_train)
    gbm_m, feat_cols = fit_gbm_fold(df_train, circuits_all, seed=seed)

    records = score_forecasts(
        df_ood, post_norm, post_nt, lmm_p, gbm_m, feat_cols, circuits_all,
        df_train, 350, seed + 2026,
    )
    return summarize_eval(records, "ood_2026_final_stint")


def sim_plan_draws(
    L: int,
    comp_seq: list[int],
    pit_laps: list[int],
    slope_draws: np.ndarray,
    alpha_draws: np.ndarray,
    phi_draws: np.ndarray,
    pit_loss_draws: np.ndarray,
) -> np.ndarray:
    """Vectorized total relative race time (seconds) across S posterior draws."""
    laps = np.arange(1, L + 1, dtype=float)
    lap_c = laps - L / 2.0
    bounds = [0] + list(pit_laps) + [L]
    comp_arr = np.empty(L, dtype=int)
    age_arr = np.empty(L, dtype=float)
    for st_i, c_code in enumerate(comp_seq):
        a0, a1 = bounds[st_i], bounds[st_i + 1]
        comp_arr[a0:a1] = c_code
        age_arr[a0:a1] = np.arange(a1 - a0, dtype=float)

    alpha_sum = alpha_draws[:, comp_arr].sum(axis=1)
    deg_sum = (slope_draws[:, comp_arr] * age_arr[None, :]).sum(axis=1)
    lap_sum = phi_draws * lap_c.sum()
    return alpha_sum + deg_sum + lap_sum + len(pit_laps) * pit_loss_draws


def run_strategy_simulator(df_train: pd.DataFrame, seed: int = DEFAULT_SEED) -> dict:
    """Simulate 1-stop vs 2-stop race strategies from B1-nested-t posterior and compare with actual team choices."""
    npz = np.load(RESULTS_DIR / "bayes_posterior_draws.npz", allow_pickle=True)
    pit_df = pd.read_csv(DATA_DIR / "pit_loss_by_circuit.csv")
    pit_map = {
        r["Circuit"]: (float(r["median_pit_loss"]), max(0.5, float(r["iqr_pit_loss"]) / 1.35))
        for _, r in pit_df.iterrows()
    }
    overall_pit = float(pit_df["median_pit_loss"].median())

    circuits_list = list(npz["circuits"])
    races_list = list(npz["races"])
    theta_c = npz["nt_theta_c"]
    gamma_c = npz["nt_gamma_c"]
    u_ck = npz["nt_u_ck"]
    tau_race = npz["nt_tau_race"]
    alpha_c = npz["nt_alpha_c"]
    phi_r = npz["nt_phi_r"]

    rng = np.random.default_rng(seed + 99)
    S_use = 400
    s_idx = rng.choice(theta_c.shape[0], size=min(S_use, theta_c.shape[0]), replace=False)

    raw = pd.read_parquet(RAW_DIR / "laps_2023_2026.parquet")
    raw_24_25 = raw[(raw["Year"].isin([2024, 2025])) & (~raw["WetRace"])].copy()

    race_evals = []
    showcase_races = {}
    showcase_targets = {
        "2024_01": "Bahrain 2024",
        "2024_10": "Spain 2024",
        "2024_16": "Italy (Monza) 2024",
        "2025_05": "Saudi Arabia 2025",
    }

    for rid, g in df_train[df_train["Year"].isin([2024, 2025])].groupby("RaceId"):
        if rid not in races_list:
            continue
        r_idx = races_list.index(rid)
        circ = str(g["Circuit"].iloc[0])
        k_idx = circuits_list.index(circ)
        L = int(g["TotalRaceLaps"].iloc[0])
        temp_r = float(g["RaceTempCentered"].iloc[0]) / 10.0

        pit_med, pit_sd = pit_map.get(circ, (overall_pit, 1.0))
        pit_draws = rng.normal(pit_med, min(pit_sd, 1.2), size=len(s_idx))
        # Ex-ante pre-race simulation: include circuit posterior + race-to-race drift uncertainty v_cr ~ N(0, tau_race)
        v_new = rng.normal(0.0, tau_race[s_idx])
        slope_draws = theta_c[s_idx] + gamma_c[s_idx] * temp_r + u_ck[s_idx, :, k_idx] + v_new
        alpha_d = alpha_c[s_idx]
        phi_d = phi_r[s_idx, r_idx]

        one_stop_candidates = []
        p1_grid = list(range(max(10, int(0.22 * L)), min(L - 10, int(0.72 * L)) + 1, 2))
        for seq_name, seq in [("M-H", [1, 2]), ("S-H", [0, 2]), ("S-M", [0, 1])]:
            for p1 in p1_grid:
                t_draws = sim_plan_draws(L, seq, [p1], slope_draws, alpha_d, phi_d, pit_draws)
                one_stop_candidates.append((seq_name, [p1], t_draws))

        two_stop_candidates = []
        p_step = max(3, L // 18)
        for seq_name, seq in [
            ("S-H-H", [0, 2, 2]),
            ("M-H-M", [1, 2, 1]),
            ("S-M-H", [0, 1, 2]),
            ("M-H-H", [1, 2, 2]),
            ("S-H-S", [0, 2, 0]),
        ]:
            for p1 in range(max(9, int(0.18 * L)), int(0.45 * L) + 1, p_step):
                for p2 in range(p1 + max(10, int(0.22 * L)), min(L - 9, int(0.80 * L)) + 1, p_step):
                    t_draws = sim_plan_draws(L, seq, [p1, p2], slope_draws, alpha_d, phi_d, pit_draws)
                    two_stop_candidates.append((seq_name, [p1, p2], t_draws))

        best_1 = min(one_stop_candidates, key=lambda x: float(np.mean(x[2])))
        best_2 = min(two_stop_candidates, key=lambda x: float(np.mean(x[2])))

        diff_2_minus_1 = best_2[2] - best_1[2]
        prob_2stop_faster = float(np.mean(diff_2_minus_1 < 0.0))
        q05_diff = float(np.quantile(diff_2_minus_1, 0.05))
        q95_diff = float(np.quantile(diff_2_minus_1, 0.95))
        model_rec_stops = 2 if float(np.mean(diff_2_minus_1)) < 0 else 1

        rg = raw_24_25[raw_24_25["RaceId"] == rid]
        actual_stops = []
        actual_first_pit = []
        winner_stops = None
        for _, dg in rg.groupby("DriverNumber"):
            if dg["LapNumber"].max() >= L - 2:
                n_stints = int(dg["Stint"].dropna().nunique())
                n_stops = max(0, n_stints - 1)
                if n_stops in (1, 2, 3):
                    actual_stops.append(n_stops)
                    pit_laps_d = dg.loc[dg["IsPitInLap"], "LapNumber"].sort_values().tolist()
                    if pit_laps_d:
                        actual_first_pit.append(int(pit_laps_d[0]))
                    final_pos = dg.loc[dg["LapNumber"] == dg["LapNumber"].max(), "PositionOnLap"].iloc[0]
                    if final_pos == 1:
                        winner_stops = n_stops

        if not actual_stops:
            continue
        modal_actual_stops = int(pd.Series(actual_stops).mode().iloc[0])
        frac_2plus_actual = float(np.mean([s >= 2 for s in actual_stops]))
        ambiguous_90 = q05_diff <= 0.0 <= q95_diff
        actual_in_band = (modal_actual_stops == model_rec_stops) or (ambiguous_90 and modal_actual_stops in (1, 2))

        race_evals.append(
            {
                "RaceId": rid,
                "Circuit": circ,
                "TotalRaceLaps": L,
                "PitLossMedSec": pit_med,
                "best_1stop_plan": best_1[0],
                "best_1stop_pit": best_1[1][0],
                "best_2stop_plan": best_2[0],
                "best_2stop_pits": best_2[1],
                "mean_T2_minus_T1_sec": float(np.mean(diff_2_minus_1)),
                "q05_T2_minus_T1_sec": q05_diff,
                "q95_T2_minus_T1_sec": q95_diff,
                "prob_2stop_faster": prob_2stop_faster,
                "model_rec_stops": model_rec_stops,
                "modal_actual_stops": modal_actual_stops,
                "winner_actual_stops": int(winner_stops) if winner_stops is not None else modal_actual_stops,
                "frac_field_2plus_stops": frac_2plus_actual,
                "actual_first_pit_median": float(np.median(actual_first_pit)) if actual_first_pit else np.nan,
                "actual_in_90_band": bool(actual_in_band),
            }
        )

        if rid in showcase_targets:
            ref_t = min(float(np.mean(best_1[2])), float(np.mean(best_2[2])))
            curve_1 = []
            for seq_name, p_list, td in one_stop_candidates:
                if seq_name == best_1[0]:
                    rel = td - ref_t
                    curve_1.append(
                        {
                            "pit_lap": p_list[0],
                            "mean_delta": float(np.mean(rel)),
                            "q05_delta": float(np.quantile(rel, 0.05)),
                            "q95_delta": float(np.quantile(rel, 0.95)),
                        }
                    )
            showcase_races[rid] = {
                "title": showcase_targets[rid],
                "Circuit": circ,
                "TotalRaceLaps": L,
                "PitLossMedSec": pit_med,
                "best_1stop": {
                    "plan": best_1[0],
                    "pit": best_1[1],
                    "delta_mean": float(np.mean(best_1[2] - ref_t)),
                    "delta_q05": float(np.quantile(best_1[2] - ref_t, 0.05)),
                    "delta_q95": float(np.quantile(best_1[2] - ref_t, 0.95)),
                },
                "best_2stop": {
                    "plan": best_2[0],
                    "pits": best_2[1],
                    "delta_mean": float(np.mean(best_2[2] - ref_t)),
                    "delta_q05": float(np.quantile(best_2[2] - ref_t, 0.05)),
                    "delta_q95": float(np.quantile(best_2[2] - ref_t, 0.95)),
                },
                "prob_2stop_faster": prob_2stop_faster,
                "actual_modal_stops": modal_actual_stops,
                "actual_winner_stops": int(winner_stops) if winner_stops is not None else modal_actual_stops,
                "actual_first_pit_laps": actual_first_pit,
                "one_stop_curve": curve_1,
            }

    ev_df = pd.DataFrame(race_evals)
    rho_strat, p_strat = stats.spearmanr(ev_df["prob_2stop_faster"], ev_df["frac_field_2plus_stops"])
    return {
        "n_races_simulated": len(ev_df),
        "point_match_modal_rate": float((ev_df["model_rec_stops"] == ev_df["modal_actual_stops"]).mean()),
        "within_90_band_rate": float(ev_df["actual_in_90_band"].mean()),
        "spearman_prob2_vs_actual_2plus": {"rho": float(rho_strat), "p": float(p_strat)},
        "showcase_races": showcase_races,
        "all_races": race_evals,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_train = pd.read_parquet(DATA_DIR / "clean_laps_train_2023_2025.parquet")
    df_train_15 = df_train[df_train["NoTraffic_15"]].copy().reset_index(drop=True)

    df_ood = pd.read_parquet(DATA_DIR / "clean_laps_ood_2026.parquet")
    df_ood_15 = df_ood[df_ood["NoTraffic_15"]].copy().reset_index(drop=True)

    print("=== Test 1: 5-fold Grouped-by-Race Final-Stint Forecasting (2023-2025) ===", flush=True)
    eval_forecast = evaluate_cv(df_train_15, group_col="RaceId", label="cv_race_final_stint", unseen_circuit=False)

    print("\n=== Test 2: 5-fold Grouped-by-Circuit Unseen-Circuit Generalization (2023-2025) ===", flush=True)
    eval_circuit = evaluate_cv(df_train_15, group_col="Circuit", label="cv_unseen_circuit", unseen_circuit=True)

    print("\n=== Test 3: 2026 Out-of-Distribution (New Regulations) Generalization ===", flush=True)
    eval_ood = evaluate_2026_ood(df_train_15, df_ood_15)

    print("\n=== Extension: Posterior Pit-Strategy Simulator (2024-2025 Dry Races) ===", flush=True)
    sim_res = run_strategy_simulator(df_train_15)

    out = {
        "forecast_cv_by_race": eval_forecast,
        "generalization_cv_by_circuit": eval_circuit,
        "ood_2026": eval_ood,
        "strategy_simulator": sim_res,
    }
    (RESULTS_DIR / "evaluation_and_simulator.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    for name, block in [
        ("Forecast CV (by Race)", eval_forecast),
        ("Unseen-Circuit CV", eval_circuit),
        ("2026 OOD", eval_ood),
    ]:
        print(f"\n--- {name} (n={block['n_target_laps']:,} laps, {block['n_races']} races) ---")
        for m, vals in block["overall"].items():
            cov = f" | 90% cov={100 * vals['ppi90_coverage']:.1f}%" if "ppi90_coverage" in vals else ""
            print(
                f"  {m:<15}: RMSE={vals['rmse']:.4f}s (med={vals['median_race_rmse']:.4f}s) | "
                f"MAE={vals['mae']:.4f}s{cov}"
            )
    print(
        f"\n--- Strategy Simulator ({sim_res['n_races_simulated']} races) ---\n"
        f"  Modal stop match: {100 * sim_res['point_match_modal_rate']:.1f}% | "
        f"In 90% band: {100 * sim_res['within_90_band_rate']:.1f}% | "
        f"Spearman(P[2-stop], actual 2+ frac) = {sim_res['spearman_prob2_vs_actual_2plus']['rho']:.3f} "
        f"(p={sim_res['spearman_prob2_vs_actual_2plus']['p']:.3g})"
    )


if __name__ == "__main__":
    main()
