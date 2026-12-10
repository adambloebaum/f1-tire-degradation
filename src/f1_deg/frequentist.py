"""Stage 1 frequentist linear mixed models, curve shape comparison, LRTs, and sensitivity analyses."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import BSpline
from statsmodels.regression.mixed_linear_model import MixedLM

from f1_deg.paths import DATA_DIR
from f1_deg.paths import RESULTS_DIR as RES_DIR

COMPOUND_ORDER = ["SOFT", "MEDIUM", "HARD"]
FUEL_MASS_KG = 110.0
FUEL_SENS_GRID = [0.020, 0.025, 0.030, 0.031, 0.035, 0.040, 0.045]


def build_base_design(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build race intercepts, per-race linear lap slopes, and within-race temperature columns."""
    races = sorted(df["RaceId"].unique())
    cols = {}
    for r in races:
        m = (df["RaceId"] == r).to_numpy(dtype=float)
        cols[f"mu_{r}"] = m
        cols[f"lap_{r}"] = m * df["LapCentered"].to_numpy(dtype=float)
    cols["temp_within"] = df["TrackTempWithinRace"].to_numpy(dtype=float)
    X_base = pd.DataFrame(cols, index=df.index)
    return X_base, races


def center_lap_times(df: pd.DataFrame) -> np.ndarray:
    """Subtract each race's observed median lap time (exact shift of mu_r, improves MixedLM conditioning)."""
    med = df.groupby("RaceId")["LapTimeSec"].transform("median").to_numpy(dtype=float)
    return df["LapTimeSec"].to_numpy(dtype=float) - med


def fit_lmm_ml(y: np.ndarray, X: pd.DataFrame, groups: np.ndarray, reml: bool = False):
    """Fit a random-intercept LMM via statsmodels, avoiding L-BFGS zero-variance boundary failures."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = MixedLM(y, X, groups=groups)
        best_res = None
        for method in ("powell", "lbfgs", "nm"):
            try:
                res = mod.fit(reml=reml, method=method, maxiter=400)
                cov_val = float(res.cov_re.iloc[0, 0])
                if np.isfinite(res.llf) and cov_val > 1e-6:
                    if best_res is None or res.llf > best_res.llf:
                        best_res = res
                    if res.converged and method == "powell":
                        break
            except (np.linalg.LinAlgError, ValueError, RuntimeError):
                continue
        if best_res is None:
            best_res = mod.fit(reml=reml, method="powell", maxiter=500)
    return best_res


def bspline_basis(age: np.ndarray, max_age: float = 45.0, n_internal: int = 5, degree: int = 3) -> np.ndarray:
    """Cubic B-spline basis over tire age constrained to zero at age=0."""
    internal = np.linspace(4.0, min(max_age - 4.0, 32.0), n_internal)
    knots = np.concatenate(
        [np.repeat(0.0, degree + 1), internal, np.repeat(max_age, degree + 1)]
    )
    a_clip = np.clip(age, 0.0, max_age)
    n_basis = len(knots) - degree - 1
    B = np.column_stack(
        [BSpline.basis_element(knots[i : i + degree + 2], extrapolate=True)(a_clip) for i in range(n_basis)]
    )
    # Subtract basis evaluated at age=0 so g(0)=0 identically (offset captured by alpha_c)
    B0 = np.array(
        [BSpline.basis_element(knots[i : i + degree + 2], extrapolate=True)(0.0) for i in range(n_basis)]
    )
    # Drop first basis column (collinear after subtracting B0)
    return (B - B0)[:, 1:]


def add_compound_offsets(df: pd.DataFrame, col: str, ref: str) -> pd.DataFrame:
    levels = [c for c in sorted(df[col].unique()) if c != ref]
    out = pd.DataFrame(index=df.index)
    for c in levels:
        out[f"alpha_{c}"] = (df[col] == c).to_numpy(dtype=float)
    return out


def fit_curve_models(df: pd.DataFrame) -> dict:
    """Compare linear, quadratic, piecewise-linear (cliff), and B-spline forms on relative compounds."""
    y = center_lap_times(df)
    groups = df["DriverRaceId"].to_numpy()
    age = df["TyreAge"].to_numpy(dtype=float)
    X_base, races = build_base_design(df)
    X_alpha = add_compound_offsets(df, "Compound", ref="HARD")

    # 0. Null (no tire degradation term at all — lap-only + compound offset)
    X_null = pd.concat([X_base, X_alpha], axis=1)
    res_null = fit_lmm_ml(y, X_null, groups, reml=False)

    # 1. Shared linear slope across all compounds (for H1 LRT)
    X_shared = pd.concat([X_base, X_alpha, pd.DataFrame({"age_all": age}, index=df.index)], axis=1)
    res_shared = fit_lmm_ml(y, X_shared, groups, reml=False)

    # 2. Compound-specific linear slopes (Model M_lin)
    lin_cols = {f"age_{c}": ((df["Compound"] == c).to_numpy(dtype=float) * age) for c in COMPOUND_ORDER}
    X_lin = pd.concat([X_base, X_alpha, pd.DataFrame(lin_cols, index=df.index)], axis=1)
    res_lin = fit_lmm_ml(y, X_lin, groups, reml=False)

    # 2b. Linear + temperature interaction (for H2 LRT)
    # Use race-level centered track temperature T_r
    temp_r = df["RaceTempCentered"].to_numpy(dtype=float)
    temp_cols = {
        f"ageT_{c}": ((df["Compound"] == c).to_numpy(dtype=float) * age * temp_r)
        for c in COMPOUND_ORDER
    }
    X_lin_temp = pd.concat([X_lin, pd.DataFrame(temp_cols, index=df.index)], axis=1)
    res_lin_temp = fit_lmm_ml(y, X_lin_temp, groups, reml=False)

    # 2c. Linear + circuit-specific slopes (for H4 LRT)
    circuits = sorted(df["Circuit"].unique())
    cc_cols = {}
    for c in COMPOUND_ORDER:
        cm = (df["Compound"] == c).to_numpy(dtype=float)
        for k in circuits:
            km = (df["Circuit"] == k).to_numpy(dtype=float)
            mask = cm * km
            if mask.sum() >= 10:
                cc_cols[f"age_{c}_{k}"] = mask * age
    X_lin_cc = pd.concat([X_base, X_alpha, pd.DataFrame(cc_cols, index=df.index)], axis=1)
    res_lin_cc = fit_lmm_ml(y, X_lin_cc, groups, reml=False)

    # 2d. Curvature check on f_r(l): add global quadratic lap progress (LapFrac - 0.5)^2
    lap_q = (df["LapFrac"].to_numpy(dtype=float) - 0.5) ** 2
    X_lin_lapq = pd.concat([X_lin, pd.DataFrame({"lap_frac_sq": lap_q}, index=df.index)], axis=1)
    res_lin_lapq = fit_lmm_ml(y, X_lin_lapq, groups, reml=False)

    # 3. Quadratic degradation by compound (Model M_quad)
    quad_cols = {}
    for c in COMPOUND_ORDER:
        cm = (df["Compound"] == c).to_numpy(dtype=float)
        quad_cols[f"age_{c}"] = cm * age
        quad_cols[f"age2_{c}"] = cm * (age**2)
    X_quad = pd.concat([X_base, X_alpha, pd.DataFrame(quad_cols, index=df.index)], axis=1)
    res_quad = fit_lmm_ml(y, X_quad, groups, reml=False)

    # 4. Piecewise linear with profiled breakpoint kappa_c per compound (Model M_pw)
    # Profile each compound's breakpoint holding other compounds linear, then fit joint piecewise model
    best_kappas = {}
    per_comp_cliff = {}
    kappa_grids = {
        "SOFT": list(range(6, 21, 2)),
        "MEDIUM": list(range(8, 29, 2)),
        "HARD": list(range(10, 35, 2)),
    }
    for c in COMPOUND_ORDER:
        cm = (df["Compound"] == c).to_numpy(dtype=float)
        best_ll = -np.inf
        best_k = None
        best_res_c = None
        profile = []
        for k in kappa_grids[c]:
            hinge = cm * np.maximum(0.0, age - float(k))
            if (hinge > 0).sum() < 50:
                continue
            X_try = pd.concat([X_lin, pd.DataFrame({f"hinge_{c}": hinge}, index=df.index)], axis=1)
            r_try = fit_lmm_ml(y, X_try, groups, reml=False)
            profile.append(
                {
                    "kappa": k,
                    "llf": float(r_try.llf),
                    "delta": float(r_try.fe_params[f"hinge_{c}"]),
                    "se": float(r_try.bse_fe[f"hinge_{c}"]),
                }
            )
            if r_try.llf > best_ll:
                best_ll = float(r_try.llf)
                best_k = k
                best_res_c = r_try
        lrt_stat = max(0.0, 2.0 * (best_ll - float(res_lin.llf)))
        # Conservative df=2 (breakpoint + slope change)
        lrt_p = float(stats.chi2.sf(lrt_stat, df=2))
        best_kappas[c] = best_k
        per_comp_cliff[c] = {
            "best_kappa": best_k,
            "pre_slope": float(best_res_c.fe_params[f"age_{c}"]),
            "delta_slope": float(best_res_c.fe_params[f"hinge_{c}"]),
            "delta_se": float(best_res_c.bse_fe[f"hinge_{c}"]),
            "lrt_stat": lrt_stat,
            "lrt_p_df2": lrt_p,
            "profile": profile,
        }

    pw_cols = {
        f"hinge_{c}": ((df["Compound"] == c).to_numpy(dtype=float) * np.maximum(0.0, age - float(best_kappas[c])))
        for c in COMPOUND_ORDER
    }
    X_pw = pd.concat([X_lin, pd.DataFrame(pw_cols, index=df.index)], axis=1)
    res_pw = fit_lmm_ml(y, X_pw, groups, reml=False)

    # 5. Cubic B-spline per compound (Model M_spline)
    B_all = bspline_basis(age, max_age=45.0, n_internal=4, degree=3)
    sp_cols = {}
    for c in COMPOUND_ORDER:
        cm = (df["Compound"] == c).to_numpy(dtype=float)
        for j in range(B_all.shape[1]):
            sp_cols[f"sp_{c}_{j}"] = cm * B_all[:, j]
    X_sp = pd.concat([X_base, X_alpha, pd.DataFrame(sp_cols, index=df.index)], axis=1)
    res_sp = fit_lmm_ml(y, X_sp, groups, reml=False)

    def summarize_fit(name, res, extra_df=0):
        n = len(y)
        k = len(res.params) + extra_df
        aic = float(-2.0 * res.llf + 2.0 * k)
        bic = float(-2.0 * res.llf + np.log(n) * k)
        resid = res.resid
        return {
            "name": name,
            "llf": float(res.llf),
            "n_params": int(k),
            "aic": aic,
            "bic": bic,
            "in_sample_rmse": float(np.sqrt(np.mean(resid**2))),
            "in_sample_mae": float(np.mean(np.abs(resid))),
            "sigma_resid": float(np.sqrt(res.scale)),
            "sigma_driver_race": float(np.sqrt(res.cov_re.iloc[0, 0])),
            "converged": bool(res.converged),
        }

    # Hypothesis LRTs
    lrt_h1_stat = max(0.0, 2.0 * (float(res_lin.llf) - float(res_shared.llf)))
    lrt_h1_p = float(stats.chi2.sf(lrt_h1_stat, df=2))

    lrt_h2_stat = max(0.0, 2.0 * (float(res_lin_temp.llf) - float(res_lin.llf)))
    lrt_h2_p = float(stats.chi2.sf(lrt_h2_stat, df=3))

    lrt_h3_joint_stat = max(0.0, 2.0 * (float(res_pw.llf) - float(res_lin.llf)))
    lrt_h3_joint_p = float(stats.chi2.sf(lrt_h3_joint_stat, df=6))

    df_h4 = len(cc_cols) - 3
    lrt_h4_stat = max(0.0, 2.0 * (float(res_lin_cc.llf) - float(res_lin.llf)))
    lrt_h4_p = float(stats.chi2.sf(lrt_h4_stat, df=df_h4))

    lrt_lapq_stat = max(0.0, 2.0 * (float(res_lin_lapq.llf) - float(res_lin.llf)))
    lrt_lapq_p = float(stats.chi2.sf(lrt_lapq_stat, df=1))

    # Extract per-race lap slopes from res_lin_temp for fuel sensitivity analysis
    race_lap_slopes = {}
    for r in races:
        race_lap_slopes[r] = {
            "phi_hat": float(res_lin_temp.fe_params[f"lap_{r}"]),
            "phi_se": float(res_lin_temp.bse_fe[f"lap_{r}"]),
        }

    # Extract circuit x compound slopes from res_lin_cc
    cc_slopes = []
    for c in COMPOUND_ORDER:
        for k in circuits:
            col = f"age_{c}_{k}"
            if col in res_lin_cc.fe_params:
                n_laps = int(((df["Compound"] == c) & (df["Circuit"] == k)).sum())
                n_stints = int(df.loc[(df["Compound"] == c) & (df["Circuit"] == k), "StintId"].nunique())
                cc_slopes.append(
                    {
                        "Compound": c,
                        "Circuit": k,
                        "slope": float(res_lin_cc.fe_params[col]),
                        "se": float(res_lin_cc.bse_fe[col]),
                        "n_laps": n_laps,
                        "n_stints": n_stints,
                    }
                )

    # Evaluate predicted curves over age 0..35 for plotting
    age_grid = np.arange(0, 36, dtype=float)
    B_grid = bspline_basis(age_grid, max_age=45.0, n_internal=4, degree=3)
    curves = {}
    for c in COMPOUND_ORDER:
        lin_y = float(res_lin.fe_params[f"age_{c}"]) * age_grid
        quad_y = (
            float(res_quad.fe_params[f"age_{c}"]) * age_grid
            + float(res_quad.fe_params[f"age2_{c}"]) * (age_grid**2)
        )
        pw_y = (
            float(res_pw.fe_params[f"age_{c}"]) * age_grid
            + float(res_pw.fe_params[f"hinge_{c}"]) * np.maximum(0.0, age_grid - float(best_kappas[c]))
        )
        sp_w = np.array([float(res_sp.fe_params[f"sp_{c}_{j}"]) for j in range(B_grid.shape[1])])
        sp_y = B_grid @ sp_w
        curves[c] = {
            "age": age_grid.tolist(),
            "linear": lin_y.tolist(),
            "quadratic": quad_y.tolist(),
            "piecewise": pw_y.tolist(),
            "spline": sp_y.tolist(),
        }

    return {
        "models": {
            "null_no_deg": summarize_fit("Null (race lap only)", res_null),
            "shared_linear": summarize_fit("Shared linear slope", res_shared),
            "linear_compound": summarize_fit("Linear by compound", res_lin),
            "linear_compound_temp": summarize_fit("Linear + temp interaction", res_lin_temp),
            "linear_circuit_compound": summarize_fit("Linear by circuit x compound", res_lin_cc),
            "linear_plus_lap_quad": summarize_fit("Linear + quadratic race lap", res_lin_lapq),
            "quadratic_compound": summarize_fit("Quadratic by compound", res_quad),
            "piecewise_cliff": summarize_fit("Piecewise cliff by compound", res_pw, extra_df=3),
            "bspline_compound": summarize_fit("Cubic B-spline by compound", res_sp),
        },
        "linear_params": {
            c: {
                "slope": float(res_lin.fe_params[f"age_{c}"]),
                "se": float(res_lin.bse_fe[f"age_{c}"]),
                "alpha": float(res_lin.fe_params.get(f"alpha_{c}", 0.0)),
                "alpha_se": float(res_lin.bse_fe.get(f"alpha_{c}", 0.0)),
            }
            for c in COMPOUND_ORDER
        },
        "temp_interaction_params": {
            c: {
                "slope_at_mean_T": float(res_lin_temp.fe_params[f"age_{c}"]),
                "slope_se": float(res_lin_temp.bse_fe[f"age_{c}"]),
                "gamma_per_10C": float(res_lin_temp.fe_params[f"ageT_{c}"] * 10.0),
                "gamma_se_per_10C": float(res_lin_temp.bse_fe[f"ageT_{c}"] * 10.0),
                "p_value": float(res_lin_temp.pvalues[f"ageT_{c}"]),
            }
            for c in COMPOUND_ORDER
        },
        "within_race_temp_beta": {
            "beta_per_10C": float(res_lin_temp.fe_params["temp_within"] * 10.0),
            "se_per_10C": float(res_lin_temp.bse_fe["temp_within"] * 10.0),
            "p_value": float(res_lin_temp.pvalues["temp_within"]),
        },
        "lap_curvature_check": {
            "coef_lap_frac_sq": float(res_lin_lapq.fe_params["lap_frac_sq"]),
            "se": float(res_lin_lapq.bse_fe["lap_frac_sq"]),
            "lrt_stat": lrt_lapq_stat,
            "lrt_p": lrt_lapq_p,
        },
        "lrts": {
            "H1_compound_slopes": {"stat": lrt_h1_stat, "df": 2, "p": lrt_h1_p},
            "H2_temp_interaction": {"stat": lrt_h2_stat, "df": 3, "p": lrt_h2_p},
            "H3_joint_piecewise": {"stat": lrt_h3_joint_stat, "df": 6, "p": lrt_h3_joint_p},
            "H4_circuit_heterogeneity": {"stat": lrt_h4_stat, "df": df_h4, "p": lrt_h4_p},
        },
        "per_compound_cliff": per_comp_cliff,
        "quadratic_params": {
            c: {
                "age": float(res_quad.fe_params[f"age_{c}"]),
                "age2": float(res_quad.fe_params[f"age2_{c}"]),
                "age2_se": float(res_quad.bse_fe[f"age2_{c}"]),
                "age2_p": float(res_quad.pvalues[f"age2_{c}"]),
            }
            for c in COMPOUND_ORDER
        },
        "race_lap_slopes": race_lap_slopes,
        "circuit_compound_slopes": cc_slopes,
        "curves": curves,
    }


def fit_compound_labeling_comparison(df: pd.DataFrame) -> dict:
    """Compare relative (SOFT/MEDIUM/HARD), pooled C-number (C1-C6), and season-specific C-number (Year_C)."""
    y = center_lap_times(df)
    groups = df["DriverRaceId"].to_numpy()
    age = df["TyreAge"].to_numpy(dtype=float)
    X_base, _ = build_base_design(df)

    out = {}
    for label_name, col, ref in [
        ("relative", "Compound", "HARD"),
        ("absolute_C", "AbsCompound", "C1"),
        ("season_C", "SeasonCompound", "2023_C1"),
    ]:
        X_alpha = add_compound_offsets(df, col, ref=ref)
        levels = sorted(df[col].unique())
        slope_cols = {f"age_{lv}": ((df[col] == lv).to_numpy(dtype=float) * age) for lv in levels}
        X = pd.concat([X_base, X_alpha, pd.DataFrame(slope_cols, index=df.index)], axis=1)
        res = fit_lmm_ml(y, X, groups, reml=False)
        n = len(y)
        k = len(res.params)
        slopes = {}
        for lv in levels:
            cnt = int((df[col] == lv).sum())
            slopes[lv] = {
                "slope": float(res.fe_params[f"age_{lv}"]),
                "se": float(res.bse_fe[f"age_{lv}"]),
                "alpha": float(res.fe_params.get(f"alpha_{lv}", 0.0)),
                "n_laps": cnt,
            }
        out[label_name] = {
            "llf": float(res.llf),
            "n_params": int(k),
            "aic": float(-2.0 * res.llf + 2.0 * k),
            "bic": float(-2.0 * res.llf + np.log(n) * k),
            "rmse": float(np.sqrt(np.mean(res.resid**2))),
            "slopes": slopes,
        }
    return out


def run_traffic_sensitivity(df_all: pd.DataFrame) -> dict:
    """Refit the linear + temperature LMM at traffic gap thresholds 1.0 s, 1.5 s, and 2.0 s."""
    out = {}
    for thresh, col in [("1.0s", "NoTraffic_10"), ("1.5s", "NoTraffic_15"), ("2.0s", "NoTraffic_20")]:
        sub = df_all[df_all[col]].copy()
        y = center_lap_times(sub)
        groups = sub["DriverRaceId"].to_numpy()
        age = sub["TyreAge"].to_numpy(dtype=float)
        temp_r = sub["RaceTempCentered"].to_numpy(dtype=float)
        X_base, _ = build_base_design(sub)
        X_alpha = add_compound_offsets(sub, "Compound", ref="HARD")
        s_cols = {f"age_{c}": ((sub["Compound"] == c).to_numpy(dtype=float) * age) for c in COMPOUND_ORDER}
        t_cols = {f"ageT_{c}": ((sub["Compound"] == c).to_numpy(dtype=float) * age * temp_r) for c in COMPOUND_ORDER}
        X = pd.concat([X_base, X_alpha, pd.DataFrame(s_cols, index=sub.index), pd.DataFrame(t_cols, index=sub.index)], axis=1)
        res = fit_lmm_ml(y, X, groups, reml=False)
        out[thresh] = {
            "n_laps": len(sub),
            "sigma_resid": float(np.sqrt(res.scale)),
            "slopes": {c: float(res.fe_params[f"age_{c}"]) for c in COMPOUND_ORDER},
            "slopes_se": {c: float(res.bse_fe[f"age_{c}"]) for c in COMPOUND_ORDER},
            "gamma_per_10C": {c: float(res.fe_params[f"ageT_{c}"] * 10.0) for c in COMPOUND_ORDER},
        }
    return out


def run_fuel_sensitivity(df: pd.DataFrame, race_lap_slopes: dict) -> dict:
    """Split the estimated race-lap slope phi_r into fuel burn and implied track evolution over s_f grid."""
    race_meta = (
        df.groupby("RaceId")
        .agg(
            Circuit=("Circuit", "first"),
            TotalRaceLaps=("TotalRaceLaps", "first"),
            TrackEvolution=("TrackEvolution", "first"),
            CircuitType=("CircuitType", "first"),
        )
        .reset_index()
    )
    race_meta["phi_hat"] = race_meta["RaceId"].map(lambda r: race_lap_slopes[r]["phi_hat"])
    race_meta["fuel_kg_per_lap"] = FUEL_MASS_KG / race_meta["TotalRaceLaps"]

    grid_rows = []
    for sf in FUEL_SENS_GRID:
        fuel_term = -sf * race_meta["fuel_kg_per_lap"]
        evo = race_meta["phi_hat"] - fuel_term  # negative means track gets faster
        evo_total = evo * race_meta["TotalRaceLaps"]
        # Correlation of circuit-mean implied track evolution with Pirelli TrackEvolution rating
        circ = race_meta.assign(evo=evo, evo_total=evo_total).groupby("Circuit").agg(
            evo=("evo", "mean"),
            evo_total=("evo_total", "mean"),
            rating=("TrackEvolution", "first"),
            ctype=("CircuitType", "first"),
        )
        rho, pval = stats.spearmanr(circ["evo_total"], circ["rating"])
        grid_rows.append(
            {
                "fuel_sens_s_per_kg": sf,
                "median_phi_hat_s_per_lap": float(race_meta["phi_hat"].median()),
                "median_fuel_effect_s_per_lap": float(fuel_term.median()),
                "median_implied_evo_s_per_lap": float(evo.median()),
                "iqr_implied_evo_s_per_lap": float(evo.quantile(0.75) - evo.quantile(0.25)),
                "median_implied_evo_total_s": float(evo_total.median()),
                "frac_races_improving_track": float((evo < 0).mean()),
                "street_median_evo_total_s": float(circ.loc[circ["ctype"] == "Street", "evo_total"].median()),
                "permanent_median_evo_total_s": float(circ.loc[circ["ctype"] == "Permanent", "evo_total"].median()),
                "spearman_evo_vs_pirelli": float(rho),
                "spearman_p": float(pval),
            }
        )
    return {
        "fuel_mass_kg": FUEL_MASS_KG,
        "overall_phi_hat_median": float(race_meta["phi_hat"].median()),
        "overall_phi_hat_iqr": float(race_meta["phi_hat"].quantile(0.75) - race_meta["phi_hat"].quantile(0.25)),
        "grid": grid_rows,
        "per_race_phi": race_meta[["RaceId", "Circuit", "TotalRaceLaps", "phi_hat", "TrackEvolution", "CircuitType"]].to_dict("records"),
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    df_all = pd.read_parquet(DATA_DIR / "clean_laps_train_2023_2025.parquet")
    df_15 = df_all[df_all["NoTraffic_15"]].copy()

    print(f"Fitting Stage 1 LMMs on {len(df_15):,} clean laps across {df_15['RaceId'].nunique()} races...", flush=True)
    curve_res = fit_curve_models(df_15)
    print("  Curve models & LRTs complete.", flush=True)

    labeling_res = fit_compound_labeling_comparison(df_15)
    print("  Compound labeling comparison complete.", flush=True)

    traffic_res = run_traffic_sensitivity(df_all)
    print("  Traffic threshold sensitivity complete.", flush=True)

    fuel_res = run_fuel_sensitivity(df_15, curve_res["race_lap_slopes"])
    print("  Fuel sensitivity grid complete.", flush=True)

    out = {
        "n_laps_15": len(df_15),
        "n_races": int(df_15["RaceId"].nunique()),
        "n_driver_races": int(df_15["DriverRaceId"].nunique()),
        "curve_and_lmm": curve_res,
        "compound_labeling": labeling_res,
        "traffic_sensitivity": traffic_res,
        "fuel_sensitivity": fuel_res,
    }
    (RES_DIR / "frequentist_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print key headline numbers
    print("\n=== Stage 1 Headline Summary ===")
    for k, v in curve_res["linear_params"].items():
        print(f"  {k:<6}: slope = {v['slope']:+.4f} +/- {v['se']:.4f} s/lap | alpha = {v['alpha']:+.3f} s")
    for k, v in curve_res["temp_interaction_params"].items():
        print(f"  {k:<6}: gamma/10C = {v['gamma_per_10C']:+.4f} +/- {v['gamma_se_per_10C']:.4f} (p={v['p_value']:.3g})")
    for k, v in curve_res["lrts"].items():
        print(f"  LRT {k}: chi2={v['stat']:.2f}, df={v['df']}, p={v['p']:.3g}")
    for k, v in curve_res["per_compound_cliff"].items():
        print(f"  Cliff {k}: kappa={v['best_kappa']}, pre={v['pre_slope']:+.4f}, delta={v['delta_slope']:+.4f} +/- {v['delta_se']:.4f}, LRT={v['lrt_stat']:.2f} (p={v['lrt_p_df2']:.3g})")


if __name__ == "__main__":
    main()
