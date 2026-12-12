"""Build clean 2023-2025 training/CV and 2026 OOD datasets with Pirelli metadata and diagnostics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from f1_deg.paths import DATA_DIR, RAW_DIR, ROOT
from f1_deg.paths import RESULTS_DIR as RES_DIR

COMPOUND_ORDER = ["SOFT", "MEDIUM", "HARD"]


def apply_funnel(df: pd.DataFrame, label: str, *, forecast: bool = False) -> tuple[pd.DataFrame, dict]:
    """Run the sequential clean-lap filtering funnel and return retained pre-traffic laps plus funnel counts."""
    funnel = {
        "split": label,
        "total_races": int(df["RaceId"].nunique()),
        "wet_races_dropped": int(df.loc[df["WetRace"], "RaceId"].nunique()),
        "dry_races": int(df.loc[~df["WetRace"], "RaceId"].nunique()),
        "raw_laps": len(df),
    }

    d = df[~df["WetRace"]].copy()
    funnel["after_dry_races"] = len(d)

    # Valid slick compound and finite lap time / tyre life
    d = d[
        d["Compound"].isin(COMPOUND_ORDER)
        & d["LapTimeSec"].notna()
        & d["TyreLife"].notna()
        & (d["TyreLife"] >= 1)
    ].copy()
    funnel["after_valid_slick"] = len(d)

    # Exclude Lap 1, Pit-in, and Pit-out laps
    d = d[(d["LapNumber"] > 1) & (~d["IsPitInLap"]) & (~d["IsPitOutLap"])].copy()
    funnel["after_lap1_and_pits"] = len(d)

    # Forecasts apply race-control decisions at their announcement times in evaluate.py.
    if not forecast:
        d = d[~d["IsNeutralized"]].copy()
    funnel["after_neutralized"] = len(d)

    # Exclude deleted laps and laps missing sector splits
    d = d[d["HasAllSectors"]].copy()
    if not forecast:
        d = d[~d["Deleted"]].copy()
    funnel["after_deleted_and_sectors"] = len(d)

    # Exclude gross slow outlier laps (> 107% of race median green-flag lap time; catches spins, lockups, mechanical issues)
    if not forecast:
        race_med = d.groupby("RaceId")["LapTimeSec"].transform("median")
        d = d[(d["LapTimeSec"] >= 0.90 * race_med) & (d["LapTimeSec"] <= 1.07 * race_med)].copy()
        funnel["after_107pct_outlier"] = len(d)

    # Traffic gap flags (NaN means P1 on that lap -> clear air)
    gap = d["GapToAheadSec"].fillna(99.0)
    d["NoTraffic_10"] = gap > 1.0
    d["NoTraffic_15"] = gap > 1.5
    d["NoTraffic_20"] = gap > 2.0

    funnel["clean_gap_10"] = int(d["NoTraffic_10"].sum())
    funnel["clean_gap_15"] = int(d["NoTraffic_15"].sum())
    funnel["clean_gap_20"] = int(d["NoTraffic_20"].sum())

    return d, funnel


def add_compounds(df: pd.DataFrame, noms: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(
        noms[["Year", "Circuit", "HardC", "MediumC", "SoftC", "NonConsecutive"]],
        on=["Year", "Circuit"],
        how="left",
    )
    missing_nom = out["HardC"].isna().sum()
    if missing_nom > 0:
        bad = out.loc[out["HardC"].isna(), ["Year", "Circuit"]].drop_duplicates().to_dict("records")
        raise ValueError(f"Missing Pirelli nominations for {bad}")

    def resolve_abs(row):
        c = row["Compound"]
        if c == "HARD":
            return row["HardC"]
        if c == "MEDIUM":
            return row["MediumC"]
        return row["SoftC"]

    out["AbsCompound"] = out.apply(resolve_abs, axis=1)
    out["AbsCompoundNum"] = out["AbsCompound"].str.slice(1).astype(int)
    out["SeasonCompound"] = out["Year"].astype(str) + "_" + out["AbsCompound"]

    return out


def build_forecast_history(raw: pd.DataFrame, noms: pd.DataFrame) -> pd.DataFrame:
    """Retain observed laps before the full-race outlier cut and any weather imputation."""
    if not {"LapStartTS", "LapEndTS", "TrackTempAsOf", "ExcludedAtTS"}.issubset(raw):
        raise ValueError("Refresh lap timestamps with f1-deg fetch before preparing forecasts.")
    # Include the pit-out lap when locating the start, even though it cannot inform pace.
    keys = ["RaceId", "Driver", "Stint"]
    starts = raw.sort_values("LapNumber").drop_duplicates(keys)[keys + ["LapStartTS"]]
    starts = starts.rename(columns={"LapStartTS": "StintStartTS"})
    history, _ = apply_funnel(raw, "forecast", forecast=True)
    history = add_compounds(history, noms).merge(starts, on=keys, validate="many_to_one")
    return history[
        keys
        + [
            "StintStartTS",
            "LapStartTS",
            "LapEndTS",
            "TrackTempAsOf",
            "ExcludedAtTS",
            "NoTraffic_15",
            "Circuit",
            "Compound",
            "AbsCompoundNum",
            "FreshTyre",
            "TyreLife",
            "LapNumber",
            "LapTimeSec",
        ]
    ]


def attach_pirelli_and_features(
    df: pd.DataFrame,
    noms: pd.DataFrame,
    ratings: pd.DataFrame,
    ref_temp: float,
) -> pd.DataFrame:
    """Merge Pirelli C-compound nominations, circuit ratings, and derived modeling columns."""
    out = add_compounds(df, noms)
    # Merge circuit ratings (Madrid in 2026 OOD is new, so left join is clean)
    out = out.merge(ratings, on="Circuit", how="left")

    # Impute any isolated missing TrackTemp within a race using that race's mean
    race_temp = out.groupby("RaceId")["TrackTemp"].transform("mean")
    out["TrackTemp"] = out["TrackTemp"].fillna(race_temp)
    out["RaceMeanTrackTemp"] = out.groupby("RaceId")["TrackTemp"].transform("mean")
    out["CircuitMeanTrackTemp"] = out.groupby("Circuit")["TrackTemp"].transform("mean")

    out["TrackTempCentered"] = out["TrackTemp"] - ref_temp
    out["RaceTempCentered"] = out["RaceMeanTrackTemp"] - ref_temp
    out["CircuitTempCentered"] = out["CircuitMeanTrackTemp"] - ref_temp
    # Within-race temperature deviation (for clean separation of lap-level vs circuit-level temp)
    out["TrackTempWithinRace"] = out["TrackTemp"] - out["RaceMeanTrackTemp"]

    # Zero-indexed tire age and race lap progress
    out["TyreAge"] = out["TyreLife"] - 1.0
    out["LapFrac"] = out["LapNumber"] / out["TotalRaceLaps"]
    out["LapCentered"] = out["LapNumber"] - out["TotalRaceLaps"] / 2.0

    # Unique driver-race and stint identifiers
    out["DriverRaceId"] = out["RaceId"] + "_" + out["Driver"]
    out["StintId"] = out["DriverRaceId"] + "_S" + out["Stint"].astype("Int64").astype(str)

    # Number of stints per driver in that race (for final-stint forecasting test)
    max_stint = out.groupby("DriverRaceId")["Stint"].transform("max")
    out["DriverMaxStint"] = max_stint
    out["IsFinalStint"] = (out["Stint"] == max_stint) & (max_stint >= 2)

    return out


def compute_identifiability_stats(raw_train: pd.DataFrame, clean_15: pd.DataFrame) -> dict:
    """Compute strategy diversity, multi-stint fractions, and tire-age vs race-lap correlation."""
    dry_raw = raw_train[~raw_train["WetRace"]].copy()
    race_stats = []
    for rid, g in dry_raw.groupby("RaceId"):
        st = g[g["Compound"].isin(COMPOUND_ORDER)].groupby("DriverNumber")["Stint"].nunique()
        frac_multi = float((st >= 2).mean()) if len(st) > 0 else 0.0
        n_comp = int(g.loc[g["Compound"].isin(COMPOUND_ORDER), "Compound"].nunique())
        race_stats.append({"RaceId": rid, "frac_multi": frac_multi, "n_compounds_used": n_comp})
    rs = pd.DataFrame(race_stats)

    # Correlation between TyreAge and LapNumber within vs across stints
    within_corrs = []
    for _, g in clean_15.groupby("StintId"):
        if len(g) >= 5 and g["TyreAge"].std() > 0 and g["LapNumber"].std() > 0:
            within_corrs.append(float(g["TyreAge"].corr(g["LapNumber"])))
    overall_corr = float(clean_15["TyreAge"].corr(clean_15["LapNumber"]))
    # Within-race correlation (pooled across drivers & stints within a race)
    race_corrs = [
        float(g["TyreAge"].corr(g["LapNumber"]))
        for _, g in clean_15.groupby("RaceId")
        if len(g) >= 30 and g["TyreAge"].std() > 0 and g["LapNumber"].std() > 0
    ]

    # Condition number / VIF-like check: R^2 of regressing TyreAge on LapNumber within race
    r2_within_race = [c**2 for c in race_corrs]

    # Fresh vs used tyre stints
    stint_meta = clean_15.groupby("StintId").agg(
        FreshTyre=("FreshTyre", "first"),
        Compound=("Compound", "first"),
        MaxAge=("TyreLife", "max"),
        N=("LapTimeSec", "count"),
    )
    used_stint_frac = float((~stint_meta["FreshTyre"]).mean())

    # Stint-age survival / support table (how many stints reach age >= a by compound)
    age_thresholds = [5, 10, 15, 20, 25, 30, 35, 40]
    age_support = {}
    for comp in COMPOUND_ORDER:
        sub = stint_meta[stint_meta["Compound"] == comp]
        age_support[comp] = {
            "total_stints": len(sub),
            "median_max_age": float(sub["MaxAge"].median()),
            "p90_max_age": float(sub["MaxAge"].quantile(0.90)),
            "max_age": int(sub["MaxAge"].max()),
            "stints_reaching": {str(a): int((sub["MaxAge"] >= a).sum()) for a in age_thresholds},
        }

    return {
        "dry_races_count": len(rs),
        "min_multi_stint_frac": float(rs["frac_multi"].min()),
        "median_multi_stint_frac": float(rs["frac_multi"].median()),
        "races_only_two_compounds": int((rs["n_compounds_used"] == 2).sum()),
        "mean_within_stint_corr": float(np.mean(within_corrs)),
        "overall_age_lap_corr": overall_corr,
        "median_within_race_age_lap_corr": float(np.median(race_corrs)),
        "median_within_race_r2": float(np.median(r2_within_race)),
        "used_stint_frac": used_stint_frac,
        "stint_age_support": age_support,
    }


def check_fastf1_parity(races_df: pd.DataFrame, train_df: pd.DataFrame) -> dict:
    """Optional parity check if an external FastF1 lap_counts.csv is present."""
    ff1_path = ROOT / "lap_counts.csv"
    if not ff1_path.exists():
        return {}
    ff1 = pd.read_csv(ff1_path)
    ff1_23_25 = ff1[ff1["year"].isin([2023, 2024, 2025])]
    ff1_dry = ff1_23_25[~ff1_23_25["wet"]]

    o_23_25 = races_df[races_df["Year"].isin([2023, 2024, 2025])]
    o_dry = o_23_25[~o_23_25["WetRace"]]

    return {
        "fastf1_2023_2025_total_races": len(ff1_23_25),
        "openf1_2023_2025_total_races": len(o_23_25),
        "fastf1_2023_2025_dry_races": len(ff1_dry),
        "openf1_2023_2025_dry_races": len(o_dry),
        "fastf1_2023_2025_raw_dry_laps": int(ff1_dry["raw"].sum()),
        "openf1_2023_2025_raw_dry_laps": int(o_dry["RawLaps"].sum()),
        "fastf1_2023_2025_clean_gap15": int(ff1_dry["clean_no_traffic"].sum()),
        "openf1_2023_2025_clean_gap15": int(train_df["NoTraffic_15"].sum()),
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(RAW_DIR / "laps_2023_2026.parquet")
    races = pd.read_csv(RAW_DIR / "races_2023_2026.csv")
    pits = pd.read_csv(RAW_DIR / "pit_losses_2023_2026.csv")
    noms = pd.read_csv(DATA_DIR / "pirelli_nominations_2023_2026.csv")
    ratings = pd.read_csv(DATA_DIR / "pirelli_circuit_ratings.csv")

    history = build_forecast_history(raw, noms)
    history.to_parquet(DATA_DIR / "forecast_laps.parquet", compression="zstd", index=False)
    raw = raw.drop(columns=["LapStartTS", "LapEndTS", "TrackTempAsOf", "ExcludedAtTS"])

    raw_train = raw[raw["Year"].isin([2023, 2024, 2025])].copy()
    raw_ood = raw[raw["Year"] == 2026].copy()

    train_clean, funnel_train = apply_funnel(raw_train, "train_2023_2025")
    ood_clean, funnel_ood = apply_funnel(raw_ood, "ood_2026")

    ref_temp = float(train_clean.loc[train_clean["NoTraffic_15"], "TrackTemp"].mean())
    train_clean = attach_pirelli_and_features(train_clean, noms, ratings, ref_temp)
    ood_clean = attach_pirelli_and_features(ood_clean, noms, ratings, ref_temp)

    train_clean.to_parquet(DATA_DIR / "clean_laps_train_2023_2025.parquet", index=False)
    ood_clean.to_parquet(DATA_DIR / "clean_laps_ood_2026.parquet", index=False)

    train_15 = train_clean[train_clean["NoTraffic_15"]].copy()
    ood_15 = ood_clean[ood_clean["NoTraffic_15"]].copy()

    # Pit loss summary by circuit (2023-2025 dry races)
    pits_train = pits[pits["Year"].isin([2023, 2024, 2025])]
    pit_summary = (
        pits_train.groupby("Circuit")
        .agg(
            n_stops=("PitLossSec", "count"),
            median_pit_loss=("PitLossSec", "median"),
            iqr_pit_loss=("PitLossSec", lambda s: float(s.quantile(0.75) - s.quantile(0.25))),
            median_lane_dur=("LaneDurationSec", "median"),
        )
        .reset_index()
    )
    pit_summary.to_csv(DATA_DIR / "pit_loss_by_circuit.csv", index=False)

    # Compound & circuit coverage summary
    comp_counts_rel = train_15["Compound"].value_counts().to_dict()
    comp_counts_abs = train_15["AbsCompound"].value_counts().sort_index().to_dict()
    comp_counts_season = train_15["SeasonCompound"].value_counts().sort_index().to_dict()

    # Circuit-compound sparsity check (number of stints per circuit x relative compound)
    cc_stints = train_15.groupby(["Circuit", "Compound"])["StintId"].nunique().unstack(fill_value=0)
    sparse_pairs = int((cc_stints < 10).sum().sum())
    zero_pairs = int((cc_stints == 0).sum().sum())

    summary = {
        "ref_track_temp_c": ref_temp,
        "train_temp_min_c": float(train_15["TrackTemp"].min()),
        "train_temp_max_c": float(train_15["TrackTemp"].max()),
        "train_circuits": int(train_15["Circuit"].nunique()),
        "ood_circuits": int(ood_15["Circuit"].nunique()),
        "ood_new_circuits": sorted(set(ood_15["Circuit"].unique()) - set(train_15["Circuit"].unique())),
        "funnel_train": funnel_train,
        "funnel_ood": funnel_ood,
        "identifiability": compute_identifiability_stats(raw_train, train_15),
        "fastf1_parity": check_fastf1_parity(races, train_clean),
        "compound_counts_relative": {k: int(v) for k, v in comp_counts_rel.items()},
        "compound_counts_absolute": {k: int(v) for k, v in comp_counts_abs.items()},
        "compound_counts_season": {k: int(v) for k, v in comp_counts_season.items()},
        "circuit_compound_total_cells": int(cc_stints.size),
        "circuit_compound_lt10_stints": sparse_pairs,
        "circuit_compound_zero_stints": zero_pairs,
        "pit_loss_overall_median_sec": float(pits_train["PitLossSec"].median()),
        "pit_loss_n_obs": len(pits_train),
    }

    (RES_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
