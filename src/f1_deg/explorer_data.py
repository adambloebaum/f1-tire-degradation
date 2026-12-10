"""Export compact posterior draw payload for the standalone interactive Pit-Strategy & Degradation Explorer."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from f1_deg.paths import COMPOUND_ORDER, DATA_DIR, DEFAULT_SEED, EXPLORER_DIR, RESULTS_DIR


def build_explorer_payload(n_draws: int = 200, seed: int = DEFAULT_SEED) -> dict:
    """Package thin B1-nested-t posterior draws and circuit metadata for client-side simulation."""
    npz = np.load(RESULTS_DIR / "bayes_posterior_draws.npz", allow_pickle=True)
    bayes = json.loads((RESULTS_DIR / "bayesian_results.json").read_text(encoding="utf-8"))
    ev = json.loads((RESULTS_DIR / "evaluation_and_simulator.json").read_text(encoding="utf-8"))
    df_train = pd.read_parquet(DATA_DIR / "clean_laps_train_2023_2025.parquet")
    ratings = pd.read_csv(DATA_DIR / "pirelli_circuit_ratings.csv")
    noms = pd.read_csv(DATA_DIR / "pirelli_nominations_2023_2026.csv")
    pit_df = pd.read_csv(DATA_DIR / "pit_loss_by_circuit.csv")

    circuits = list(npz["circuits"])
    nt_theta = npz["nt_theta_c"]       # (S, 3)
    nt_gamma = npz["nt_gamma_c"]       # (S, 3)
    nt_alpha = npz["nt_alpha_c"]       # (S, 3)
    nt_u_ck = npz["nt_u_ck"]           # (S, 3, K)
    nt_tau_race = npz["nt_tau_race"]   # (S, 3)
    nt_phi_mean = npz["nt_phi_mean"]   # (S,)

    rng = np.random.default_rng(seed + 777)
    S_total = nt_theta.shape[0]
    idx = np.sort(rng.choice(S_total, size=min(n_draws, S_total), replace=False))

    # Pre-sample standard normal draws for race-to-race drift so browser simulation is deterministic
    z_race = rng.standard_normal(size=(len(idx), 3))
    z_pit = rng.standard_normal(size=(len(idx),))

    # Global mean track temp used to center RaceTempCentered during data prep
    global_mean_temp = float(df_train["RaceMeanTrackTemp"].mean())

    # Aggregate historical 2024-2025 simulator reality check by circuit
    sim_by_circ: dict[str, list[dict]] = {}
    for row in ev["strategy_simulator"]["all_races"]:
        sim_by_circ.setdefault(row["Circuit"], []).append(row)

    # Cluster info per circuit
    h4_map = {r["Circuit"]: r for r in bayes["H4_clustering"]["per_circuit_table"]}
    ratings_map = {r["Circuit"]: r.to_dict() for _, r in ratings.iterrows()}
    pit_map = {r["Circuit"]: r.to_dict() for _, r in pit_df.iterrows()}
    overall_pit = float(pit_df["median_pit_loss"].median())

    # Order circuits by descending mean u_k (rank 1 = harshest degradation)
    rank_order = sorted(circuits, key=lambda c: float(h4_map[c]["u_mean_all"]), reverse=True)
    rank_map = {c: i + 1 for i, c in enumerate(rank_order)}

    circuit_entries = []
    for k_idx, circ in enumerate(circuits):
        sub_c = df_train[df_train["Circuit"] == circ]
        default_laps = round(float(sub_c["TotalRaceLaps"].median()))
        default_temp = round(float(sub_c["RaceMeanTrackTemp"].median()), 1)
        pit_info = pit_map.get(circ, {"median_pit_loss": overall_pit, "iqr_pit_loss": 1.35})
        pit_med = round(float(pit_info["median_pit_loss"]), 2)
        pit_sd = round(min(1.2, max(0.5, float(pit_info.get("iqr_pit_loss", 1.35)) / 1.35)), 2)

        rat = ratings_map.get(circ, {})
        h4_row = h4_map.get(circ, {})

        # Nominations per year
        c_noms = noms[(noms["Circuit"] == circ) & (noms["Year"].isin([2023, 2024, 2025, 2026]))].sort_values("Year")
        nom_hist = [
            {
                "year": int(r["Year"]),
                "hard": str(r["HardC"]),
                "medium": str(r["MediumC"]),
                "soft": str(r["SoftC"]),
            }
            for _, r in c_noms.iterrows()
        ]

        # Actual 2024-2025 race history
        hist_races = sim_by_circ.get(circ, [])
        actual_summary = None
        if hist_races:
            actual_summary = {
                "n_dry_races_24_25": len(hist_races),
                "modal_stops": [int(r["modal_actual_stops"]) for r in hist_races],
                "mean_frac_2plus": round(float(np.mean([r["frac_field_2plus_stops"] for r in hist_races])), 3),
                "median_first_pit": (
                    round(float(np.nanmedian([r["actual_first_pit_median"] for r in hist_races])), 1)
                    if any(np.isfinite(r["actual_first_pit_median"]) for r in hist_races)
                    else None
                ),
            }

        circuit_entries.append(
            {
                "name": circ,
                "rank": rank_map[circ],
                "cluster": int(h4_row.get("cluster", 0)),
                "cluster_label": "High-Deg" if int(h4_row.get("cluster", 0)) >= bayes["H4_clustering"]["best_k"] - 1 else "Standard",
                "u_mean": [round(float(nt_u_ck[:, ci, k_idx].mean()), 5) for ci in range(3)],
                "u_draws": np.round(nt_u_ck[idx, :, k_idx], 5).tolist(),  # (n_draws, 3)
                "default_laps": default_laps,
                "default_temp_c": default_temp,
                "pit_loss_med": pit_med,
                "pit_loss_sd": pit_sd,
                "pirelli": {
                    "tyre_stress": int(rat.get("TyreStress", 3)),
                    "asphalt_abrasion": int(rat.get("AsphaltAbrasion", 3)),
                    "asphalt_grip": int(rat.get("AsphaltGrip", 3)),
                    "track_evolution": int(rat.get("TrackEvolution", 3)),
                    "combined_severity": int(rat.get("CombinedSeverity", 6)),
                },
                "nominations": nom_hist,
                "actual_24_25": actual_summary,
            }
        )

    return {
        "meta": {
            "model": "B1-nested-t (Hierarchical Linear + Nested Race Slope + Student-t)",
            "training_scope": "2023-2025 (62 dry races, 38,334 clean laps)",
            "compounds": COMPOUND_ORDER,
            "n_draws": len(idx),
            "global_mean_temp_c": round(global_mean_temp, 2),
            "nu_mean": round(float(bayes["B1_nested_t_params"]["nu"]["mean"]), 2),
        },
        "global_draws": {
            "theta": np.round(nt_theta[idx], 5).tolist(),
            "gamma": np.round(nt_gamma[idx], 5).tolist(),
            "alpha": np.round(nt_alpha[idx], 5).tolist(),
            "tau_race": np.round(nt_tau_race[idx], 5).tolist(),
            "phi_mean": np.round(nt_phi_mean[idx], 5).tolist(),
            "z_race": np.round(z_race, 4).tolist(),
            "z_pit": np.round(z_pit, 4).tolist(),
        },
        "circuits": sorted(circuit_entries, key=lambda c: c["name"]),
    }


def inject_payload_into_html(payload: dict) -> None:
    """Inject compact JSON payload into explorer/index.html so it works offline via file:// without CORS."""
    html_path = EXPLORER_DIR / "index.html"
    if not html_path.exists():
        return
    html = html_path.read_text(encoding="utf-8")
    compact_json = json.dumps(payload, separators=(",", ":"))
    pattern = r"(<script id=\"posterior-data\" type=\"application/json\">).*?(</script>)"
    if re.search(pattern, html, flags=re.DOTALL):
        updated = re.sub(
            pattern,
            lambda m: f"{m.group(1)}{compact_json}{m.group(2)}",
            html,
            count=1,
            flags=re.DOTALL,
        )
        html_path.write_text(updated, encoding="utf-8")


def main() -> None:
    EXPLORER_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_explorer_payload(n_draws=200)
    out_path = EXPLORER_DIR / "posterior_payload.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    inject_payload_into_html(payload)
    kb = out_path.stat().st_size / 1024.0
    print(f"Exported explorer payload ({len(payload['circuits'])} circuits, {payload['meta']['n_draws']} draws, {kb:.1f} KB) to {out_path}")


if __name__ == "__main__":
    main()
