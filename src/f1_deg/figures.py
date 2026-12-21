"""Generate Tufte-style diagnostic and showcase figures from pipeline outputs."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from f1_deg.paths import COMPOUND_ORDER, DOCS_IMAGES_DIR, FIGURES_DIR, RESULTS_DIR
from f1_deg.plot_style import COMPOUND_COLORS, COMPOUND_STYLES, configure_plots


def save_figure(fig, name: str) -> None:
    """Write a PNG for the README and web, and an SVG for the paper."""
    fig.savefig(FIGURES_DIR / f"{name}.png")
    fig.savefig(FIGURES_DIR / f"{name}.svg", metadata={"Date": None})


def make_fig1_degradation_curves(plt, eda: dict, bayes: dict) -> None:
    """Small multiples of SOFT/MEDIUM/HARD Bayesian degradation curves + stint-age support."""
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(9.2, 4.3),
        sharex="col",
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08, "wspace": 0.22},
    )
    curves = bayes["bayes_curves"]
    support = eda["identifiability"]["stint_age_support"]

    ymax = 0.0
    for c in COMPOUND_ORDER:
        max_plot = 26 if c == "SOFT" else (32 if c == "MEDIUM" else 35)
        age_arr = np.array(curves[c]["age"])
        m = age_arr <= max_plot
        ymax = max(
            ymax,
            float(np.max(np.array(curves[c]["pspline_q95"])[m])),
            float(np.max(np.array(curves[c]["nested_t_q95"])[m])),
        )
    ymax = min(max(ymax * 1.12, 2.0), 3.3)

    age_ticks = [5, 10, 15, 20, 25, 30, 35]
    for i, c in enumerate(COMPOUND_ORDER):
        ax = axes[0, i]
        ax_bar = axes[1, i]
        cv = curves[c]
        age = np.array(cv["age"])
        max_plot = 26 if c == "SOFT" else (32 if c == "MEDIUM" else 35)
        mask = age <= max_plot
        a = age[mask]

        ax.fill_between(
            a,
            np.array(cv["pspline_q05"])[mask],
            np.array(cv["pspline_q95"])[mask],
            color=COMPOUND_COLORS[c],
            alpha=0.14,
            linewidth=0,
            label="P-spline 90% CI" if i == 0 else None,
        )
        ax.plot(
            a,
            np.array(cv["nested_t_mean"])[mask],
            color="black",
            linestyle="-",
            linewidth=1.45,
            label="Nested Student-t linear" if i == 0 else None,
        )
        ax.plot(
            a,
            np.array(cv["piecewise_mean"])[mask],
            color=COMPOUND_COLORS[c],
            linestyle="--",
            linewidth=1.4,
            label="Piecewise cliff" if i == 0 else None,
        )
        ax.plot(
            a,
            np.array(cv["pspline_mean"])[mask],
            color=COMPOUND_COLORS[c],
            linestyle="-",
            linewidth=1.7,
            label="P-spline" if i == 0 else None,
        )
        ax.plot(
            a,
            np.array(cv["gp_mean"])[mask],
            color="#555555",
            linestyle=":",
            linewidth=1.45,
            label="GP (Matérn-5/2)" if i == 0 else None,
        )

        ax.axhline(0.0, color="#888888", linewidth=0.6)
        ax.set_title(f"{c.title()} (n = {support[c]['total_stints']:,} stints)", pad=5)
        ax.set_ylim(-0.15, ymax)
        ax.set_xlim(0, max_plot + 1.5)
        if i == 0:
            ax.set_ylabel("Cumulative degradation (s)")
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.5)

        xs = [t for t in age_ticks if t <= max_plot]
        ys = [support[c]["stints_reaching"][str(t)] for t in xs]
        ax_bar.bar(xs, ys, width=2.6, color="#666666", alpha=0.75, edgecolor="none")
        ax_bar.set_xlim(0, max_plot + 1.5)
        ax_bar.set_xlabel("Tire age (laps)")
        if i == 0:
            ax_bar.set_ylabel("Stints ≥ a")
        ax_bar.tick_params(axis="y", labelsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=5,
        frameon=False,
        fontsize=8.8,
    )
    save_figure(fig, "fig1_degradation_curves")
    plt.close(fig)


def make_fig2_posteriors_h1_h2(plt, bayes: dict) -> None:
    """Two-panel posterior summary: (a) Season-specific C-compound slopes; (b) Temperature effect gamma_c."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.30}
    )

    sc_dict = bayes["B2_season_C_params"]["theta_sc"]
    items = sorted(sc_dict.items(), key=lambda kv: (int(kv[0].split("_")[0]), int(kv[0].split("_C")[1])))
    y_pos = np.arange(len(items))
    yr_colors = {"2023": "#222222", "2024": "#666666", "2025": "#B22222"}
    yr_markers = {"2023": "o", "2024": "s", "2025": "^"}

    for idx, (sc, vals) in enumerate(items):
        yr = sc.split("_")[0]
        col = yr_colors.get(yr, "black")
        mk = yr_markers.get(yr, "o")
        ax1.plot([vals["q025"], vals["q975"]], [idx, idx], color=col, linewidth=1.0, alpha=0.65)
        ax1.plot([vals["q05"], vals["q95"]], [idx, idx], color=col, linewidth=2.4)
        ax1.scatter([vals["mean"]], [idx], color=col, marker=mk, s=26, zorder=4)

    primary = bayes["B1_nested_t_params"]
    for c in COMPOUND_ORDER:
        m = primary["theta_c"][c]["mean"]
        ax1.axvline(m, color=COMPOUND_COLORS[c], linestyle=COMPOUND_STYLES[c], linewidth=0.9, alpha=0.75)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([k.replace("_", " ") for k, _ in items], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Degradation slope (s / lap)")
    ax1.set_title("(a) Season-specific Pirelli C-compound slopes", pad=6)
    ax1.grid(axis="x", color="#E5E5E5", linewidth=0.5)

    leg_el = [
        Line2D([0], [0], marker="o", color="#222222", lw=0, markersize=5, label="2023"),
        Line2D([0], [0], marker="s", color="#666666", lw=0, markersize=5, label="2024"),
        Line2D([0], [0], marker="^", color="#B22222", lw=0, markersize=5, label="2025"),
    ]
    ax1.legend(handles=leg_el, loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5)

    gamma = primary["gamma_c_per_10C"]
    theta = primary["theta_c"]
    y2 = np.arange(3)
    xmin = min(g["q025"] for g in gamma.values())
    xmax = max(g["q975"] for g in gamma.values())
    span = max(xmax - xmin, 0.015)

    for i, c in enumerate(COMPOUND_ORDER):
        g = gamma[c]
        col = COMPOUND_COLORS[c]
        ax2.plot([g["q025"], g["q975"]], [i, i], color=col, linewidth=1.2, alpha=0.65)
        ax2.plot([g["q05"], g["q95"]], [i, i], color=col, linewidth=3.0)
        ax2.scatter([g["mean"]], [i], color=col, s=42, zorder=4)
        ax2.text(
            g["mean"],
            i - 0.24,
            f"{g['mean']:+.4f} (P>0 = {g['prob_gt_0']:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        )
    ax2.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{c.title()}\n(θ={theta[c]['mean']:.3f})" for c in COMPOUND_ORDER], fontsize=9.5)
    ax2.set_xlim(xmin - 0.22 * span, xmax + 0.25 * span)
    ax2.set_ylim(-0.65, 2.45)
    ax2.invert_yaxis()
    ax2.set_xlabel("Slope change per +10°C track temp (s / lap)")
    ax2.set_title("(b) Track-temperature effect γ (B1-nested-t)", pad=6)
    ax2.grid(axis="x", color="#E5E5E5", linewidth=0.5)

    save_figure(fig, "fig2_posteriors_h1_h2")
    plt.close(fig)


def make_fig3_circuit_effects_h4(plt, freq: dict, bayes: dict) -> None:
    """Two-panel circuit hierarchy figure: (a) Circuit random effects with shrinkage; (b) vs Pirelli ratings."""
    h4 = bayes["H4_clustering"]
    df_u = pd.DataFrame(h4["per_circuit_table"]).sort_values("u_mean_all", ascending=True).reset_index(drop=True)

    cc_df = pd.DataFrame(freq["curve_and_lmm"]["circuit_compound_slopes"])
    comp_means = cc_df.groupby("Compound")["slope"].transform("mean")
    cc_df["dev"] = cc_df["slope"] - comp_means
    unpooled = cc_df.groupby("Circuit")["dev"].mean().to_dict()
    df_u["unpooled_dev"] = df_u["Circuit"].map(unpooled)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.4, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28}
    )

    cluster_colors = {0: "#555555", 1: "#B22222", 2: "#B8860B", 3: "#111111"}
    if h4["best_k"] >= 3:
        cluster_colors = {0: "#555555", 1: "#B8860B", 2: "#B22222", 3: "#111111"}
    cluster_markers = {0: "o", 1: "s", 2: "^", 3: "D"}

    y = np.arange(len(df_u))
    for i, row in df_u.iterrows():
        cl = int(row["cluster"])
        col = cluster_colors.get(cl, "black")
        mk = cluster_markers.get(cl, "o")
        sd_avg = float(np.sqrt((row["sd_SOFT"] ** 2 + row["sd_MEDIUM"] ** 2 + row["sd_HARD"] ** 2) / 9.0))
        ax1.plot(
            [row["u_mean_all"] - 1.645 * sd_avg, row["u_mean_all"] + 1.645 * sd_avg],
            [i, i],
            color=col,
            lw=1.4,
        )
        ax1.scatter([row["u_mean_all"]], [i], color=col, marker=mk, s=28, zorder=4)
        if np.isfinite(row["unpooled_dev"]):
            ax1.scatter(
                [row["unpooled_dev"]],
                [i],
                facecolors="none",
                edgecolors="#888888",
                marker="o",
                s=22,
                lw=0.8,
                zorder=3,
            )

    ax1.axvline(0.0, color="#777777", linestyle="--", lw=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df_u["Circuit"], fontsize=8.3)
    ax1.set_xlabel("Mean circuit degradation shift u (s / lap)")
    ax1.set_title("(a) Pooled posterior u vs. unpooled LMM", pad=6)
    ax1.grid(axis="x", color="#E5E5E5", lw=0.5)

    best_k = h4["best_k"]
    tier_names = {
        0: "Low-deg cluster",
        1: "Mid-deg cluster" if best_k >= 3 else "High-deg cluster",
        2: "High-deg cluster",
        3: "Extreme cluster",
    }
    leg1 = [
        Line2D([0], [0], marker=cluster_markers[c], color=cluster_colors[c], lw=0, ms=5, label=tier_names[c])
        for c in range(best_k)
    ] + [Line2D([0], [0], marker="o", color="#888888", markerfacecolor="none", lw=0, ms=5, label="Unpooled LMM")]
    ax1.legend(handles=leg1, loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)

    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.14, 0.14, size=len(df_u))
    xv = df_u["CombinedSeverity"].to_numpy(dtype=float) + jitter
    yv = df_u["u_mean_all"].to_numpy(dtype=float)

    for i, row in df_u.iterrows():
        cl = int(row["cluster"])
        ax2.scatter([xv[i]], [yv[i]], color=cluster_colors[cl], marker=cluster_markers[cl], s=36, zorder=4)

    slope_fit, intercept_fit = np.polyfit(df_u["CombinedSeverity"], yv, 1)
    xs_line = np.linspace(df_u["CombinedSeverity"].min() - 0.2, df_u["CombinedSeverity"].max() + 0.2, 50)
    ax2.plot(xs_line, intercept_fit + slope_fit * xs_line, color="#333333", linestyle="--", lw=1.0, alpha=0.8)

    label_offsets = {
        "Bahrain": (0.20, 0.0018, "left"),
        "Belgium": (-0.24, 0.0012, "right"),
        "Japan": (-0.25, 0.0022, "right"),
        "Abu Dhabi": (0.22, 0.0018, "left"),
        "China": (0.24, -0.0014, "left"),
        "Spain": (-0.22, 0.0025, "right"),
        "Monaco": (0.22, -0.0018, "left"),
        "Las Vegas": (-0.24, 0.0020, "right"),
        "Qatar": (-0.24, -0.0022, "right"),
        "United States": (0.24, -0.0004, "left"),
        "Great Britain": (-0.25, 0.0005, "right"),
        "Mexico City": (-0.22, 0.0016, "right"),
        "Miami": (0.25, -0.0025, "left"),
        "Canada": (0.22, 0.0018, "left"),
    }
    for i, row in df_u.iterrows():
        cname = row["Circuit"]
        if cname not in label_offsets:
            continue
        x0, y0 = xv[i], yv[i]
        dx, dy, ha = label_offsets[cname]
        ax2.annotate(
            cname,
            xy=(x0, y0),
            xytext=(x0 + dx, y0 + dy),
            fontsize=7.6,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#AAAAAA", "lw": 0.5},
        )

    corr_sev = h4["correlations_with_pirelli"]["CombinedSeverity"]
    corr_abr = h4["correlations_with_pirelli"]["AsphaltAbrasion"]
    ax2.text(
        0.04,
        0.96,
        (
            f"Abrasion ρ = {corr_abr['spearman_u_mean']:.2f} "
            f"(Med {corr_abr['spearman_u_med']:.2f}, p = {corr_abr['p_u_med']:.3f})\n"
            f"Severity ρ = {corr_sev['spearman_u_mean']:.2f} "
            f"(Med {corr_sev['spearman_u_med']:.2f}, p = {corr_sev['p_u_med']:.3f})"
        ),
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CCCCCC"},
    )
    ax2.set_xlim(1.3, 10.6)
    ax2.axhline(0.0, color="#888888", linestyle=":", lw=0.7)
    ax2.set_xlabel("Pirelli combined severity (Tyre Stress + Abrasion, 2–10)")
    ax2.set_ylabel("Mean circuit degradation shift u (s / lap)")
    ax2.set_title("(b) Posterior circuit effects vs. Pirelli ratings", pad=6)
    ax2.grid(color="#EEEEEE", lw=0.5)

    save_figure(fig, "fig3_circuit_effects_h4")
    plt.close(fig)


def make_fig4_fuel_and_diagnostics(plt, freq: dict, bayes: dict) -> None:
    """Two-panel figure: (a) Fuel sensitivity grid vs implied track evolution; (b) Binned residuals vs tire age."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"wspace": 0.28})

    grid = pd.DataFrame(freq["fuel_sensitivity"]["grid"])
    sf = grid["fuel_sens_s_per_kg"].to_numpy()
    ax1.plot(sf, grid["median_implied_evo_total_s"], color="black", marker="o", lw=1.6, ms=4.5, label="All dry races (median)")
    ax1.plot(sf, grid["street_median_evo_total_s"], color="#B22222", linestyle="--", marker="^", lw=1.3, ms=4.5, label="Street circuits")
    ax1.plot(sf, grid["permanent_median_evo_total_s"], color="#555555", linestyle=":", marker="s", lw=1.3, ms=4.2, label="Permanent circuits")
    ax1.axhline(0.0, color="#888888", lw=0.8)
    ax1.axvline(0.031, color="#B8860B", linestyle="-.", lw=1.1, label="TUM median (0.031 s/kg)")
    ax1.set_xlabel("Assumed fuel sensitivity (s / kg, 110 kg race burn)")
    ax1.set_ylabel("Implied full-race track evolution (s)")
    ax1.set_title("(a) Fuel vs. track evolution sensitivity grid", pad=6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0)
    ax1.grid(color="#EEEEEE", lw=0.5)

    binned = bayes["PPC_B1_nested_t"]["binned_residuals_by_age"]
    dodge = {"SOFT": -0.4, "MEDIUM": 0.0, "HARD": 0.4}
    for c in COMPOUND_ORDER:
        rows = binned[c]
        xs = [r["age_mid"] + dodge[c] for r in rows]
        ys = [r["mean_resid"] for r in rows]
        err = [1.96 * r["se_resid"] for r in rows]
        ax2.errorbar(
            xs,
            ys,
            yerr=err,
            color=COMPOUND_COLORS[c],
            linestyle=COMPOUND_STYLES[c],
            marker="o",
            ms=3.8,
            lw=1.2,
            capsize=2.0,
            label=c.title(),
        )
    ax2.axhline(0.0, color="#666666", lw=0.9, linestyle="--")
    ax2.set_ylim(-0.17, 0.29)
    ax2.set_xlabel("Tire age (laps)")
    ax2.set_ylabel("Mean residual ± 1.96 SE (s)")
    ax2.set_title("(b) B1-nested-t mean residuals (right-skewed tail)", pad=6)
    ax2.legend(loc="lower right", ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.2)
    ax2.grid(color="#EEEEEE", lw=0.5)

    save_figure(fig, "fig4_fuel_and_diagnostics")
    plt.close(fig)


def make_fig5_predictive_eval(plt, ev: dict) -> None:
    """Two-panel evaluation: (a) Out-of-sample RMSE across 3 regimes; (b) 90% PPI calibration Normal vs Nested-t."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.4, 4.0), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.28}
    )

    regimes = [
        ("Final-Stint CV\n(by Race)", ev["forecast_cv_by_race"]["overall"]),
        ("Unseen-Circuit\nCV (2023–25)", ev["generalization_cv_by_circuit"]["overall"]),
        ("2026 OOD\n(New Regs)", ev["ood_2026"]["overall"]),
    ]
    model_keys = ["stint_mean", "lap_only", "gbm", "lmm", "bayes_normal", "bayes_nested_t"]
    model_labels = ["Stint Mean", "Lap-Only", "LightGBM", "LMM", "Bayes (Normal)", "Bayes (Nested-t)"]
    bar_colors = ["#D8D8D8", "#AEAEAE", "#666666", "#B8860B", "#E07A5F", "#B22222"]

    x = np.arange(len(regimes))
    width = 0.132
    for mi, (mk, ml, col) in enumerate(zip(model_keys, model_labels, bar_colors)):
        vals = [r[1][mk]["rmse"] for r in regimes]
        offset = (mi - 2.5) * width
        bars = ax1.bar(x + offset, vals, width=width * 0.90, color=col, edgecolor="black", linewidth=0.4, label=ml)
        if mk in ("bayes_nested_t", "gbm"):
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=9)
    ax1.set_ylim(0.0, 2.08)
    ax1.set_ylabel("Out-of-sample RMSE (s)")
    ax1.set_title("(a) Final-stint RMSE across test regimes", pad=6)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.4)
    ax1.grid(axis="y", color="#EEEEEE", lw=0.5)

    # Panel B: Side-by-side 90% PPI coverage annotated with mean interval width
    reg_short = ["By-Race\nCV", "Unseen-\nCircuit CV", "2026\nOOD"]
    cov_norm = [r[1]["bayes_normal"]["ppi90_coverage"] * 100.0 for r in regimes]
    cov_nt = [r[1]["bayes_nested_t"]["ppi90_coverage"] * 100.0 for r in regimes]
    w_norm = [r[1]["bayes_normal"]["ppi90_mean_width"] for r in regimes]
    w_nt = [r[1]["bayes_nested_t"]["ppi90_mean_width"] for r in regimes]

    xb = np.arange(len(reg_short))
    bw = 0.36
    b1 = ax2.bar(xb - bw / 2, cov_norm, width=bw * 0.90, color="#E07A5F", edgecolor="black", lw=0.5, label="Bayes (Normal)")
    b2 = ax2.bar(xb + bw / 2, cov_nt, width=bw * 0.90, color="#B22222", edgecolor="black", lw=0.5, label="Bayes (Nested-t)")
    for b, h, w in zip(b1, cov_norm, w_norm):
        ax2.text(b.get_x() + b.get_width() / 2, h - 2, f"{h:.1f}%\n({w:.1f} s)", ha="center", va="top", fontsize=7.2)
    for b, h, w in zip(b2, cov_nt, w_nt):
        ax2.text(b.get_x() + b.get_width() / 2, h - 2, f"{h:.1f}%\n({w:.1f} s)", ha="center", va="top", fontsize=7.2, color="white")

    ax2.axhline(90.0, color="black", linestyle="--", linewidth=1.1, label="Nominal 90%")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(reg_short, fontsize=9)
    ax2.set_ylim(0, 124)
    ax2.set_yticks(range(0, 101, 20))
    ax2.set_ylabel("Empirical 90% PPI coverage (%)")
    ax2.set_title("(b) 90% PPI coverage (mean width in s)", pad=6)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.4)
    ax2.grid(axis="y", color="#EEEEEE", lw=0.5)

    save_figure(fig, "fig5_predictive_eval")
    plt.close(fig)


def make_fig6_strategy_simulator(plt, ev: dict) -> None:
    """2x2 panel comparing simulated 1-stop vs 2-stop race times with 90% credible bands and actual pit laps."""
    showcase = ev["strategy_simulator"]["showcase_races"]
    keys = [k for k in ["2024_01", "2024_10", "2024_16", "2025_05"] if k in showcase]
    if len(keys) < 4:
        keys = list(showcase.keys())[:4]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8), gridspec_kw={"hspace": 0.40, "wspace": 0.24})
    axes_flat = axes.ravel()

    for idx, rk in enumerate(keys):
        ax = axes_flat[idx]
        sc = showcase[rk]
        c1 = pd.DataFrame(sc["one_stop_curve"])
        b2 = sc["best_2stop"]

        ax.fill_between(c1["pit_lap"], c1["q05_delta"], c1["q95_delta"], color="#666666", alpha=0.18, lw=0)
        ax.plot(c1["pit_lap"], c1["mean_delta"], color="black", lw=1.6, label=f"Best 1-stop ({sc['best_1stop']['plan']})")

        ax.axhspan(b2["delta_q05"], b2["delta_q95"], color="#B22222", alpha=0.14, lw=0)
        ax.axhline(b2["delta_mean"], color="#B22222", linestyle="--", lw=1.5, label=f"Best 2-stop ({b2['plan']})")

        actual_pits = sc["actual_first_pit_laps"]
        if actual_pits:
            y_lo = min(float(c1["q05_delta"].min()), float(b2["delta_q05"])) - 2.0
            ax.scatter(
                actual_pits,
                np.full(len(actual_pits), y_lo + 0.6),
                marker="|",
                s=70,
                color="#B8860B",
                lw=1.3,
                label="Actual 1st pit laps",
                zorder=5,
            )

        y_top = max(float(c1["q95_delta"].max()), float(b2["delta_q95"]))
        y_bot = min(float(c1["q05_delta"].min()), float(b2["delta_q05"])) - 3.0
        ax.set_ylim(y_bot, y_top + 0.34 * (y_top - y_bot))
        ax.set_title(
            f"{sc['title']}  (P[2-stop] = {100 * sc['prob_2stop_faster']:.0f}%, actual = {sc['actual_modal_stops']}-stop)",
            fontsize=9.4,
            pad=5,
        )
        ax.set_xlabel("First pit-stop lap")
        if idx % 2 == 0:
            ax.set_ylabel("Time vs. optimal mean (s)")
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)
        ax.grid(color="#EEEEEE", lw=0.5)

    save_figure(fig, "fig6_strategy_simulator")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    plt = configure_plots()

    eda = json.loads((RESULTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    freq = json.loads((RESULTS_DIR / "frequentist_results.json").read_text(encoding="utf-8"))
    bayes = json.loads((RESULTS_DIR / "bayesian_results.json").read_text(encoding="utf-8"))
    ev = json.loads((RESULTS_DIR / "evaluation_and_simulator.json").read_text(encoding="utf-8"))

    make_fig1_degradation_curves(plt, eda, bayes)
    make_fig2_posteriors_h1_h2(plt, bayes)
    make_fig3_circuit_effects_h4(plt, freq, bayes)
    make_fig4_fuel_and_diagnostics(plt, freq, bayes)
    make_fig5_predictive_eval(plt, ev)
    make_fig6_strategy_simulator(plt, ev)

    # Copy publication figures into docs/images for README and docs/writeup.md
    for fname in (
        "fig1_degradation_curves.png",
        "fig2_posteriors_h1_h2.png",
        "fig3_circuit_effects_h4.png",
        "fig4_fuel_and_diagnostics.png",
        "fig5_predictive_eval.png",
        "fig6_strategy_simulator.png",
    ):
        shutil.copy2(FIGURES_DIR / fname, DOCS_IMAGES_DIR / fname)

    print(f"Generated all 6 figures in {FIGURES_DIR} and synced to {DOCS_IMAGES_DIR}")


if __name__ == "__main__":
    main()
