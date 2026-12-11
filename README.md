# f1-tire-degradation

Hierarchical Bayesian decomposition of Formula 1 tire degradation, fuel burn, and track evolution across 82 dry Grands Prix (2023–2026), with an interactive client-side pit-strategy explorer and verified Pirelli compound/circuit datasets.

> Full technical writeup: [docs/writeup.md](docs/writeup.md) (identification proof, model ablation ladder, temperature pseudoreplication analysis, out-of-sample benchmarks, and pit-strategy validation).

<p align="center">
  <img src="docs/images/explorer_hero.png" alt="Interactive F1 Tire Degradation and Pit-Strategy Explorer" width="840"/>
</p>

## Headline result

Trained on 38,334 clean dry laps from 2023–2025 (62 Grands Prix, 24 circuits) and tested out-of-sample on final-stint pace forecasting across three regimes, the hierarchical nested Student-*t* model (`B1-nested-t`) with an online IRLS mid-race update outperforms Normal hierarchical Bayes and frequentist LMMs on grouped-by-race CV and 2026 OOD, ties black-box LightGBM across 2023–2025 cross-validation, and **achieves lower overall RMSE and MAE than LightGBM on the unseen 2026 regulation era** (including a 31.5% RMSE reduction on the new Madrid circuit).

| Model | By-Race CV RMSE / MAE (s) | Unseen-Circuit CV RMSE / MAE (s) | 2026 OOD RMSE / MAE (s) | Madrid 2026 (New Circuit) RMSE / MAE (s) |
|---|---|---|---|---|
| **Bayes (`B1-nested-t` + IRLS)** | 0.946 / 0.601 | 0.966 / 0.620 | **1.006 / 0.636** | **1.165 / 0.853** |
| LightGBM (black-box baseline) | **0.801 / 0.588** | **0.818 / 0.603** | 1.041 / 0.674 | 1.701 / 1.402 |
| Bayes (`B1` Normal baseline) | 0.995 / 0.716 | 0.952 / 0.673 | 1.109 / 0.767 | 1.562 / 1.181 |
| Frequentist LMM | 1.031 / 0.754 | 0.928 / 0.660 | 1.119 / 0.770 | 1.461 / 1.126 |
| Lap-Only Linear | 1.190 / 0.957 | 1.190 / 0.957 | 1.218 / 0.981 | 1.296 / 1.017 |
| Stint-Mean | 1.630 / 1.476 | 1.630 / 1.476 | 1.603 / 1.431 | 2.357 / 2.135 |

Across 2023–2025 CV, `B1-nested-t` is statistically tied with LightGBM on paired per-race Wilcoxon tests (`p = 0.31` by-race, `p = 0.33` unseen-circuit) and significantly beats `B1` Normal on grouped-by-race CV (`-0.127 s` mean race RMSE, `p = 0.0039`), while trailing `B1` (`0.952 s`) and LMM (`0.928 s`) slightly on unseen-circuit overall RMSE (`0.966 s`) because of 2025 Monaco (`3.87 s` vs. `2.79 s`) despite lower MAE (`0.620 s` vs. `0.673 s` and `0.660 s`). On the 2026 regulation change (20 dry races, 4,755 final-stint laps), `B1-nested-t` finishes 0.035 s/lap ahead of LightGBM on overall RMSE and 0.038 s/lap ahead on MAE (LightGBM retains a slight edge on median per-race RMSE, `1.002` vs. `1.019 s`, Wilcoxon `p = 0.76`).

## Key findings

- **Pit stops separate tire wear from the race clock, but fuel burn and track evolution remain structurally confounded.** Within a single stint, lap number and tire age are collinear ($r = 1.00$). Across stints, pit stops reset tire age to zero and drop within-race correlation to $r = 0.44$ ($R^2 = 0.19$). The per-race lap slope $\phi_r$ (median $-0.054$ s/lap) absorbs both fuel burn and track rubbering-in; sweeping fuel sensitivity from $0.020$ to $0.045$ s/kg shows street circuits evolve roughly $0.9$ s faster over a race distance than permanent circuits.
- **Heavy tails and weekend-to-weekend slope drift dominate model fit.** Replacing the Gaussian likelihood with Student-*t* ($\nu = 2.12, \sigma_\varepsilon = 0.270$ s) improves PSIS-LOO by $+8,387$ points over `B1`; adding nested race-within-circuit slope variation ($\tau_{\text{race}}$) adds another $+1,280$ points ($+9,668$ total) and brings in-sample 90% predictive coverage to $90.1\%$. All eight PyMC 6.4 models sample with zero divergences.
- **Compound ordering holds strictly; pooling fixes Pirelli track-matching inversion.** Under `B1-nested-t`, relative degradation slopes order Soft $+0.0894$ > Medium $+0.0612$ > Hard $+0.0491$ s/lap ($P(S > M > H) = 0.997$). Unpooled C1–C5 regressions appear inverted because Pirelli assigns C1–C3 to high-energy or abrasive tracks and C3–C5 to smooth street tracks; conditioning on circuit effects in `B2` restores monotonic C1 < C2 < C3 < C4 < C5 ordering in 2024 and near-monotonic ordering in 2025 (with C4 slightly below C3).
- **Race-level random slopes expose temperature pseudoreplication.** Without race-level random slopes (`B1`), track temperature looks artificially certain on Medium and Hard ($P(\gamma > 0) = 1.000$) because 38,334 laps get treated as independent replicates of 62 race temperatures. Adding $\tau_{\text{race}}$ keeps the same signs (Medium $+0.0042$, Hard $+0.0060$, Soft $-0.0148$ s/lap per $+10^\circ\text{C}$, likely reflecting cold Soft graining) while widening uncertainty to the 62-race effective sample size ($P(\gamma > 0) = 0.80, 0.91, 0.06$).
- **Observational telemetry shows survivorship flattening rather than a tire cliff.** Across piecewise-hinge (`B3`), quadratic (`B4`), P-spline (`B5`), and Gaussian Process (`B6`) models, curves bend concave rather than accelerating upward ($\delta_{\text{Medium}} = -0.025$ s/lap, $\delta_{\text{Hard}} = -0.010$ s/lap), likely reflecting teams pitting before severe degradation occurs.
- **Latent circuit effects track Pirelli Asphalt Abrasion, not Tyre Stress.** Persistent circuit shifts $u_{ck}$ correlate with Pirelli's published Asphalt Abrasion rating at Spearman $\rho = +0.628$ ($p = 0.0010$) and Combined Severity at $\rho = +0.544$ ($p = 0.0060$), while Tyre Stress alone is weaker ($\rho = +0.314, p = 0.135$), likely because Pirelli offsets high-energy tracks with harder compounds.
- **Posterior pit-strategy simulation tracks real team stop counts.** Across 41 dry 2024–2025 races, simulated $P(\text{2-stop faster})$ correlates with the actual share of finishers running 2+ stops at $\rho = +0.479$ ($p = 0.0015$), with $85.4\%$ of actual modal stop counts falling inside the model's 90% credible decision band.

## Diagnostic highlights

<p align="center">
  <img src="docs/images/fig3_circuit_effects_h4.png" alt="Circuit degradation hierarchy vs Pirelli ratings" width="840"/>
</p>
<p align="center">
  <img src="docs/images/fig5_predictive_eval.png" alt="Out-of-sample RMSE and 90% PPI coverage" width="840"/>
</p>

## Interactive Pit-Strategy & Degradation Explorer

Open [explorer/index.html](explorer/index.html) directly in any browser (zero build step, zero server required). It embeds 200 posterior draws per circuit from `B1-nested-t` (`explorer/posterior_payload.json`, 170 KB) and runs live client-side strategy optimization across all 24 circuits as you adjust track temperature, pit-lane loss, race distance, and weekend drift ($\tau_{\text{race}}$).

## Open Pirelli & pit-loss datasets

Three curated CSV tables are tracked directly in `data/` so anyone can reuse them without scraping or re-fetching telemetry:

| File | Rows | Contents |
|---|---|---|
| [`data/pirelli_nominations_2023_2026.csv`](data/pirelli_nominations_2023_2026.csv) | 94 | Verified Pirelli Hard/Medium/Soft `C1`–`C6` allocations across all 2023–2026 Grands Prix, including non-consecutive skips (e.g., 2025 Spa/Austin/Mexico). |
| [`data/pirelli_circuit_ratings.csv`](data/pirelli_circuit_ratings.csv) | 24 | Published Pirelli 1–5 ratings (`TyreStress`, `AsphaltAbrasion`, `AsphaltGrip`, `TrackEvolution`, `CombinedSeverity`). |
| [`data/pit_loss_by_circuit.csv`](data/pit_loss_by_circuit.csv) | 24 | Empirical green-flag pit-stop time loss (median, IQR, and sample count across 1,437 green-flag stops, 2023–2025). |

Cleaned modeling Parquets (`data/clean_laps_train_2023_2025.parquet` and `data/clean_laps_ood_2026.parquet`) are also included so you can run modeling, evaluation, figures, and tests out of the box without hitting the OpenF1 API.

## Run it locally

Requires Python 3.12+. [uv](https://github.com/astral-sh/uv) handles the virtual environment.

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e . --no-build-isolation
```

The `f1-deg` CLI exposes each pipeline stage:

```bash
# Optional: re-fetch 2023-2026 lap, stint, weather, and race-control data from OpenF1 API
f1-deg fetch

# Rebuild Pirelli metadata CSVs and clean train/OOD Parquets
f1-deg pirelli
f1-deg prepare

# Stage 1 frequentist LMMs, curve checks, traffic & fuel sensitivity grids
f1-deg frequentist

# Stage 2 PyMC + nutpie hierarchical Bayesian models (B1, B1-t, B1-nested-t, B2-B6)
f1-deg bayesian

# 5-fold grouped-by-race CV, 5-fold unseen-circuit CV, 2026 OOD test, and strategy simulator
f1-deg evaluate

# Render figures (results/figures/ + docs/images/) and update explorer/index.html payload
f1-deg figures
f1-deg explorer
```

## Project layout

```
f1-tire-degradation/
├── src/f1_deg/
│   ├── cli.py                  # `f1-deg` CLI entry point
│   ├── paths.py                # Canonical paths and constants
│   ├── fetch_openf1.py         # OpenF1 API collector with caching & retry backoff
│   ├── pirelli.py              # Verified 2023-2026 Pirelli compound & rating tables
│   ├── prepare.py              # Filtering funnel, traffic flags, pit-loss estimation
│   ├── frequentist.py          # Stage 1 LMMs, LRTs, curve shapes, fuel/traffic grids
│   ├── bayesian.py             # Stage 2 PyMC + nutpie models (B1..B6, B1-nested-t)
│   ├── evaluate.py             # Online Student-t IRLS filter, CV/OOD benchmarks, simulator
│   ├── figures.py              # Tufte-style Matplotlib figures
│   └── explorer_data.py        # Posterior draw exporter for the browser explorer
├── explorer/
│   ├── index.html              # Zero-dependency interactive pit-strategy explorer
│   └── posterior_payload.json  # 24 circuits x 200 posterior draws (170 KB)
├── data/                       # Curated Pirelli/pit-loss CSVs & clean Parquets
├── results/                    # JSON metrics & static figures (large .npz traces gitignored)
├── docs/
│   ├── writeup.md              # Full technical writeup
│   └── images/                 # Showcase figures & explorer screenshot
└── tests/                      # Unit, schema, and IRLS correctness tests
```

## Tests

```bash
pytest -v
```

Tests cover Pirelli schema integrity, clean Parquet invariants, Student-*t* IRLS outlier resistance on synthetic heavy-tailed data, physical monotonicity of the pit-strategy simulator, and explorer payload completeness.

## Tech stack

Python 3.13, PyMC 6, nutpie (Rust NUTS), ArviZ, NumPy, SciPy, pandas, PyArrow, statsmodels, scikit-learn, LightGBM, Matplotlib, vanilla HTML/CSS/SVG/JS, uv.

## License

MIT.
