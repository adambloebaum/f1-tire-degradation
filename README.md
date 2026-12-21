# f1-tire-degradation

Hierarchical Bayesian decomposition of Formula 1 tire degradation, fuel burn, and track evolution across 82 dry Grands Prix (2023–2026), with an interactive client-side pit-strategy explorer and verified Pirelli compound/circuit datasets.

> Paper: [paper/f1-tire-degradation.pdf](paper/f1-tire-degradation.pdf) (19 pages: data, model, four hypothesis tests, forecast benchmarks, and pit-strategy validation). A shorter technical note is in [docs/writeup.md](docs/writeup.md), and an interactive pit-strategy figure is at [adambloebaum.com/works/f1-tire-degradation](https://adambloebaum.com/works/f1-tire-degradation/).

<p align="center">
  <img src="docs/images/explorer_hero.png" alt="Interactive F1 Tire Degradation and Pit-Strategy Explorer" width="840"/>
</p>

## Headline result

**LightGBM had the lowest final-stint forecast error in all three evaluations.** On 4,755 laps across 20 dry races in 2026, its RMSE was 1.037 seconds per lap, compared with 1.084 for the nested Student-*t* model. The difference across those 20 races was inconclusive in a paired Wilcoxon test (`p = 0.143`). The nested model led on the new Madrid circuit.

Every forecast uses the driver's own stint start as a cutoff for the entire field. A rival's lap can contribute only if it finished before that cutoff. The benchmark assumes the tire choice is known and estimates pace on laps later classified as clean. It uses 38,334 clean training laps from 62 dry races in 2023–2025.

| Model | By-race CV RMSE / MAE (s) | Unseen-circuit CV RMSE / MAE (s) | 2026 RMSE / MAE (s) | Madrid 2026 RMSE / MAE (s) |
|---|---|---|---|---|
| LightGBM | **0.805 / 0.590** | **0.860 / 0.635** | **1.037 / 0.683** | 1.718 / 1.412 |
| Bayes (`B1-nested-t` + IRLS) | 1.167 / 0.692 | 1.201 / 0.725 | 1.084 / 0.721 | **1.253 / 0.897** |
| Bayes (`B1` Normal) | 1.136 / 0.774 | 1.116 / 0.750 | 1.217 / 0.853 | 1.975 / 1.603 |
| Frequentist LMM | 1.192 / 0.796 | 1.152 / 0.759 | 1.244 / 0.864 | 1.901 / 1.557 |
| Lap-only linear | 1.395 / 0.965 | 1.395 / 0.965 | 1.241 / 0.954 | 1.490 / 1.119 |
| Stint mean | 1.625 / 1.472 | 1.625 / 1.472 | 1.609 / 1.439 | 2.357 / 2.135 |

The [forecast results](results/evaluation_and_simulator.json) use only observations available at each cutoff. The [original retrospective scores](results/retrospective_evaluation.json) use later laps and full-race weather. The [writeup](docs/writeup.md#forecasting-protocol) explains the scoring sample and differences between the two evaluations.

## Key findings

- **Pit stops separate tire wear from the race clock, but fuel burn and track evolution remain structurally confounded.** Within a single stint, lap number and tire age are collinear ($r = 1.00$). Across stints, pit stops reset tire age to zero and drop within-race correlation to $r = 0.44$ ($R^2 = 0.19$). The per-race lap slope $\phi_r$ (median $-0.054$ s/lap) absorbs both fuel burn and track rubbering-in; sweeping fuel sensitivity from $0.020$ to $0.045$ s/kg shows street circuits evolve roughly $0.9$ s faster over a race distance than permanent circuits.
- **Heavy tails and weekend-to-weekend slope drift dominate model fit.** Replacing the Gaussian likelihood with Student-*t* ($\nu = 2.12, \sigma_\varepsilon = 0.270$ s) improves PSIS-LOO by $+8,387$ points over `B1`; adding nested race-within-circuit slope variation ($\tau_{\text{race}}$) adds another $+1,280$ points ($+9,668$ total) and brings in-sample 90% predictive coverage to $90.1\%$. All eight PyMC 6.4 models sample with zero divergences.
- **Soft > Medium > Hard holds; circuit effects explain most of the C1–C5 inversion.** Under `B1-nested-t`, relative degradation slopes order Soft $+0.0894$ > Medium $+0.0612$ > Hard $+0.0491$ s/lap ($P(S > M > H) = 0.997$). Unpooled C1–C5 regressions appear inverted because Pirelli assigns C1–C3 to high-energy or abrasive tracks and C3–C5 to smooth street tracks; conditioning on circuit effects in `B2` restores monotonic C1 < C2 < C3 < C4 < C5 ordering in 2024 and near-monotonic ordering in 2025 (with C4 slightly below C3). The 2023 order is incomplete: C3 and C4 are nearly level, and C5 ($+0.0167$, 95% CI $[-0.0217, +0.0522]$) has only 43 clean laps.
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

Three curated CSV tables are tracked directly in `data/` for reuse without scraping or re-fetching telemetry (see [License](#license) for terms):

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
# Fetch raw timing data before prepare, including after upgrading an older cache
f1-deg fetch

# Rebuild Pirelli metadata, clean laps and timestamped forecast history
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
├── data/                       # Pirelli/pit-loss CSVs, clean laps and forecast history
├── results/                    # JSON metrics & static figures (large .npz traces gitignored)
├── paper/
│   ├── paper.md                # Paper source (Pandoc Markdown)
│   ├── build.sh                # Builds the PDF with pandoc and headless Chrome
│   └── f1-tire-degradation.pdf # Built paper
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

The code is under the [MIT License](LICENSE). The data is not: [OpenF1](https://openf1.org) is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so files derived from it are shared here under the same license, for non-commercial use with attribution. [data/LICENSE.md](data/LICENSE.md) lists them.

This is an independent analysis of publicly available timing data from [OpenF1](https://openf1.org). It is not affiliated with or endorsed by Formula 1, the FIA, Pirelli, or any team. F1, Formula 1, and related marks are trademarks of Formula One Licensing B.V.
