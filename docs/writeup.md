# Separating Tire Degradation from Fuel Burn and Track Evolution in Formula 1 Racing

*Hierarchical Bayesian modeling, online Student-t pace filtering, and probabilistic pit-strategy simulation across 82 dry Grands Prix (2023–2026).*

---

## 1. The Modeling Problem

Every Formula 1 race lap mixes four moving effects into a single stopwatch number:

1. **Tire degradation** slows a car down as its tire age $a_{i,r,l}$ increases within a stint.
2. **Fuel burn** lightens the car by roughly $1.6$–$2.0\text{ kg/lap}$ (around $110\text{ kg}$ over a Grand Prix), speeding it up by $0.05$–$0.07\text{ s/lap}$.
3. **Track evolution** deposits rubber and alters surface grip as the race progresses (faster early on dusty street circuits, flatter on heavily rubbered permanent venues).
4. **Confounders** — driver/car baseline pace, dirty-air traffic, pit in/out laps, Safety Cars, Virtual Safety Cars (VSC), and mid-race weather shifts — can easily exceed $0.5$–$5.0\text{ s/lap}$ and overwhelm a $0.05\text{ s/lap}$ degradation signal if left unmodeled.

Within a single uninterrupted stint, lap number $\ell$ and tire age $a$ increment in lockstep ($\text{Corr}(\ell, a) = 1.00$), so tire wear and fuel/evolution are non-identifiable. What breaks that collinearity is **staggered pitting**: when drivers pit on different laps, tire age resets to $0$ while the race lap continues advancing. Across all 62 dry 2023–2025 races, pit resets drop the within-race correlation between lap number and tire age from $1.00$ to a median of $r = 0.436$ ($R^2 = 0.190$).

Fuel burn and track evolution, however, are **both** monotonic functions of race lap $\ell$ (with no reset mechanism). Without car-level fuel telemetry, public timing data can cleanly identify the **net race-lap pace slope** $\phi_r = \beta_{\text{fuel}, r} + \beta_{\text{evo}, r}$ separately from tire degradation, while fuel vs. track evolution can only be bounded through a physics sensitivity sweep rather than separated by likelihood alone.

---

## 2. Data Pipeline & Open Pirelli Dataset

### Telemetry source and filtering funnel

Lap, stint, pit, weather, and race-control data were collected from the unauthenticated [OpenF1 API](https://openf1.org) across four seasons (2023–2026), covering 93 completed Grands Prix (104,280 raw laps). Wet or mixed-weather races where any driver logged intermediate or wet tires are removed (8 in 2023–2025; 3 in 2026), leaving **62 dry training races** (2023–2025, 24 circuits) and **20 dry out-of-distribution test races** under the 2026 technical regulations (including the brand-new Madrid circuit).

| Filtering stage | Train (2023–2025) | 2026 OOD |
|---|---:|---:|
| Completed Grands Prix (dry retained) | 70 (62 dry) | 23 (20 dry) |
| Raw laps | 77,373 | 26,907 |
| After wet-race removal | 68,508 | 23,113 |
| Valid slick compound (`SOFT`, `MEDIUM`, `HARD`) | 68,282 | 23,022 |
| Drop Lap 1, pit-in, and pit-out laps | 63,180 | 21,104 |
| Drop SC, VSC, red-flag, and yellow-sector laps | 58,991 | 19,886 |
| Drop deleted laps & missing sectors | 58,076 | 19,465 |
| Drop $> 107\%$ of driver-race median outliers | 57,940 | 18,764 |
| **Clean air, gap ahead $> 1.5\text{ s}$ (primary)** | **38,334** | **12,913** |
| Sensitivity: gap ahead $> 1.0\text{ s}$ / $> 2.0\text{ s}$ | 44,711 / 33,024 | 14,787 / 11,529 |

Three traffic thresholds ($> 1.0\text{ s}$, $> 1.5\text{ s}$, $> 2.0\text{ s}$) are evaluated in Stage 1 to verify that clean-air filtering does not bias degradation slopes; $> 1.5\text{ s}$ balances removing DRS dirty-air effects against retaining statistical power across 2,730 clean stints (385 Soft, 1,112 Medium, 1,233 Hard).

### Verified Pirelli compound allocations and circuit ratings

Every event's relative compounds (`SOFT`, `MEDIUM`, `HARD`) map to Pirelli's physical `C1`–`C6` lineup (`data/pirelli_nominations_2023_2026.csv`, 94 events), including non-consecutive 2025–2026 step-skips (such as Belgium, Austin, and Mexico City where Pirelli skipped a compound step between Hard and Medium). Each of the 24 training circuits is joined with Pirelli's published 1–5 track characteristics (`TyreStress`, `AsphaltAbrasion`, `AsphaltGrip`, `TrackEvolution`, and `CombinedSeverity = TyreStress + AsphaltAbrasion` in `data/pirelli_circuit_ratings.csv`) and empirical green-flag pit-lane loss (`data/pit_loss_by_circuit.csv`, 1,437 green-flag stops, overall median $22.42\text{ s}$).

---

## 3. Model Architecture

### Structural lap-time decomposition

Let $y_{i,r,\ell}$ be the clean-air lap time (centered by each race's median lap time) for driver $i$ in race $r$ at circuit $k(r)$ on lap $\ell$, running tire compound $c$ at tire age $a_{i,r,\ell}$:

$$
y_{i,r,\ell} = b_{i,r} + \phi_r (\ell - \bar{\ell}_r) + \alpha_c + \beta_T \Delta T^{\text{within}}_{r,\ell} + g_{c,k,r}(a_{i,r,\ell}) + \varepsilon_{i,r,\ell}
$$

- $b_{i,r} \sim \mathcal{N}(\mu_r, \sigma_b^2)$ absorbs each driver-car-weekend baseline pace.
- $\phi_r \sim \mathcal{N}(\bar{\phi}, \sigma_\phi^2)$ captures the race-specific net fuel burn + track evolution rate.
- $\alpha_c$ (with $\alpha_{\text{HARD}} = 0$) captures the fresh-tire grip offset of Soft and Medium relative to Hard.
- $\beta_T \Delta T^{\text{within}}_{r,\ell}$ adjusts for within-race track temperature drift (per $+10^\circ\text{C}$).

### Primary model: `B1-nested-t`

In our primary hierarchical Bayesian model (`src/f1_deg/bayesian.py`), degradation is linear in tire age with a **nested circuit-and-race slope hierarchy** and a **heavy-tailed Student-$t$ likelihood**:

$$
s_{c,r} \sim \mathcal{N}\!\left(\theta_c + \gamma_c \Delta T^{\text{race}}_r + u_{c, k(r)},\; \tau_{\text{race}, c}^2\right), \qquad u_{c, \cdot} \sim \text{ZeroSumNormal}(0, \tau_c^2)
$$

$$
y_{i,r,\ell} \sim \text{Student-}t\!\left(\nu,\; \mu_{i,r,\ell},\; \sigma_\varepsilon\right)
$$

Two parameterization choices keep NUTS (`pymc` 6 + `nutpie`) fast and divergence-free across 38,334 observations:
1. **Non-centered circuit shifts** ($u_{c,k} = \tau_c z_{c,k}$) because each circuit has only 2–3 races in 2023–2025, avoiding a variance funnel on Soft where $\tau_c < \tau_{\text{race}}$.
2. **Hybrid compound-race slopes $s_{c,r}$**: centered for observed `(compound, race)` cells with $\ge 20$ clean laps (median 251 laps) to eliminate the $u_{c,k} + v_{c,r}$ likelihood ridge, and non-centered for the 16 sparse cells with $< 20$ laps.

Sampling 4 chains (1,000 tune + 800 draws) finishes in **66.8 s** with $\max \hat{R} = 1.015$, zero divergences, and bulk ESS up to 3,915 on $\theta_c$.

### Model ablation ladder (PSIS-LOO)

We compare eight PyMC models on identical clean-lap data (`n = 38,334`):

| Model | Degradation curve | Likelihood | $\text{ELPD}_{\text{LOO}}$ | $\Delta\text{ELPD}$ vs. `B1` | $p_{\text{LOO}}$ | Pareto $k > 0.7$ |
|---|---|---|---:|---:|---:|---:|
| **`B1-nested-t` (primary)** | **Linear + circuit $u_{ck}$ + race $s_{cr}$** | **Student-$t$** | **$-24,619.1$** | **$+9,667.6$** | $1,817.3$ | 17 |
| `B1-t` | Linear + circuit $u_{ck}$ | Student-$t$ | $-25,899.6$ | $+8,387.2$ | $1,675.0$ | 2 |
| `B5` (P-spline) | Orthonormal cubic B-spline | Normal | $-34,177.7$ | $+109.0$ | $1,425.4$ | 30 |
| `B6` (GP) | Orthogonalized Matérn-5/2 GP over age 0–45 | Normal | $-34,212.1$ | $+74.6$ | $1,423.3$ | 26 |
| `B3` (Cliff) | Smooth softplus piecewise hinge | Normal | $-34,230.5$ | $+56.2$ | $1,406.1$ | 23 |
| `B4` (Quadratic) | Linear + quadratic age | Normal | $-34,243.5$ | $+43.2$ | $1,404.0$ | 19 |
| `B1` (Normal) | Linear + circuit $u_{ck}$ | Normal | $-34,286.7$ | $0.0$ | $1,400.9$ | 18 |
| `B2` (Season-C) | Linear on season-specific `2023_C1..2025_C6` | Normal | $-34,514.0$ | $-227.2$ | $1,401.3$ | 32 |

All eight models sample with zero HMC divergences in PyMC 6.4 (`nutpie`), with $\max\hat{R} \le 1.02$ across the five core parametric models (`B1-nested-t`, `B1-t`, `B1`, `B3`, `B4`) and $1.04$–$1.05$ on the three higher-dimensional companion checks (`B2`, `B5`, `B6`). Nonlinear age curves (`B3`–`B6`) gain $+43$ to $+109$ LOO points, whereas switching to a Student-$t$ likelihood ($+8,387$) and adding nested race-weekend slope variance ($+1,280$) deliver nearly two orders of magnitude more fit improvement. In-sample 90% posterior predictive coverage moves from $93.2\%$ (Normal `B1`, residual kurtosis $11.58$) to **$90.1\%$** (`B1-nested-t`, $\nu = 2.12, \sigma_\varepsilon = 0.270\text{ s}$, MAE $0.349\text{ s}$ vs. $0.374\text{ s}$).

---

## 4. Empirical Findings

### Compound degradation & Pirelli track-matching inversion

Under `B1-nested-t`, global relative compound slopes strictly follow physics ($P(\theta_S > \theta_M > \theta_H) = 0.997$):

| Compound | Degradation slope $\theta_c$ (s/lap) | 95% CrI | Temp effect $\gamma_c$ per $+10^\circ\text{C}$ ($P>0$) | Circuit SD $\tau_c$ | Weekend SD $\tau_{\text{race}, c}$ | Fresh offset $\alpha_c$ (s) |
|---|---:|---|---:|---:|---:|---:|
| **Soft** | $+0.0894$ | $[+0.0734, +0.1059]$ | $-0.0148$ ($0.060$) | $0.0178$ | $0.0452$ | $-0.295$ |
| **Medium** | $+0.0612$ | $[+0.0553, +0.0672]$ | $+0.0042$ ($0.802$) | $0.0258$ | $0.0226$ | $-0.118$ |
| **Hard** | $+0.0491$ | $[+0.0437, +0.0545]$ | $+0.0060$ ($0.907$) | $0.0221$ | $0.0201$ | $0.000$ (ref) |

Three subtleties stand out:

1. **Weekend volatility vs. persistent track hardness.** For Medium and Hard tires, persistent circuit differences ($\tau_c \approx 0.022$–$0.026$) and race-to-race weekend drift ($\tau_{\text{race}} \approx 0.020$–$0.023$) split variance roughly 50/50. For Soft tires, weekend-to-weekend volatility ($\tau_{\text{race}} = 0.0452$) is 2.5× larger than the persistent circuit effect ($\tau_c = 0.0178$), reflecting how sensitive Soft tires are to race-day graining, setup, and management.
2. **Track-matching inversion on C1–C5.** Unpooled regressions on physical `C1`–`C5` labels look inverted because Pirelli brings `C1`/`C2` to high-energy or abrasive circuits (Bahrain, Spain, Japan, Great Britain, Qatar) and `C4`/`C5` to low-wear street tracks (Monaco, Vegas, Jeddah). Once circuit random effects are included (`B2`), monotonic ordering returns in 2024 (`C1..C5`: $+0.0349, +0.0415, +0.0589, +0.0656, +0.0666$ s/lap) and near-monotonic ordering returns in 2025 (`C1..C5`: $+0.0231, +0.0361, +0.0532, +0.0517, +0.0546$ s/lap, with `C4` slightly below `C3`, and every `C1`–`C5` compound $0.005$ to $0.014$ s/lap lower than in 2024), while the 2025-only ultra-soft `C6` degrades at $+0.2309$ s/lap on 18 clean laps.
3. **Temperature pseudoreplication.** In `B1` (no race-level slope variance), Medium and Hard temperature effects appear hyper-precise ($\gamma_M = +0.0077, \gamma_H = +0.0079$, $P>0 = 1.000$) because 38,334 laps are treated as independent observations of 62 race-mean temperatures. Once `B1-nested-t` adds $\tau_{\text{race}}$, the signs remain consistent (warmer tracks accelerate Medium/Hard wear at $+0.0042/+0.0060$ s/lap per $+10^\circ\text{C}$, $P>0 = 0.80/0.91$, while cooler tracks likely drive Soft graining at $-0.0148$, $P<0 = 0.94$), and the posterior intervals widen to reflect the 62-race effective sample size.

<p align="center">
  <img src="docs/images/fig2_posteriors_h1_h2.png" alt="Season C-compound slopes and track temperature effects" width="840"/>
</p>

### Nonlinearity and strategic right-censoring (no observable cliff)

All four nonlinear models (`B3` piecewise hinge, `B4` quadratic, `B5` P-spline, `B6` GP) agree on the same shape: rather than accelerating upward into a late-stint "cliff," observed average degradation **flattens slightly** after ~12–20 laps ($\delta_{\text{Medium}} = -0.0249$ s/lap, $P(\delta > 0) = 0.000$; $\delta_{\text{Hard}} = -0.0101$ s/lap, $P(\delta > 0) = 0.000$).

<p align="center">
  <img src="docs/images/fig1_degradation_curves.png" alt="Linear vs nonlinear Bayesian degradation curves and stint support" width="840"/>
</p>

Flattening at high tire age likely reflects **informative right-censoring (survivorship bias)** rather than the absence of physical cliffs: race engineers pit cars *before* catastrophic thermal failure occurs, so the minority of stints surviving past 25–30 laps disproportionately belong to low-wear setups, cooler conditions, and conservative tire management.

### Fuel burn vs. track evolution sensitivity

Across the 62 dry races, the median estimated net race-lap pace slope is $\hat{\phi}_r = -0.0542$ s/lap (getting faster by roughly $3.1\text{ s}$ across a 57-lap race after removing tire wear). Sweeping assumed fuel sensitivity across the motorsport literature range ($0.020$–$0.045$ s/kg for a $110\text{ kg}$ race burn) shows that at the TUM benchmark median ($0.031$ s/kg), permanent circuits have near-zero net race-day evolution ($+0.24\text{ s}$), whereas street circuits still gain $-0.67\text{ s}$ over race distance (about $0.9\text{ s}$ more evolution than permanent tracks at every fuel sensitivity value).

<p align="center">
  <img src="docs/images/fig4_fuel_and_diagnostics.png" alt="Fuel vs track evolution sensitivity grid and B1-nested-t residuals" width="840"/>
</p>

### Circuit hierarchy vs. Pirelli 1–5 ratings

Clustering the 24 circuits on their posterior shifts $(u_{\text{SOFT}, k}, u_{\text{MEDIUM}, k}, u_{\text{HARD}, k})$ selects $K = 2$ (K-means silhouette $0.477$), isolating a 4-track high-degradation tier (**Bahrain, Japan, Belgium, China**) from the remaining 20 circuits.

| Pirelli rating (1–5) | Spearman $\rho$ vs. mean $u_k$ ($p$-value) | Spearman $\rho$ vs. Medium $u_{M,k}$ ($p$-value) |
|---|---:|---:|
| **Asphalt Abrasion** | **$+0.628$ ($0.0010$)** | **$+0.592$ ($0.0023$)** |
| **Combined Severity** (Stress + Abrasion) | **$+0.544$ ($0.0060$)** | **$+0.484$ ($0.0166$)** |
| Track Evolution | $-0.441$ ($0.0310$) | $-0.359$ ($0.0849$) |
| Tyre Stress | $+0.314$ ($0.1345$) | $+0.271$ ($0.2006$) |
| Asphalt Grip | $+0.064$ ($0.7669$) | $+0.099$ ($0.6468$) |

Asphalt Abrasion is the strongest physical correlate of realized per-lap degradation, whereas Tyre Stress alone correlates weakly, likely because Pirelli already neutralizes high-energy circuits (Great Britain, Qatar, Spain) by nominating harder `C1`–`C3` allocations.

<p align="center">
  <img src="docs/images/fig3_circuit_effects_h4.png" alt="Circuit random effects and comparison to Pirelli severity ratings" width="840"/>
</p>

---

## 5. Out-of-Sample Evaluation & Online Student-*t* IRLS Filter

### Forecasting protocol

For every held-out race, each model observes all clean laps from earlier stints (Stints $1\dots S-1$) and forecasts every driver's clean **final stint** (Stint $S$) without peeking at final-stint lap times.

For `B1-nested-t`, we update an online race state vector $w = [b_0, \dots, b_{D-1}, \phi_{r^*}, v_{S, r^*}, v_{M, r^*}, v_{H, r^*}]^\top$ using a 5-step **Student-$t$ scale-mixture IRLS Laplace approximation** (`online_student_t_irls` in `src/f1_deg/evaluate.py`):

$$
\lambda_j = \frac{\nu + 1}{\nu + \left(r_j / \sigma_\varepsilon\right)^2}, \qquad
\Sigma_w = \left(P_0 + Z_{\text{ctx}}^\top \Lambda Z_{\text{ctx}}\right)^{-1}, \qquad
\hat{w} = \Sigma_w \left(P_0 m_0 + Z_{\text{ctx}}^\top \Lambda \tilde{y}_{\text{ctx}}\right)
$$

This solves two failure modes of the Gaussian baseline (`B1`):
1. Outlier laps in Stint 1 (unflagged lockups, local lifts, Monaco/Spa traffic anomalies) receive tiny IRLS weights $\lambda_j \ll 1$ instead of skewing $\hat{\phi}_{r^*}$.
2. Race-weekend degradation shifts $v_{c, r^*}$ (and, for unseen circuits like Madrid 2026, the total shift $u_{c,k^*} + v_{c,r^*} \sim \mathcal{N}(0, \tau_c^2 + \tau_{\text{race}, c}^2)$) update directly from Stint 1–2 laps while retaining full prior uncertainty on compounds not yet run in that race.

### Benchmark results across all three test regimes

| Regime | Metric | Stint-Mean | Lap-Only | LMM | LightGBM | Bayes (`B1` Normal) | **Bayes (`B1-nested-t`)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **By-Race CV** | RMSE (s) | 1.630 | 1.190 | 1.031 | **0.801** | 0.995 | 0.946 |
| (61 races, 16,164 laps) | Median race RMSE (s) | 1.619 | 1.018 | 0.857 | **0.724** | 0.846 | 0.736 |
| | MAE (s) | 1.476 | 0.957 | 0.754 | **0.588** | 0.716 | 0.601 |
| | 90% PPI cov. (width) | — | — | — | — | 79.5% (2.23 s) | 78.3% (1.67 s) |
| **Unseen-Circuit CV** | RMSE (s) | 1.630 | 1.190 | 0.928 | **0.818** | 0.952 | 0.966 |
| (61 races, 16,164 laps) | Median race RMSE (s) | 1.619 | 1.018 | 0.776 | **0.727** | 0.789 | 0.747 |
| | MAE (s) | 1.476 | 0.957 | 0.660 | **0.603** | 0.673 | 0.620 |
| | 90% PPI cov. (width) | — | — | — | — | 91.2% (3.20 s) | 76.7% (1.67 s) |
| **2026 OOD (New Regs)** | RMSE (s) | 1.603 | 1.218 | 1.119 | 1.041 | 1.109 | **1.006** |
| (20 races, 4,755 laps) | Median race RMSE (s) | 1.598 | 1.187 | 1.072 | **1.002** | 1.062 | 1.019 |
| | MAE (s) | 1.431 | 0.981 | 0.770 | 0.674 | 0.767 | **0.636** |
| | 90% PPI cov. (width) | — | — | — | — | 77.3% (2.12 s) | 76.9% (1.67 s) |
| **Madrid 2026 (New Track)** | RMSE (s) | 2.357 | 1.296 | 1.461 | 1.701 | 1.562 | **1.165** |
| (1 race, 278 laps) | MAE (s) | 2.135 | 1.017 | 1.126 | 1.402 | 1.181 | **0.853** |

<p align="center">
  <img src="docs/images/fig5_predictive_eval.png" alt="Out-of-sample RMSE and 90% PPI coverage across test regimes" width="840"/>
</p>

Two takeaways from the benchmark:
- **Structural generalization helps under regime shift.** Inside the 2023–2025 regulation window, LightGBM and `B1-nested-t` are statistically tied on paired race-level tests (Wilcoxon `p = 0.31` by-race, `p = 0.33` unseen-circuit). On unseen-circuit CV, `B1-nested-t` improves MAE (`0.620 s` vs. `0.673 s` for `B1` and `0.660 s` for LMM) and median per-race RMSE, though overall RMSE (`0.966 s`) trails `B1` (`0.952 s`) and LMM (`0.928 s`) because of 2025 Monaco (`3.87 s` vs. `2.79 s`, where FIA's mandatory two-stop rule prompted tactical backing up). When 2026 introduces new aerodynamics and the new Madrid circuit, `B1-nested-t` achieves lower overall RMSE (`1.006 s` vs. `1.041 s`) and MAE (`0.636 s` vs. `0.674 s`) than LightGBM (though LightGBM keeps a narrow edge on median per-race RMSE, `1.002` vs. `1.019 s`, Wilcoxon `p = 0.76`) and reduces Madrid RMSE by **$-0.535\text{ s}$ ($-31.5\%$)**.
- **Why out-of-sample 90% PPI coverage sits near 77–78% despite 90.1% in-sample PPC coverage.** `B1-nested-t` narrows 90% predictive intervals by 25% compared to Normal `B1` ($1.67\text{ s}$ vs. $2.23\text{ s}$), but because each driver gets a single intercept $b_{i,r}$ across the entire race, any unmodeled **stint-to-stint pace shift** (engine mode changes, lift-and-coast fuel saving, fresh-set balance differences) shows up as extra variance when extrapolating from Stints 1–2 into Stint 3. Adding a stint-level random intercept $b_{i,r,s}$ is the natural next extension for calibrated final-stint intervals.

---

## 6. Posterior Pit-Strategy Simulator

Using 400 posterior draws from `B1-nested-t` (including fresh race-to-race drift $v_{c,r} \sim \mathcal{N}(0, \tau_{\text{race}, c}^2)$ and empirical green-flag pit-loss uncertainty), we optimize 1-stop (`M–H`, `S–H`, `S–M`) and 2-stop (`S–H–H`, `M–H–M`, `S–M–H`, `M–H–H`, `S–H–S`) race plans across all **41 dry 2024–2025 Grands Prix**:

- **Modal stop match:** $65.9\%$ point match against the field's actual modal stop count.
- **90% credible decision band:** **$85.4\%$** of races have their actual modal stop count inside the model's 90% decision interval.
- **Rank correlation:** Simulated $P(\text{2-stop faster})$ correlates with the actual share of finishers executing 2+ stops at Spearman $\rho = +0.479$ ($p = 0.00152$).

<p align="center">
  <img src="docs/images/fig6_strategy_simulator.png" alt="Simulated 1-stop vs 2-stop race time curves for four showcase races" width="840"/>
</p>

The showcase quartet captures both ends of the spectrum: high-abrasion Bahrain and Spain lean toward 2-stop strategies ($P(\text{2-stop}) = 60\%$ and $58\%$, both actually 2-stop races), while low-degradation Monza and Jeddah strongly favor 1-stop strategies ($P(\text{2-stop}) = 8\%$ and $0\%$, both actually 1-stop races).

---

## 7. Limitations & Future Work

1. **Stint-level pace shifts:** Adding a driver-stint random effect $b_{i,r,s} \sim \mathcal{N}(0, \sigma_{\text{stint}}^2)$ would account for mid-race mode/fuel-management changes and bring out-of-sample final-stint 90% PPI coverage closer to the nominal $90\%$ achieved in-sample.
2. **Track position, undercut, and Safety Car dynamics:** The pit-strategy simulator optimizes clean-air race time only; real race strategists also weigh dirty-air overtaking difficulty, undercut track position, and Safety Car probability.
3. **Right-censored cliffs:** Separating true physical late-stint cliffs from strategic pitting requires joint survival/stint-termination modeling (e.g., modeling pit-stop hazard jointly with lap time).
4. **Fuel-burn telemetry:** Public timing feeds do not publish per-lap fuel mass or battery deployment; fuel vs. track evolution remains identified up to the physics sensitivity grid.
