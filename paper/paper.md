---
title: "Separating Tire Degradation from Fuel Burn and Track Evolution in Formula 1 Racing"
author: "Adam Bloebaum"
date: "December 23, 2026"
lang: en-US
---

::: abstract
**Abstract.** A Formula 1 lap time mixes tire wear, fuel burn, track evolution, and driver pace into one number. I use public timing data from 62 dry Grands Prix in 2023 to 2025 (38,334 clean-air laps) to separate tire degradation from the combined race-lap trend, relying on the fact that a pit stop resets tire age while race lap keeps counting. Fuel burn and track evolution cannot be separated from lap times alone, so I estimate their sum and bound the split with a fuel-sensitivity grid. A hierarchical Bayesian model with circuit and race-weekend slope layers and a Student-$t$ likelihood recovers the expected Soft > Medium > Hard ordering (0.089, 0.061, and 0.049 s per lap; posterior probability 0.997), largely restores the ordering of Pirelli's numbered compounds in 2024 and 2025 once circuits are controlled (2023 is less clear), and shows that track-temperature effects are much less certain than a lap-level model suggests. Race data show no late-stint cliff: curves flatten because teams pit before tires fail. Circuit effects track Pirelli's asphalt abrasion rating (Spearman $\rho = 0.63$) more closely than its tyre stress rating. In final-stint forecasts restricted to information available at each driver's stop, a LightGBM benchmark has lower error than the Bayesian model in both cross-validations and on the 2026 season (RMSE 1.037 against 1.084 s per lap in 2026, where the difference is inconclusive), while the Bayesian model leads on the new Madrid circuit. Its nominal 90% intervals cover only 72 to 74% of held-out laps. A posterior pit-strategy simulator places the field's actual modal stop count inside its 90% decision band in 85.4% of 41 races.
:::

# 1. Introduction

A Formula 1 lap time during a Grand Prix sums several overlapping effects into a single number. As a race unfolds, the car burns fuel and gets lighter, the tires lose grip as they age, the track surface takes rubber and changes grip, and each driver-car pairing runs at its own baseline pace. Strategists care most about the tire degradation curve because it sets pit windows and separates one-stop races from two-stop races. Raw lap times hide that curve. A stint that slows by 0.05 s per lap could be a soft tire degrading at 0.11 s per lap while fuel burn masks 0.06 s per lap of the loss, or a hard tire losing 0.05 s per lap on a track that is not improving.

My goal is to estimate these effects separately with quantified uncertainty, compare degradation across compounds, circuits, and track temperatures, and test whether the fitted model forecasts unseen late-race stints accurately enough to guide pit strategy.

The main statistical problem is identifiability, which determines what observational race timing data can establish.

Within a single stint, tire age and race lap advance together one for one ($r = 1.000$), so a single stint cannot separate them. They become estimable only because tire age resets at pit stops while race lap keeps increasing, and because cars pit on different laps and sometimes start stints on used qualifying tires. Separating tire age from race lap therefore requires multi-stint races with strategic variety. Across the 62 dry races from 2023 to 2025, the median race has 95% of drivers completing two or more stints, 21.0% of stints start on used tires, and the median within-race correlation between tire age and race lap drops to $r = 0.436$ (variance inflation factor $\mathrm{VIF} \approx 1.24$).

Fuel burn and track evolution pose a stricter barrier. Both depend only on race lap and act on every car on track at once, so race lap times alone cannot distinguish them. I estimate their combined race-lap effect $\phi_r$ in the main likelihood, with no fuel constant fixed in advance, and run a secondary sensitivity grid using the 110 kg fuel limit over sensitivities from 0.020 to 0.045 s/kg. That grid spans the circuit parameters (0.017 to 0.045 s/kg, median 0.031 s/kg) documented in the Technical University of Munich race simulator (Heilmeier et al., 2018).

The shape of the degradation curve also needs testing. Race broadcasts often describe wear as roughly linear until a sharp drop-off called a cliff. In observational race data, however, teams usually pit before a tire falls off severely, creating right-censoring at high tire ages. Whether a cliff still appears in race timing must be tested against linear and smooth nonparametric alternatives.

I test four hypotheses. Hypotheses 1 and 2 are domain-validity and calibration checks: compound ordering and thermal sensitivity are widely expected in motorsport, so recovering them with concrete effect sizes after removing fuel burn and track evolution verifies that the decomposition behaves sensibly. Hypotheses 3 and 4 test open empirical questions where observational race data may depart from paddock expectations:

1. Degradation rate ranks soft > medium > hard after controlling for race lap and circuit effects, both under weekend-relative labels and under Pirelli's numbered rubber compounds within a season.
2. Higher track temperature increases tire degradation rate across compounds.
3. Softer compounds show a detectable upward nonlinear cliff at high tire age that harder compounds do not.
4. Circuit-level degradation varies substantially across venues, and latent circuit effects cluster in ways that match Pirelli's published 1 to 5 circuit ratings (asphalt abrasion, tyre stress, asphalt grip, and track evolution).

# 2. Data Source, Compound Mapping, and Cleaning

## 2.1 Data Acquisition and Schema

Lap, stint, pit-lane, weather, and race-control data come from the open, unauthenticated OpenF1 timing API (api.openf1.org), which publishes the official timing streams for every Grand Prix from 2023 through 2026. I had first planned to collect 2022 to 2026 laps with the FastF1 Python library (Schaefer et al.), but the underlying livetiming.formula1.com feed was placed behind account authentication during the project, and I did not try to work around that login gate.


Dropping 2022 keeps three full seasons under the identical ground-effect regulations (2023 to 2025: 70 races across 24 circuits) for training and cross-validation, while holding out the entire 2026 season under the new power-unit, aerodynamic, and narrower-tire regulations (23 races, including the new Madrid circuit) as an out-of-distribution test set. Checking OpenF1 against an earlier FastF1 collection of the 2023 to 2025 seasons shows exact agreement on total races (70 vs. 70) and dry races (62 vs. 62), and agreement within 1.6% on clean no-traffic laps at the 1.5 s threshold (38,334 vs. 38,949, with the small gap coming from an added 107% slow-lap outlier filter). Table 1 documents each OpenF1 field used in the analysis for readers unfamiliar with Formula 1 timing data.

: Table 1. OpenF1 timing, stint, pit, weather, race-control, and Pirelli external metadata fields used in the modeling pipeline.

| Endpoint | Field | Units / Type | Role in Modeling Pipeline |
| --- | --- | --- | --- |
| laps | lap_duration | Seconds (float) | Response variable y (lap time); filtered for missing and >107% outliers. |
| laps | lap_number, date_start | Integer, UTC | Race progress l; date_start + lap_duration yields consecutive gap to car ahead. |
| laps | is_pit_out_lap | Boolean | Excludes slow pit-exit laps; paired with pit endpoint to measure pit-lane loss. |
| laps | duration_sector_1/2/3 | Seconds (float) | Completeness check; laps missing sector timing splits are excluded. |
| stints | compound, stint_number | String, Integer | Relative compound (SOFT/MEDIUM/HARD) and stint index; identifies multi-stint drivers. |
| stints | tyre_age_at_start | Integer (laps) | Initial tire life (0 = fresh); yields zero-indexed tire age a = age0 + (l - l_start). |
| pit | lap_number, lane_duration | Integer, Seconds | Flags pit-in laps and validates empirical pit-stop time loss for strategy simulator. |
| weather | track_temperature, rainfall | Degrees C, Binary | Nearest-timestamp track temperature T; separates within-race and race-mean thermal effects. |
| race_control | category, flag, message | Text | Reconstructs SC/VSC/Red-Flag/Yellow windows and track-limits deleted laps. |
| Pirelli (ext.) | HardC, MediumC, SoftC | C1 to C6 | Maps relative weekend labels to actual season-specific Pirelli rubber compounds. |
| Pirelli (ext.) | Stress, Abrasion, Grip, Evo | Integer (1 to 5) | External circuit trait ratings used to validate Hypothesis 4 latent circuit clusters. |

## 2.2 Pirelli Compound Nominations and Season-to-Season Changes

Timing feeds label stints as SOFT, MEDIUM, or HARD, which are relative tags within a single race weekend rather than fixed rubber compounds. At each Grand Prix, Pirelli nominates three compounds from its numbered range (C1 hardest through C5 softest in 2023 and 2024; expanded to C6 in 2025; returned to C1 through C5 in 2026). The C3 rubber is therefore the soft tire at abrasive venues like Bahrain and Barcelona, the medium tire at intermediate tracks like Jeddah and Austin, and the hard tire at smooth street circuits like Monaco, Baku, and Las Vegas.

Pirelli also revises its rubber between seasons. In 2023 it introduced a new C1 between the previous C1 and C2. In 2025 it reworked C2 through C5 to reduce surface graining, debuted the ultra-soft C6 at Imola, Monaco, Canada, and Baku, and used non-consecutive skipped nominations at Belgium (C1-C3-C4), the United States (C1-C3-C4), and Mexico City (C2-C4-C5). Treating 2023 C3 and 2025 C3 as identical would mix construction changes into the circuit estimates.

I compiled and verified Pirelli's per-race nominations for all 94 scheduled events across 2023 to 2026 from Pirelli race previews and Formula 1 announcements, along with Pirelli's 1 to 5 circuit ratings (Tyre Stress, Asphalt Abrasion, Asphalt Grip, and Track Evolution) for all 24 training circuits. To test how compound definitions affect conclusions, I fit models under three labelings: weekend-relative (SOFT, MEDIUM, HARD), pooled numbered compounds (C1 through C6), and season-specific numbered compounds (2023_C1 through 2025_C6).

## 2.3 Clean-Lap Filtering Funnel and Stint Support

Raw timing data contain many laps that reflect race disruptions rather than tire-limited pace. I filtered observations in sequence:

- Wet or mixed-condition races, defined as any race where a driver fitted INTERMEDIATE or WET tires (dropping 8 races in 2023 to 2025 and 3 in 2026). OpenF1's rainfall sensor occasionally triggers during light mist in dry slick races, so tire usage is a cleaner indicator.
- Non-slick laps, missing lap times or tire ages, Lap 1 (standing start), pit-in laps, and pit-out laps.
- Neutralized laps overlapping Safety Car, Virtual Safety Car, Red Flag, or track-wide yellow periods reconstructed from race-control timestamps.
- Track-limits deleted laps (parsed from race-control messages), laps missing sector splits, and slow outliers outside 90% to 107% of the race median green-flag lap time (removing spins, mechanical trouble, and severe lockups).
- Laps in traffic, defined as crossing the line within 1.5 s of the car ahead on the same lap (with P1 treated as clear air). Because this filter removes more laps than any other step, I retain 1.0 s and 2.0 s flags for sensitivity checks.

Table 2 shows the exact row counts at each step for the 2023 to 2025 training set and the 2026 test set.

: Table 2. Sequential clean-lap filtering funnel for the 2023 to 2025 training/CV set and the 2026 out-of-distribution test set.

| Filtering Step | 2023-2025 Train/CV | % Retained | 2026 Holdout | % Retained |
| --- | --- | --- | --- | --- |
| Raw championship laps (all races) | 77,373 (70 races) | 100.0% | 26,907 (23 races) | 100.0% |
| Drop wet / mixed-condition races | 68,508 (62 races) | 88.5% | 23,113 (20 races) | 85.9% |
| Valid dry slick compound & timing | 68,282 | 88.3% | 23,022 | 85.6% |
| Drop Lap 1, pit-in, and pit-out laps | 63,180 | 81.7% | 21,104 | 78.4% |
| Drop SC / VSC / Red Flag / Track Yellow | 58,991 | 76.2% | 19,886 | 73.9% |
| Drop deleted laps & missing sectors | 58,076 | 75.1% | 19,465 | 72.3% |
| Drop extreme outliers (<90% or >107% med.) | 57,940 | 74.9% | 18,764 | 69.7% |
| Clear air: gap > 1.5 s (primary sample) | 38,334 | 49.5% | 12,913 | 48.0% |
| Sensitivity cutoffs: > 1.0 s / > 2.0 s | 44,711 / 33,024 | 57.8% / 42.7% | 14,787 / 11,529 | 55.0% / 42.8% |

Three patterns in the cleaned sample directly shape the modeling choices. First, 2024 Monaco is a strategy anomaly: a Lap 1 red flag let nearly the entire grid satisfy the two-compound rule under stoppage and run 77 laps without pitting, leaving only 30% multi-stint drivers compared with 85% to 100% in every other dry race. Second, circuit-compound data are unbalanced: 8 of the 62 dry races used only two of the three nominated compounds, leaving 16 of 72 circuit-by-compound cells with fewer than 10 stints (including 2 empty cells), and 2025_C6 accumulated only 18 clean race laps all year. Third, stint survival falls quickly with tire age (Table 3): only 135 of 385 soft stints reach lap 20 and only 12 reach lap 30. High-age curve estimates therefore rest on a narrow slice of surviving stints.

: Table 3. Stint survival counts by relative compound across the 2023 to 2025 clean no-traffic sample (1.5 s cutoff).

| Compound | Clean Laps | Stints | Med / P90 Age | Age >= 10 | Age >= 15 | Age >= 20 | Age >= 25 | Age >= 30 | Age >= 35 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Soft | 3,580 | 385 | 16 / 26 | 326 | 232 | 135 | 56 | 12 | 3 |
| Medium | 13,399 | 1,112 | 19 / 32 | 1013 | 824 | 531 | 319 | 157 | 65 |
| Hard | 21,355 | 1,233 | 25 / 41 | 1165 | 1086 | 879 | 659 | 435 | 270 |

# 3. Methodology

## 3.1 Model Specification

Let $y_{irl}$ be the clean lap time in seconds for driver $i$ in race $r$ on lap $l$, running compound $c = c(i, r, l)$ at zero-indexed tire age $a_{irl} = \mathrm{TyreLife}_{irl} - 1$ on circuit $k = k(r)$. To keep race intercepts near zero for numerical stability in both mixed-model optimization and Hamiltonian Monte Carlo, I subtract each race's observed median clean lap time $m_r$ before fitting, setting $\tilde{y}_{irl} = y_{irl} - m_r$. This constant shift leaves all slopes, variance components, and log-likelihood differences unchanged. The base model is

$$\tilde{y}_{irl} = \mu_r + b_{ir} + \phi_r l_{c,rl} + g_{ckr}(a_{irl}) + \beta (T_{rl} - \overline{T}_r) + \varepsilon_{irl}$$

where $\mu_r$ is the race intercept, $b_{ir} \sim \mathcal{N}(0, \sigma_b^2)$ is the driver-and-car random effect in race $r$, $l_{c,rl} = l - L_r / 2$ is centered race lap (with total distance $L_r$), $\phi_r$ is the race-specific combined fuel-burn and track-evolution slope (seconds per lap), $T_{rl} - \overline{T}_r$ is the within-race track temperature deviation (scaled per 10 C), and $\varepsilon_{irl} \sim \mathcal{N}(0, \sigma_\varepsilon^2)$ is lap noise.

Inside $g_{ckr}(a)$, fresh-tire grip must be separated from wear rate. Softer compounds start faster when new ($a = 0$) before degrading more rapidly; omitting a baseline compound offset biases wear slopes whenever drivers switch compounds across stints. I therefore parameterize $g_{ckr}(a) = \alpha_c + \tilde{g}_{ckr}(a)$ with $\tilde{g}_{ckr}(0) = 0$ and reference constraint $\alpha_{\mathrm{HARD}} = 0$.

## 3.2 Modeling Assumptions, Simplifications, and Parameter Stability

Several simplifications make the problem tractable and define the scope of inference:

1. Linear race-lap trend: Combining fuel burn and track evolution into a single linear slope $\phi_r l_{c,rl}$ per race assumes roughly constant fuel consumption per lap and near-linear rubber deposition during green-flag laps. I test this assumption in Stage 1 by adding a quadratic race-progress term $(l / L_r - 0.5)^2$.
2. Strategy-diversity identifiability: Separating $\phi_r$ from tire-age slopes requires staggered pit stops and mixed tire starts. In an outlier race with few stops (2024 Monaco), unpooled race slopes can drift; hierarchical pooling $\phi_r \sim \mathcal{N}(\overline{\phi}, \sigma_\phi^2)$ stabilizes those estimates by borrowing strength across the 62-race sample.
3. Right-censoring and pace management: Teams pit before severe grip loss occurs, and drivers routinely manage pace to hit target stint lengths. Neither behavior is directly observable in lap times. Fitted curves therefore measure conditional lap-time progression among surviving stints rather than unconstrained mechanical tire wear.
4. Separating within-race and between-race temperature: Track temperature varies widely across venues (from 17.7 C at Las Vegas to 50.6 C at Mexico City) and across seasons at the same venue (for instance, 48.6 C at Hungary in 2023 vs. 32.0 C in 2025). Separating within-race deviations $(T_{rl} - \overline{T}_r)$ from centered race-mean temperature $T_r = (\overline{T}_r - \overline{T}) / 10$ lets the model identify $\gamma_c$ from both cross-circuit and within-circuit year-to-year temperature swings once circuit random effects $u_{ck}$ are present.
5. Heavy-tailed noise and race-to-race slope drift: Occasional lockups, blue flags, or energy-recovery laps create heavy-tailed residuals even after filtering, and track-surface or setup changes shift a circuit's degradation rate from one year to the next. Alongside the Gaussian circuit-level model (B1) and Student-$t$ check (B1-t), I fit a nested race-within-circuit Student-$t$ model (B1-nested-t) that explicitly separates persistent circuit differences ($\tau_c$) from weekend-to-weekend slope volatility ($\tau_{\mathrm{race},c}$) and protects inference against both outlier laps and race-level pseudoreplication.

## 3.3 Two-Stage Estimation and Degradation Curve Families

Stage 1 fits frequentist linear mixed-effects models by maximum likelihood (reml=False in statsmodels; Seabold and Perktold, 2010) with driver-race random intercepts $b_{ir}$ and per-race fixed intercepts and lap slopes. Centering lap times by race median and verifying Powell and L-BFGS convergence avoids zero-variance boundary failures before computing likelihood ratio tests (LRTs) for Hypotheses 1 through 4. Stage 1 compares four forms of $\tilde{g}_c(a)$: linear ($\theta_c a$), quadratic ($\theta_{1,c} a + \theta_{2,c} a^2$), piecewise linear with a profiled breakpoint $\kappa_c$ ($\theta_c a + \delta_c \max(0, a - \kappa_c)$), and a cubic B-spline basis anchored at zero.

Stage 2 fits hierarchical Bayesian models in PyMC 6.4 (Abril-Pla et al., 2023) using the compiled Rust NUTS sampler nutpie (4 chains, 1,000 to 1,500 tuning steps, 800 to 1,000 posterior draws per chain, seed 42). Starting from the Gaussian circuit-level baseline (B1), the degradation slope for compound $c$ in race $r$ at circuit $k = k(r)$ is

$$\theta_{ckr} = \theta_c + \gamma_c T_r + u_{ck},\text{ with }u_{ck} \sim \mathrm{ZeroSumNormal}(0, \tau_c^2)$$

where $\theta_c$ is compound $c$'s typical slope at mean track temperature (36.5 C), $\gamma_c$ is the slope change per +10 C of track temperature (Hypothesis 2), and $u_{ck}$ is a circuit-by-compound random effect constrained to sum to zero across the 24 circuits for each compound. Partial pooling shrinks sparse circuit-compound cells toward the compound mean, while $\tau_c$ measures persistent circuit heterogeneity (Hypothesis 4).

However, sharing a single $u_{ck}$ across all three seasons at circuit $k$ ignores year-to-year resurfacing and weekend setup volatility, and treats all ~600 laps within a race as independent replicates of that race's single track temperature (race-level pseudoreplication). I therefore introduce a primary nested Student-$t$ model (B1-nested-t) that places a race-within-circuit slope layer above the lap-level Student-$t$ likelihood:

$$s_{cr} \sim \mathcal{N}(\theta_c + \gamma_c T_r + u_{ck(r)}, \tau_{\mathrm{race},c}^2),\text{ with }\tilde{y}_{irl} \sim \mathrm{Student}\text{-}t(\nu, \mu_{irl}, \sigma_\varepsilon)$$

To prevent funnel geometry and additive ridges between $u_{ck}$ and $s_{cr}$, I use a hybrid parameterization: centered hierarchical parameters for data-rich groups ($b_{ir}^{\mathrm{tot}}$, $\phi_r$, and compound-race cells $s_{cr}$ with at least 20 clean laps, median 251 laps), and non-centered parameterizations for weakly informed levels ($u_{ck} = \tau_c z_{ck}$ across 2 to 3 races per circuit, and the 16 sparse $s_{cr}$ cells below 20 laps).

Across Stage 2, I sample eight specifications on identical clean-lap data:

- B1: Gaussian hierarchical linear baseline with circuit random slopes $u_{ck}$ (relative compounds).
- B1-t: Identical to B1 with a Student-$t$ likelihood ($\nu \sim \mathrm{Gamma}(2, 0.2)$) to isolate the gain from heavy-tailed errors.
- B1-nested-t (primary): Student-$t$ likelihood plus nested race-within-circuit slopes $s_{cr}$ with weekend volatility $\tau_{\mathrm{race},c}$.
- B2: Hierarchical linear model over all 16 season-specific Pirelli C-compounds (2023_C1 through 2025_C6) with a shared circuit random effect $u_k \sim \mathrm{ZeroSumNormal}(0, \tau_{\mathrm{circ}}^2)$ and temperature slope $\gamma$.
- B3: Hierarchical piecewise-linear cliff model using a smooth softplus hinge $\eta \ln(1 + \exp((a - \kappa_c)/\eta))$ with $\eta = 0.75$ laps so HMC gradients with respect to the continuous breakpoint $\kappa_c$ stay smooth.
- B4: Hierarchical quadratic model adding $q_c (a / 10)^2$ per compound.
- B5: Hierarchical Bayesian penalized B-spline (Eilers and Marx, 1996) using an SVD-orthonormalized nonlinear cubic B-spline basis orthogonal to linear tire age with compound-specific shrinkage $\tau_{\mathrm{sp},c}$.
- B6: Hierarchical Gaussian process model (Rasmussen and Williams, 2006) placing an eigen-truncated Matérn-5/2 kernel (lengthscale 10 laps, keeping >99.9% of kernel variance over integer ages 0 to 45, orthogonalized against linear tire age) on the nonlinear deviation around the linear trend.

Models are compared by Pareto-smoothed importance sampling leave-one-out cross-validation (PSIS-LOO; Vehtari et al., 2017). For Hypothesis 4, I standardize the 24-by-3 matrix of posterior mean circuit effects $\hat{u}_{ck}$, cluster circuits using K-means (choosing $K \in \{2, 3, 4\}$ by silhouette score and checking agreement with Ward hierarchical clustering), and test alignment with Pirelli's 1 to 5 circuit ratings using Spearman rank correlations and Kruskal-Wallis tests.

## 3.4 Forecast Evaluation and Strategy Simulator

I test predictive accuracy by forecasting each driver's final stint in three settings where the target race is never seen during training:

1. By-race cross-validation: five folds grouped by race across the 2023 to 2025 dry races.
2. Unseen-circuit cross-validation: five folds grouped by circuit, so every race at a held-out circuit is removed across all three seasons. On an unseen circuit $k^{\star}$, the hierarchical Bayesian model draws $u_{ck^{\star}} \sim \mathcal{N}(0, \tau_c^2)$ from the learned circuit prior.
3. 2026 holdout: models trained on all 2023 to 2025 dry races forecast the 20 dry 2026 races under the new technical regulations, including the new Madrid circuit.

Each driver gets a separate forecast made at the start of their final stint, including the pit-out lap. All six models see the same observations from across the field, and a lap counts only if it finished strictly before that driver's cutoff. A teammate or rival can contribute completed laps even if they pit later or never qualify for scoring.

The forecast history keeps lap timestamps from before the full-race outlier filter, because that filter uses the whole race. At each cutoff I remove laps affected by flags or deletions already announced by race control, recompute the 90% to 107% pace window from completed laps only, and require a gap of more than 1.5 s to the car ahead. Track temperature is the most recent reading at or before each observed lap's start. Temperatures are centered on the race history observed so far, and the last available value is carried forward over the forecast horizon. Training folds supply the reference temperature and a median race distance by circuit, with the overall training median for unseen tracks, so the forecast never uses the feed's eventual final lap number.

The forecast assumes the tire compound and starting tire age of the final stint are known. I project 100 laps from the stint start with a separate random stream per driver and session and score only the laps that later meet the clean-lap criteria. The scoring sample is defined retrospectively: dry races, the final-stint label, and at least three clean laps on each side of the stop. I also require three qualifying drivers per race, a known stint start, and at least three usable prior laps for the driver receiving a forecast. This evaluates pace conditional on a stop. It does not predict whether or when a driver will stop.

Both Bayesian models update on the race in progress inside every MCMC draw. For baseline B1 (Normal), conditional on training-fold draws of the global parameters and the laps available at the cutoff, the posterior over driver baselines and the lap slope $(b_{ir}, \phi_r)$ is closed-form Gaussian. For primary model B1-nested-t, I extend the online state vector to $w = [b_0, \ldots, b_{D-1}, \phi_{r^{\star}}, v_{S,r^{\star}}, v_{M,r^{\star}}, v_{H,r^{\star}}]^{\top}$, adding the three compound-specific race-weekend slope deviations with prior variance $\tau_{\mathrm{race},c}^2$ on seen circuits and $\tau_c^2 + \tau_{\mathrm{race},c}^2$ on unseen circuits such as Madrid. I then solve a 5-step Student-$t$ scale-mixture iteratively reweighted least squares (IRLS) Laplace update with lap weights $\lambda_j = (\nu + 1) / (\nu + (r_j / \sigma_\varepsilon)^2)$. This downweights anomalous laps while learning the current weekend's degradation shift from the laps completed so far, and it retains full prior uncertainty on compounds not yet run in that race. The result is a Rao-Blackwellized posterior mean prediction with Laplace-approximated Student-$t$ 90% posterior predictive intervals (PPIs).

I compare against four benchmarks: stint-mean pace (each driver's mean clean lap time before the cutoff), a race-lap-only linear trend fitted to the available laps with no tire terms, Stage 1 mixed-effects parameters with ridge-stabilized online race updates, and LightGBM gradient boosting (Ke et al., 2017) trained on driver-demeaned pace residuals using the same race, circuit, compound, tire-age, and temperature features, anchored to each driver's observed pace. Models are compared on pooled and per-race RMSE and MAE, paired per-race Wilcoxon signed-rank and $t$-tests, and empirical 90% PPI coverage.

An earlier version of this evaluation pooled every driver's earlier stints, including laps completed after the forecast driver's stop, and used track temperature observed across the whole race. Those scores describe reconstruction with later information. They are kept in the repository as a separate retrospective result and compared with the forecasts in Section 4.4.

To evaluate real-world applicability, I built a posterior pit-strategy simulator across all 41 dry 2024 to 2025 races using B1-nested-t posterior draws (including fresh weekend slope drift $v_{cr} \sim \mathcal{N}(0, \tau_{\mathrm{race},c}^2)$ for ex-ante pre-race planning). Empirical pit-lane time loss is measured from green-flag stops in OpenF1 as $(t_{\mathrm{in}} + t_{\mathrm{out}}) - 2 t_{\mathrm{clean}}$ across 1,437 stops (median 22.42 s, ranging from 20.3 s at Miami to 28.1 s at Singapore). For each race of length $L$, I simulate legal one-stop (M-H, S-H, S-M) and two-stop (S-H-H, M-H-M, S-M-H, M-H-H, S-H-S) plans obeying FIA's two-compound rule across pit-lap grids over 400 posterior draws, summing lap times plus pit losses to estimate the posterior probability that a two-stop beats a one-stop, and compare those calls against actual team strategies.

# 4. Evaluation and Final Results

## 4.1 Stage 1 Mixed Models, Sensitivity Checks, and Compound Labeling

Stage 1 maximum-likelihood mixed models converge across every specification ($\sigma_b \approx 0.63$ to $0.66$ s, $\sigma_\varepsilon \approx 0.58$ to $0.70$ s). Adding tire degradation to a race-lap-only null model cuts AIC by more than 11,000 points and lowers residual standard deviation from 0.700 s to 0.604 s. All four omnibus LRTs reject their nulls: compound-specific vs. shared linear slopes (H1: $\chi^2$ = 158.44, df = 2, $p = 3.94 \times 10^{-35}$), temperature interactions (H2: $\chi^2$ = 111.14, df = 3, $p = 6.23 \times 10^{-24}$), piecewise breakpoints (H3: $\chi^2$ = 518.08, df = 6, $p = 1.07 \times 10^{-108}$, capturing nonlinearity in the flattening direction rather than an upward cliff), and circuit-by-compound heterogeneity (H4: $\chi^2$ = 3,023.1, df = 64, $p < 10^{-300}$). Adding a quadratic race-progress term $(l / L_r - 0.5)^2$ yields a small coefficient (+0.231 $\pm$ 0.059 s, LRT $\chi^2$ = 15.20, roughly 0.06 s between race start and midpoint), confirming that a linear race-lap trend captures almost all of the shared lap progression.

The sensitivity and labeling checks in Stage 1 establish three facts before moving to Stage 2. First, varying the traffic cutoff across 1.0 s (n = 44,711), 1.5 s (n = 38,334), and 2.0 s (n = 33,024) tightens residual standard deviation steadily (0.6178 s, 0.6032 s, 0.5987 s) while leaving degradation slopes stable (Soft: +0.0760, +0.0767, +0.0764; Medium: +0.0475, +0.0486, +0.0501; Hard: +0.0470, +0.0474, +0.0474 s/lap). Results are not sensitive to the traffic threshold.

Second, replacing relative labels with season-specific C-compounds lowers Stage 1 AIC by 466 points (BIC by 244), confirming that year-to-year compound changes matter. However, in a pooled C1 to C6 model with no circuit random effects, C1 appears to degrade faster (+0.0643 s/lap) than C5 (+0.0395 s/lap). Pirelli's track-matching causes this inversion: C1 is nominated only at high-energy or abrasive circuits (Bahrain, Spain, Japan, Great Britain, Qatar), while C5 runs mostly on smooth street circuits.

Third, without circuit random effects, Stage 1 estimates flat temperature interactions on Medium (+0.0002 s/lap per +10 C, $p = 0.77$) and Hard (+0.0001, $p = 0.86$) and a negative slope on Soft (-0.0131). Several cool races (Bahrain 2024 at 23.7 C, Japan 2025 at 20.5 C, Las Vegas at 18 C) coincide with abrasive asphalt or cold-track graining, creating Simpson's paradox across venues. Stage 2 resolves both confounders.

## 4.2 Stage 2 Hierarchical Bayesian Models and Hypothesis Tests

All eight PyMC models sampled with zero HMC divergences. The five core parametric models (B1-nested-t, B1-t, B1, B3, and B4) converged with $\max \hat{R} \le 1.02$; primary model B1-nested-t achieved $\max \hat{R} = 1.015$ (minimum bulk ESS 232, tail ESS 231) in 66.8 s, and baseline B1 achieved $\max \hat{R} = 1.010$ (bulk ESS 399) in 30.5 s. The three higher-dimensional companion models (B2, B5, and B6) showed slightly slower mixing ($\max \hat{R} = 1.04$ to $1.05$, 0 divergences) on their hierarchical shrinkage scales. Table 4 summarizes PSIS-LOO across all eight Bayesian specifications.

: Table 4. PSIS-LOO model comparison and MCMC convergence diagnostics across all eight Stage 2 Bayesian models (sorted by ELPD-LOO).

| Bayesian Model | ELPD-LOO | Delta vs. B1 | SE | p_LOO | k > 0.7 | Max R-hat | Div. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1-nested-t: Nested race slope + Student-t (primary) | -24,619.1 | +9,667.6 | 236.6 | 1,817.3 | 17 | 1.02 | 0 |
| B1-t: Linear + Student-t likelihood (relative) | -25,899.6 | +8,387.2 | 233.0 | 1,675.0 | 2 | 1.01 | 0 |
| B5: Linear + Penalized B-spline (Normal) | -34,177.7 | +109.0 | 365.1 | 1,425.4 | 30 | 1.04 | 0 |
| B6: Linear + Matérn-5/2 GP residual (Normal) | -34,212.1 | +74.6 | 365.9 | 1,423.3 | 26 | 1.05 | 0 |
| B3: Piecewise-linear softplus cliff (Normal) | -34,230.5 | +56.2 | 365.7 | 1,406.1 | 23 | 1.02 | 0 |
| B4: Quadratic degradation (Normal) | -34,243.5 | +43.2 | 364.9 | 1,404.0 | 19 | 1.02 | 0 |
| B1: Linear hierarchical baseline (Normal) | -34,286.7 | +0.0 | 363.8 | 1,400.9 | 18 | 1.01 | 0 |
| B2: Linear on 16 season-C compounds (Normal) | -34,514.0 | -227.2 | 360.9 | 1,401.3 | 32 | 1.04 | 0 |

The ablation ladder in Table 4 shows which modeling choices account for the largest fit gains. Among Gaussian curve families, the penalized B-spline (B5) and Matérn-5/2 GP (B6) beat linear B1 by +109 and +75 ELPD points, ahead of piecewise linear (+56) and quadratic (+43). By contrast, switching to a Student-$t$ likelihood (B1-t) raises PSIS-LOO by +8,387 ELPD points, and adding the nested race-within-circuit degradation slope (B1-nested-t) adds another +1,280 ELPD points (+9,668 total over B1). Under B1-nested-t, posterior degrees of freedom is $\nu = 2.12$ (95% CI [2.06, 2.18]) and scale tightens to $\sigma_\varepsilon = 0.270$ s, bringing in-sample 90% posterior predictive coverage to 90.1% (vs. 93.2% for Gaussian B1, residual kurtosis 11.58) and cutting in-sample MAE from 0.3744 s to 0.3494 s. Table 5 reports posterior summaries across B1-nested-t, B1, and B3.

: Table 5. Posterior degradation slopes (B1-nested-t and B1), track-temperature interactions, circuit and race-weekend slope SDs, and piecewise post-breakpoint shifts (B3) by relative compound.

| Compound | Nested-t Slope θ (95% CI) | B1 Slope θ (95% CI) | Temp γ / +10 C | Circuit / Race SD (τ) | B3 Shift δ (κ) |
| --- | --- | --- | --- | --- | --- |
| Soft | +0.0894 [+0.0734, +0.1059] | +0.0921 [+0.0829, +0.1017] | -0.0148 (P>0=0.060) | 0.0178 / 0.0452 | -0.0094 at 16.5 laps |
| Medium | +0.0612 [+0.0553, +0.0672] | +0.0580 [+0.0562, +0.0598] | +0.0042 (P>0=0.802) | 0.0258 / 0.0226 | -0.0249 at 11.6 laps |
| Hard | +0.0491 [+0.0437, +0.0545] | +0.0498 [+0.0483, +0.0513] | +0.0060 (P>0=0.907) | 0.0221 / 0.0201 | -0.0101 at 21.2 laps |

### Hypothesis 1: Compound Degradation Ranking

Primary model B1-nested-t supports Hypothesis 1. At mean track temperature (36.5 C), posterior mean slopes rank Soft (+0.0894 s/lap) > Medium (+0.0612 s/lap) > Hard (+0.0491 s/lap), with full 95% intervals in Table 5. Both pairwise contrasts exclude zero: Soft minus Medium is +0.0282 s/lap (95% CI [+0.0112, +0.0454]) and Medium minus Hard is +0.0121 s/lap ([+0.0038, +0.0203]), giving $P(\theta_S > \theta_M > \theta_H) = 0.997$ (vs. 1.000 in B1). Fresh-tire intercept offsets also match domain expectations: fresh Softs start 0.29 s quicker than Hards, and fresh Mediums start 0.12 s quicker than Hards.

Decomposing slope variance into persistent circuit SD ($\tau_c$) versus weekend-to-weekend race drift ($\tau_{\mathrm{race},c}$) gives different pictures for the three compounds (Table 5). On Medium and Hard tires, persistent circuit differences ($\tau_c = 0.0258$ and $0.0221$ s/lap) and race-weekend volatility ($\tau_{\mathrm{race}} = 0.0226$ and $0.0201$ s/lap) contribute roughly equally. On Soft tires, weekend-to-weekend volatility ($\tau_{\mathrm{race}} = 0.0452$ s/lap) is 2.5 times larger than the persistent circuit effect ($\tau_c = 0.0178$ s/lap), consistent with Soft stints depending heavily on race-day graining, setup, and management.

Model B2 (Figure 1a) addresses season-to-season compound revisions. Once circuit random effects $u_k$ ($\tau_{\mathrm{circ}} = 0.0322$ s/lap) are controlled, Pirelli's softness order reappears in full in 2024 and nearly so in 2025, but only in part in 2023. In 2024, slopes rise monotonically from C1 (+0.0349 s/lap) through C2 (+0.0415), C3 (+0.0589), C4 (+0.0656), and C5 (+0.0666). In 2025, ordering is near-monotonic across C1 to C5 (+0.0231, +0.0361, +0.0532, +0.0517, +0.0546, with C4 slightly below C3), and every C1 to C5 compound shifts 0.005 to 0.014 s/lap lower than in 2024, consistent with Pirelli's 2025 construction revisions and team tire-management gains. The 2025-only C6 degrades at +0.2309 s/lap (95% CI [+0.1704, +0.2957]) across its 18 clean race laps, consistent with Pirelli's decision to drop C6 for 2026. In 2023, C1 (+0.0509) and C2 (+0.0529) sit below C3 (+0.0662) and C4 (+0.0654), but C5 has the lowest estimate of the season at +0.0167. That estimate rests on 43 clean laps and its 95% CI ([-0.0217, +0.0522]) includes zero, so the 2023 data do not establish where C5 ranks.

### Hypothesis 2: Track Temperature Effect and Race-Level Pseudoreplication

Comparing B1 against B1-nested-t shows how omitting race-level slopes creates race-level pseudoreplication. Once circuit random effects remove between-venue confounding in B1, track temperature appears nearly certain on Medium and Hard ($\gamma_{\mathrm{medium}} = +0.0077$ and $\gamma_{\mathrm{hard}} = +0.0079$ s/lap per +10 C; both $P(\gamma > 0) = 1.000$). Because B1 omits $\tau_{\mathrm{race}}$, however, it treats all ~600 clean laps within a race as independent replicates of that race's single mean track temperature, understating the standard error on $\gamma_c$.

When B1-nested-t includes race-within-circuit random slopes $s_{cr}$ (Figure 1b, Table 5), the point signs stay the same while posterior uncertainty widens to reflect the 62-race effective sample size. Medium and Hard remain positive at +0.0042 and +0.0060 s/lap per +10 C ($P(\gamma > 0) = 0.802$ and $0.907$), with 95% intervals spanning zero. Soft moves in the opposite direction at -0.0148 s/lap ($P(\gamma < 0) = 0.940$), likely reflecting cold-track graining at cool venues such as Las Vegas, Bahrain 2024, and Japan 2025. Hypothesis 2 therefore receives directional support on Medium and Hard (90.7% of clean race laps) once race-level variance is accounted for, while Soft reverses sign across its shorter stints.

![Figure 1. (a) Posterior degradation slopes (90% thick, 95% thin credible intervals) for all 16 season-specific Pirelli C-compounds from Model B2, with vertical lines marking relative Soft (solid), Medium (dashed), and Hard (dotted) means from B1-nested-t. (b) Posterior track-temperature interaction $\gamma_c$ (seconds per lap per +10 C) from B1-nested-t after accounting for race-level slope variance.](../results/figures/fig2_posteriors_h1_h2.svg)

### Hypothesis 3: Nonlinear Cliff vs. Survivorship Flattening

Observational race data reject Hypothesis 3 (Figure 2). In piecewise model B3, post-breakpoint slope shifts $\delta_c$ are negative rather than positive: Medium flattens by -0.0249 s/lap past age 11.6 laps ($P(\delta > 0) = 0.000$), Hard flattens by -0.0101 s/lap past age 21.2 laps ($P(\delta > 0) = 0.000$), and Soft shows a small negative change of -0.0094 s/lap past age 16.5 laps (95% CI [-0.0294, +0.0106], $P(\delta > 0) = 0.180$). Both the penalized B-spline (B5) and Matérn-5/2 GP (B6) show the same mild concave curve: slightly steeper initial loss over laps 1 to 12 followed by gradual flattening beyond 15 to 20 laps.

Flattening at high tire age likely reflects strategic right-censoring and driver management rather than the absence of mechanical cliffs. As the lower panels of Figure 2 show, teams pit before severe drop-off happens. The stints that survive beyond 20 laps on Soft or 30 laps on Medium come disproportionately from benign conditions or managed-pace races, pulling the conditional average slope downward at high tire age.

![Figure 2. Cumulative degradation curves over tire age for Soft, Medium, and Hard compounds from Models B1-nested-t (linear), B3 (piecewise cliff), B5 (penalized B-spline with 90% credible band), and B6 (Matérn-5/2 GP). Lower panels show the number of stints reaching each tire age, illustrating right-censoring.](../results/figures/fig1_degradation_curves.svg)

### Hypothesis 4: Circuit Heterogeneity and Pirelli Track Ratings

Persistent circuit-to-circuit variation under B1-nested-t remains substantial across all three compounds ($\tau_{\mathrm{soft}} = 0.0178$, $\tau_{\mathrm{medium}} = 0.0258$, and $\tau_{\mathrm{hard}} = 0.0221$ s/lap), even after factoring out weekend-to-weekend drift $\tau_{\mathrm{race}}$. Figure 3a compares pooled posterior circuit shifts $\hat{u}_k$ against unpooled Stage 1 LMM deviations; partial pooling pulls noisy sparse circuits (Italy, Las Vegas, Canada, Azerbaijan, Great Britain) toward zero while keeping clear separation at data-rich extremes.

Separating weekend volatility clarifies the physical circuit hierarchy. K-means clustering on standardized posterior circuit vectors $(\hat{u}_{k,\mathrm{S}}, \hat{u}_{k,\mathrm{M}}, \hat{u}_{k,\mathrm{H}})$ selects $K = 2$ by silhouette score (0.477 for $K=2$ vs. 0.283 for $K=3$ and 0.338 for $K=4$; Ward linkage agrees at silhouette 0.477). The high-degradation cluster isolates four abrasive venues (Bahrain at $\hat{u} = +0.036$ s/lap, Japan at $+0.022$, Belgium at $+0.019$, and China at $+0.018$) with mean Pirelli Asphalt Abrasion 4.00/5 and Combined Severity 8.25/10, compared with 2.50/5 and 5.70/10 across the remaining 20 circuits (Kruskal-Wallis $p = 0.0118$ on Asphalt Abrasion and $p = 0.0145$ on Combined Severity).

The continuous posterior circuit shifts follow the same pattern when compared against Pirelli's individual 1 to 5 ratings (Figure 3b). Asphalt Abrasion correlates positively with latent degradation (Spearman $\rho = +0.628$, $p = 0.0010$ averaged across compounds; $\rho = +0.592$, $p = 0.0023$ on Medium), Combined Severity correlates significantly across all compounds ($\rho = +0.544$, $p = 0.0060$; $\rho = +0.484$ on Medium), and Track Evolution correlates negatively ($\rho = -0.441$, $p = 0.0310$, reflecting low-wear street circuits). By contrast, Tyre Stress alone ($\rho = +0.314$, $p = 0.1345$) and Asphalt Grip ($\rho = +0.064$) remain weak. Pirelli's compound selection likely explains why: at high-energy circuits such as Great Britain and Qatar (Tyre Stress 5/5), Pirelli brings its hardest C1-C2-C3 range and keeps relative-label wear in check, whereas rough tarmac (Bahrain 5/5, Japan 4/5) drives heavy wear even on hard rubber.

![Figure 3. (a) Posterior mean circuit degradation shifts $\hat{u}_k$ (90% CIs, shaded by K-means cluster) compared with unpooled Stage 1 LMM deviations (open circles), showing hierarchical shrinkage on sparse venues. (b) Posterior circuit effects against Pirelli Combined Severity (Tyre Stress + Asphalt Abrasion), with Spearman correlations.](../results/figures/fig3_circuit_effects_h4.svg)

## 4.3 Fuel Burn vs. Track Evolution Sensitivity and Residual Diagnostics

Across the 62 dry 2023 to 2025 races, the median estimated race-lap slope is $\hat{\phi}_r = -0.0542$ s/lap (IQR 0.0295 s/lap), or roughly 3.2 s of net pace gain over a 60-lap race. Table 6 and Figure 4a show implied track evolution across fuel sensitivities from 0.020 to 0.045 s/kg under a 110 kg fuel burn.

: Table 6. Sensitivity of implied track evolution to assumed fuel-mass sensitivity (110 kg race fuel burn) across the 62 dry 2023 to 2025 races.

| Fuel Sens. (s/kg) | Fuel Term (s/lap) | Implied Evo (s/lap) | All Races Total (s) | Street Total (s) | Permanent Total (s) | % Improving |
| --- | --- | --- | --- | --- | --- | --- |
| 0.020 | -0.0379 | -0.0164 | -1.05 | -1.88 | -0.97 | 90% |
| 0.025 | -0.0474 | -0.0080 | -0.50 | -1.33 | -0.42 | 79% |
| 0.030 | -0.0569 | +0.0009 | +0.05 | -0.78 | +0.13 | 44% |
| 0.031 | -0.0588 | +0.0028 | +0.16 | -0.67 | +0.24 | 34% |
| 0.035 | -0.0664 | +0.0104 | +0.60 | -0.23 | +0.68 | 23% |
| 0.040 | -0.0759 | +0.0193 | +1.15 | +0.32 | +1.23 | 10% |
| 0.045 | -0.0853 | +0.0275 | +1.70 | +0.87 | +1.78 | 3% |

At TUM's median sensitivity of 0.031 s/kg, fuel burn alone accounts for -0.0588 s/lap, implying essentially zero race-day track evolution on permanent tracks (+0.24 s over a full race) and -0.67 s of grip improvement on street circuits. Across every assumed fuel sensitivity, street circuits improve by about 0.91 s more over a race than permanent circuits, matching the rubbering-in of dusty temporary streets. If cars start below the 110 kg regulatory cap or sit closer to 0.025 s/kg, median implied full-race evolution moves to -0.50 s overall and -1.33 s on street circuits. Sensitivities above 0.040 s/kg imply tracks getting substantially slower during dry races (+1.15 to +1.70 s), which puts a practical upper ceiling on fuel sensitivity under a 110 kg burn.

Posterior predictive checks confirm the calibration gain from B1-nested-t: observed centered lap-time 5th/25th/50th/75th/95th quantiles (-1.74, -0.76, 0.00, 0.78, 1.92 s) closely match B1-nested-t posterior predictive quantiles (-1.91, -0.83, -0.03, 0.72, 1.76 s), with in-sample 90% coverage hitting 90.1% (vs. 93.2% under Gaussian B1) and MAE improving from 0.3744 s to 0.3494 s. Figure 4b plots binned B1-nested-t arithmetic mean residuals against tire age by compound: because the Student-$t$ likelihood anchors the location to the clean-lap mode rather than the outlier-pulled mean, positive slow-lap outliers pull the arithmetic mean slightly above zero (+0.04 to +0.14 s) while median residuals sit at zero across tire ages.

![Figure 4. (a) Implied full-race track evolution across assumed fuel sensitivities (0.020 to 0.045 s/kg, 110 kg burn), split by street and permanent circuits; dash-dot line marks TUM's 0.031 s/kg median. (b) Binned arithmetic mean residuals ($\pm 1.96$ SE) from Model B1-nested-t illustrating the right-skewed slow-lap tail that motivates Student-$t$ errors.](../results/figures/fig4_fuel_and_diagnostics.svg)

## 4.4 Final-Stint Forecasting and the 2026 Holdout

Table 7 and Figure 5 report final-stint forecasting accuracy under the protocol of Section 3.4: by-race cross-validation and unseen-circuit cross-validation (16,156 target laps across 61 races each), the held-out 2026 season (4,755 laps across 20 dry races), and a breakout for the new Madrid circuit (278 laps).

: Table 7. Final-stint forecast accuracy by evaluation setting. Pooled RMSE, median per-race RMSE, and MAE are in seconds per lap; coverage is the empirical coverage of nominal 90% intervals, with mean interval width in parentheses. The lowest error in each row is in bold.

| Setting | Metric | Stint mean | Lap only | LMM | LightGBM | Bayes B1 (Normal) | Bayes B1-nested-t |
|---|---|---:|---:|---:|---:|---:|---:|
| By-race CV | RMSE | 1.625 | 1.395 | 1.192 | **0.805** | 1.136 | 1.167 |
|  | Median race RMSE | 1.619 | 0.984 | 0.863 | **0.729** | 0.899 | 0.839 |
|  | MAE | 1.472 | 0.965 | 0.796 | **0.590** | 0.774 | 0.692 |
|  | 90% coverage (width) | -- | -- | -- | -- | 78.6% (2.26 s) | 74.3% (1.74 s) |
| Unseen-circuit CV | RMSE | 1.625 | 1.395 | 1.152 | **0.860** | 1.116 | 1.201 |
|  | Median race RMSE | 1.619 | 0.984 | 0.850 | **0.781** | 0.839 | 0.870 |
|  | MAE | 1.472 | 0.965 | 0.759 | **0.635** | 0.750 | 0.725 |
|  | 90% coverage (width) | -- | -- | -- | -- | 89.0% (3.24 s) | 71.8% (1.74 s) |
| 2026 holdout | RMSE | 1.609 | 1.241 | 1.244 | **1.037** | 1.217 | 1.084 |
|  | Median race RMSE | 1.598 | 1.156 | 1.093 | **0.968** | 1.076 | 1.026 |
|  | MAE | 1.439 | 0.954 | 0.864 | **0.683** | 0.853 | 0.721 |
|  | 90% coverage (width) | -- | -- | -- | -- | 73.2% (2.18 s) | 73.0% (1.71 s) |
| Madrid 2026 | RMSE | 2.357 | 1.490 | 1.901 | 1.718 | 1.975 | **1.253** |
|  | MAE | 2.135 | 1.119 | 1.557 | 1.412 | 1.603 | **0.897** |

LightGBM has the lowest pooled RMSE and MAE in all three settings. In by-race cross-validation its RMSE is 0.805 s against 1.167 s for B1-nested-t, and it has the lower race-level RMSE in 40 of 61 races (paired Wilcoxon $p = 0.0028$). The unseen-circuit split gives the same count, 40 of 61 ($p = 0.0403$). On the 2026 holdout LightGBM leads in 13 of 20 races with a pooled RMSE of 1.037 s against 1.084 s, and the paired test is inconclusive ($p = 0.143$).

One race accounts for most of the pooled cross-validation gap. At Monaco in 2025, a mandatory two-stop rule led teams to back up the field deliberately, and B1-nested-t has an RMSE of 5.59 s over 330 laps against 1.56 s for LightGBM. The lap-only, mixed-model, and Gaussian Bayes forecasts fail there too (5.70, 4.52, and 4.08 s). Recomputing the pooled by-race figures from the per-race results without that race gives 0.859 s for B1-nested-t and 0.782 s for LightGBM, and 0.903 s against 0.837 s on the unseen-circuit split. LightGBM stays ahead in both, which matches the median race RMSE in Table 7 (0.839 against 0.729 s by race).

Among the structured models, the nested Student-$t$ model with IRLS updating has lower MAE than Gaussian B1 and the Stage 1 mixed model in every setting. In by-race cross-validation it beats B1 in 65.6% of races (Wilcoxon $p = 0.0092$) and the mixed model in 63.9% ($p = 0.0102$), even though its pooled RMSE is slightly higher than B1's (1.167 against 1.136 s) because of Monaco 2025. On unseen circuits the three are not separated ($p = 0.33$ against B1 and $p = 0.28$ against the mixed model). On the 2026 holdout B1-nested-t has the lower pooled RMSE (1.084 s against 1.217 s for B1 and 1.244 s for the mixed model) and wins 65% and 60% of races, but with 20 races the paired tests are inconclusive ($p = 0.13$ and $p = 0.15$).

Madrid is the one place the Bayesian model leads. LightGBM has no category for the new circuit and reaches an RMSE of 1.718 s (MAE 1.412 s). B1-nested-t widens its slope prior to $\tau_c^2 + \tau_{\mathrm{race},c}^2$, updates from the laps completed before each stop, and reaches 1.253 s (MAE 0.897 s), a 27% lower RMSE. This is one circuit and 278 laps, so I treat it as suggestive.

Interval calibration is poor out of sample. B1-nested-t reaches 90.1% coverage in sample, but its nominal 90% intervals cover 74.3% of held-out laps by race, 71.8% on unseen circuits, and 73.0% in 2026, with a mean width near 1.7 s (Figure 5b). Gaussian B1 has wider intervals and higher coverage in cross-validation (78.6% and 89.0%) and similar coverage in 2026 (73.2%). Because the model assigns one driver-race intercept $b_{ir}$ across all stints, any unmodeled stint-to-stint pace shift (engine mode changes, lift-and-coast fuel saving, or balance differences on a new tire set) appears as extra error when extrapolating into the final stint. The forecast also carries the last observed track temperature forward, so later weather changes add error.

In the retrospective evaluation described in Section 3.4, with laps and weather from after each stop available, B1-nested-t scored pooled RMSEs of 0.946 s (by race), 0.966 s (unseen circuit), and 1.006 s (2026) on a nearly identical sample (16,164 cross-validation laps), and it led LightGBM in 2026 (1.006 against 1.041 s). LightGBM's scores barely move between the two protocols (0.801 to 0.805 s, 0.818 to 0.860 s, and 1.041 to 1.037 s), while the three structured models lose between 0.08 and 0.24 s. The Bayesian model's earlier lead in 2026 therefore depended on information that is not available when the decision is made.

![Figure 5. (a) Final-stint forecast RMSE across six models and three evaluation settings. (b) Empirical 90% posterior predictive coverage and mean interval width (seconds) for Gaussian B1 and B1-nested-t with Student-$t$ IRLS updating.](../results/figures/fig5_predictive_eval.svg)

## 4.5 Real-World Application: Posterior Pit-Strategy Simulator

Running the posterior pit-strategy simulator across all 41 dry 2024 to 2025 races (propagating B1-nested-t circuit posteriors, weekend drift $v_{cr} \sim \mathcal{N}(0, \tau_{\mathrm{race},c}^2)$, and empirical green-flag pit-loss uncertainty) tests whether the decomposed slopes reproduce actual Formula 1 pit-wall choices. Across the 41 races, the posterior probability that a two-stop strategy beats a one-stop correlates significantly with the actual fraction of finishers running two or more stops (Spearman $\rho = +0.479$, $p = 0.0015$). The simulator's top-ranked stop count matches the field mode in 65.9% of races, and the actual modal stop count falls inside the 90% credible decision band in 85.4% of races.

Figure 6 compares simulated strategy curves against actual first pit-stop laps across four contrasting races:

- Bahrain 2024 (Pirelli Abrasion 5/5): The simulator favors a two-stop (S-H-S, optimal pits L19 and L40, beating the best one-stop M-H by 4.7 s with 60.2% posterior probability under full weekend-drift uncertainty). In the actual race, 100% of finishers ran two stops, and race winner Max Verstappen pitted on Laps 17 and 37.
- Spain 2024 (Tyre Stress 5/5, Abrasion 5/5): The simulator favors a two-stop (S-H-S, faster by 2.2 s, 57.8% posterior probability). In reality, 100% of finishers and the winner ran two stops.
- Italy (Monza) 2024 (Abrasion 2/5, pit loss 25.3 s): The simulator assigns only 7.8% probability to a two-stop, favoring a one-stop S-H (pitting L23) by 11.3 s. Charles Leclerc won on a one-stop strategy, and one-stop was the field mode.
- Saudi Arabia 2025 (Abrasion 2/5): The simulator assigns 0.0% probability to a two-stop, favoring a one-stop M-H (pitting L25) by 12.5 s. Both the race winner and the grid mode were one-stoppers, with actual first pit laps clustering inside the flat bottom of the simulated curve.

The simulator's clearest misses also have straightforward rule or race-event causes. At Qatar 2025, pure pace favors a one-stop because pit loss is 27.7 s, yet 100% of cars made two stops because the FIA enforced a mandatory 25-lap maximum stint limit for tire safety. Monaco 2025 similarly carried an FIA mandatory two-stop rule, and Spain 2025 had a late Safety Car that triggered cheap third stops. Where green-flag tire pace governs the race, the decomposed Bayesian model reproduces team stop decisions closely.

![Figure 6. Simulated race-time delta relative to the optimal mean plan (solid curve and shaded 90% credible band for best one-stop; dashed line and band for best two-stop) across four 2024 to 2025 races. Gold ticks along the bottom mark actual first pit-stop laps executed by drivers.](../results/figures/fig6_strategy_simulator.svg)

# 5. Discussion and Conclusions

This study separated Formula 1 tire degradation from combined fuel burn and track evolution across 62 dry 2023 to 2025 races (38,334 clean no-traffic laps) and evaluated transfer to 20 dry 2026 races under new technical regulations.

Hierarchical partial pooling and heavy-tailed nested modeling are both needed to recover sensible parameter estimates and realistic uncertainty. Without circuit random effects, pooled models suffer from Simpson's paradox on track temperature and invert Pirelli's numbered C1 through C5 ordering because Pirelli assigns harder compounds to harsher tracks. Adding circuit random effects recovers SOFT > MEDIUM > HARD ordering ($P = 0.997$) and the C1 through C5 ordering in 2024, with C3 and C4 reversing slightly in 2025. The 2023 ordering is incomplete: C3 and C4 are nearly level, and C5 is too sparse (43 clean laps) to rank. Adding the nested race-within-circuit slope layer ($\tau_{\mathrm{race},c}$) and Student-$t$ likelihood ($\nu = 2.12$) lifts PSIS-LOO by +9,668 points over Gaussian B1, brings in-sample 90% predictive coverage to 90.1%, and accounts for race-level pseudoreplication on track temperature, leaving positive Medium/Hard thermal point estimates (+0.0042/+0.0060 s/lap per +10 C, $P > 0 = 0.80/0.91$) and negative Soft estimates (-0.0148, $P < 0 = 0.94$) with wider 62-race uncertainty.

Observational race data do not show a late-stint upward cliff (Hypothesis 3). Across piecewise, spline, and Gaussian process fits, conditional degradation curves flatten modestly past 12 to 22 laps because teams pit before major grip loss and drivers manage pace during long stints. Accounting for that right-censoring is necessary when extrapolating curves to stints longer than those typically run.

Persistent circuit heterogeneity is substantial ($\tau_c \approx 0.018$ to $0.026$ s/lap alongside weekend drift $\tau_{\mathrm{race}} \approx 0.020$ to $0.045$ s/lap) and aligns with Pirelli's Asphalt Abrasion rating ($\rho = +0.628, p = 0.0010$ averaged across compounds) rather than Tyre Stress alone, because Pirelli's harder allocations already offset high-energy circuits while abrasive tarmac continues to accelerate wear.

The forecasting results are less favorable to the Bayesian model than its fit suggests. When every model is limited to laps and weather available at each driver's stop, LightGBM has the lowest error in both cross-validations (Wilcoxon $p = 0.0028$ by race and $p = 0.0403$ by circuit) and on the 2026 season (RMSE 1.037 against 1.084 s, $p = 0.143$). B1-nested-t with Student-$t$ IRLS updating improves on Gaussian B1 and the Stage 1 mixed model in MAE throughout, and it leads on the new Madrid circuit (1.253 against 1.718 s for LightGBM), where a tree model has no circuit category to use. Its 90% intervals cover only 72 to 74% of held-out laps. The decomposition is the reason to fit the hierarchical model: it gives interpretable slopes, variance components, and posterior draws that a strategy simulator can use. For point forecasts of final-stint pace, gradient boosting on the same features is the stronger tool on these data. Propagating the posterior draws into the pit-strategy simulator places 85.4% of actual 2024 to 2025 modal stop counts inside the 90% credible decision band ($\rho = +0.479, p = 0.0015$).

Several limitations point to extensions. Public timing lacks live fuel mass, car setup, engine-mode changes, and tire surface temperature, and unmodeled stint-to-stint pace changes keep out-of-sample 90% interval coverage near 72 to 74% despite 90.1% in sample. Adding a driver-stint random intercept $b_{irs}$ is the most direct structural fix, and its effect on coverage should be measured at the same forecast cutoffs. A joint pit-timing survival submodel would address right-censoring at high tire ages. The strategy simulator optimizes clean-air race time only, so it ignores track position, the undercut, overtaking difficulty, and Safety Car probability, all of which real strategists weigh. The forecast evaluation conditions on a known stop and tire choice and does not test stop-timing decisions.

# Data and Code Availability

The code, cleaned lap data, compiled Pirelli nomination and circuit-rating tables, pit-loss estimates, and all result files are available at https://github.com/adambloebaum/f1-tire-degradation. The code is MIT licensed. Files derived from OpenF1 data are shared under CC BY-NC-SA 4.0. An interactive version of the pit-strategy simulator is at https://adambloebaum.com/works/f1-tire-degradation/.

This is an independent analysis of publicly available timing data. It is not affiliated with or endorsed by Formula 1, the FIA, Pirelli, or any team. F1, Formula 1, and related marks are trademarks of Formula One Licensing B.V.

# References

Abril-Pla, O., Andreani, V., Carroll, C., Dong, L., Fonnesbeck, C. J., Kochurov, M., Kumar, R., Lao, J., Luhmann, C. C., Martin, O. A., Osthege, M., Vieira, R., Wiecki, T., and Zinkov, R. (2023). PyMC: a modern, and comprehensive probabilistic programming framework in Python. PeerJ Computer Science, 9, e1516.

Eilers, P. H. C., and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. Statistical Science, 11(2), 89-121.

Heilmeier, A., Graf, M., and Lienkamp, M. (2018). A race simulation for strategy decisions in circuit motorsports. Proceedings of the 21st IEEE International Conference on Intelligent Transportation Systems (ITSC), 2986-2993. Parameter files: https://github.com/TUMFTM/race-simulation.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.

OpenF1 API. Real-time and historical Formula 1 timing, stint, weather, and race-control data (2023-2026). https://openf1.org.

Pirelli Motorsport (2023-2026). Formula 1 Grand Prix Preview Tyre Nominations and Circuit Characteristic Ratings. https://press.pirelli.com.

Rasmussen, C. E., and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning. MIT Press.

Schaefer, P., et al. FastF1: a Python package for accessing and analyzing Formula 1 results, schedules, timing and telemetry. https://github.com/theOehrly/Fast-F1.

Seabold, S., and Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. Proceedings of the 9th Python in Science Conference, 92-96.

Vehtari, A., Gelman, A., and Gabry, J. (2017). Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC. Statistics and Computing, 27(5), 1413-1432.
