# HMM Regime-Switching Monte Carlo Model

This document describes the `mc_hmm_regime` model in full: the statistical machinery, the design choices, and the known limitations. Source references point to specific functions where the implementation details live.

---

## Table of Contents

1. [Motivation](#1-motivation)
2. [Architecture Overview](#2-architecture-overview)
3. [Data: The Daily Feature Panel](#3-data-the-daily-feature-panel)
4. [The 3-State Gaussian HMM](#4-the-3-state-gaussian-hmm)
5. [Quarterly Regime Labelling](#5-quarterly-regime-labelling)
6. [Per-Regime Return Parameters](#6-per-regime-return-parameters)
7. [Quarterly Transition Matrix](#7-quarterly-transition-matrix)
8. [Starting-State Distribution](#8-starting-state-distribution)
9. [Monte Carlo Simulation](#9-monte-carlo-simulation)
10. [Design Decisions and Known Limitations](#10-design-decisions-and-known-limitations)
11. [Parameter Reference](#11-parameter-reference)

---

## 1. Motivation

### Why standard parametric models fall short for tail-risk estimation

A multivariate Gaussian or Student-t model fitted on the full historical sample assumes that the joint distribution of asset returns is stationary — that the covariance structure, the correlation between equities and bonds, and the volatility level are all constant through time. In practice, none of this holds over a three-year horizon.

Two empirical features of financial markets motivate a richer model:

**Volatility clustering and regime persistence.** Return volatility is not i.i.d.: calm periods cluster together and so do turbulent periods. The 2008 GFC, the 2020 COVID shock, and the 2022 inflation shock were each preceded by extended low-volatility regimes and followed by sustained elevated-volatility periods lasting many quarters. A static Gaussian model mixes these very different environments into a single "average" distribution, systematically underestimating tail losses during bad regimes and overestimating them during calm ones.

**Sign-switching equity-bond correlation.** The most consequential cross-asset relationship for a balanced portfolio is the SPY-AGG correlation. In deflationary crises (2008 GFC) equities sell off and bonds rally — negative correlation, a classic flight-to-quality dynamic that partially hedges the equity drawdown. In inflationary crises (1970s stagflation, 2022) both assets sell off simultaneously — positive correlation, and no hedge. A model that averages these two very different correlations into a single number misrepresents both regimes and therefore mismeasures the tail risk of a portfolio that relies on bonds as a diversifier.

**Heavy tails are not uniform.** The degree of tail heaviness differs between calm and crisis periods and between the two types of crisis. Applying a single degrees-of-freedom parameter to all environments is inaccurate; a deflationary liquidity crisis (GFC) generates fatter tails than an inflationary one (2022).

### Why a Hidden Markov Model

An HMM provides a principled probabilistic framework for all of this. The hidden state represents the latent economic regime; the observation model captures how returns look conditionally on that regime; and the transition matrix encodes how regimes persist and switch. Unlike a threshold or rule-based regime model (e.g. "high/low VIX"), the HMM:

- Is estimated jointly from data, without requiring regime labels to be hand-crafted.
- Produces a probabilistic regime assignment, not a hard binary switch.
- Propagates regime uncertainty into the simulation through the transition matrix, so the model cannot become over-confident about the current state.

### Why three states, not two

A two-state model (calm / crisis) cannot simultaneously represent flight-to-quality and inflationary selloffs, because the two crisis types have opposite equity-bond correlation signs. With two states the model would either average the correlations (miscalibrated) or assign one crisis type to the calm state (semantically wrong). Three states — Growth, Deflationary Crisis, Inflationary Crisis — is the minimal configuration that represents both empirically distinct crisis types with internally consistent correlation structure.

---

## 2. Architecture Overview

The model is implemented across three files:

| File | Responsibility |
|------|---------------|
| `_proxy_data.py` | Build a continuous ~26-year daily feature panel for HMM input |
| `hmm_regime.py` | Fit the HMM, extract quarterly regimes, simulate return paths |

The end-to-end pipeline during `fit()` is:

```
data/final/ parquets
        │
        ▼
_proxy_data.load_proxy_panel()
  └─ daily log-return panel (SPY, AGG, PSP*, VNQ*, + rolling SPY-AGG correlation)
        │
        ▼
_fit_hmm_best_of_n()
  └─ 3-state Gaussian HMM on 5 daily features
     (transition matrix fixed at P(stay)=0.99; EM only fits means/covariances)
        │
        ▼
_plurality_state_per_quarter()
  └─ map daily HMM states → one canonical state per quarter
        │
        ▼
_relabel_three_states()
  └─ label states: Growth / Deflationary Crisis / Inflationary Crisis
        │
        ▼
_smooth_short_runs()
  └─ merge isolated ≤1-quarter regime spikes into surrounding regime
        │
        ├──▶ _fit_per_regime_params()    per-regime covariance + mean
        ├──▶ _dirichlet_transition()     quarterly Markov transition matrix
        └──▶ terminal posterior           starting-state distribution for simulation

* PSP and VNQ are back-extended via TLS splice from IWM and IYR respectively
```

During `simulate()` the fitted parameters are used to draw `S × H × N` scenario paths (scenarios × quarters × assets) via vectorised regime-switching Student-t draws.

---

## 3. Data: The Daily Feature Panel

*Implementation: `_proxy_data.py`, entry point `load_proxy_panel()`*

The HMM is fitted on a five-feature daily panel covering approximately 2000–present. Two design problems must be solved before this panel can be constructed:

1. PSP (the listed private equity proxy) only began trading in October 2006, and VNQ (listed real estate) in September 2004. The HMM needs pre-crisis history stretching back at least to 2000 to calibrate the Deflationary state against the tech bust and the early GFC run-up.
2. AGG itself only began trading in September 2003. The bond return series needs to be extended back to 2000.

### 3.1 AGG extension

Pre-2003 AGG is replaced by VBMFX (Vanguard Total Bond Market Fund), which tracks the same Bloomberg US Aggregate Bond Index and has history back to the 1980s. This is the same splice used by the main quarterly data loader (`data_loader._splice_vbmfx_daily`), so the HMM's bond feature is consistent with the portfolio returns it will eventually simulate.

### 3.2 PSP back-extension: IWM with Liquidity Beta scaling

PSP (Invesco Listed Private Equity ETF) is a liquid proxy for unlisted private equity. Pre-2006, its returns are synthesised from IWM (iShares Russell 2000) returns scaled and then TLS-calibrated against the observed PSP/IWM overlap.

The initial scale factor of **1.35** applied to IWM before TLS encodes the prior that listed private equity amplifies small-cap equity moves by approximately this amount due to leverage and illiquidity. TLS (Total Least Squares) is used rather than OLS because both the proxy (IWM) and the target (PSP) contain measurement error — IWM has tracking error, and PSP has its own illiquidity premium. TLS minimises the sum of orthogonal distances from observations to the fitted line, treating error in both variables symmetrically.

The TLS calibration window is **October 2006 to December 2008**, chosen deliberately to include the onset of the GFC. This period contains the most informative variation for estimating the illiquidity premium (the Liquidity Beta): a period of simultaneous large small-cap and listed PE moves. The fitted slope (the *Liquidity Beta*) is stored in the `SpliceResult.tls_beta` field and reported in the model's metadata.

**Mean-reversion correction at the splice.** Any regression between two noisy series has a non-zero in-sample residual mean. If this residual is not addressed, the synthetic pre-splice series will carry a systematic level bias that creates an artificial jump in expected returns at the splice date. A decaying correction is applied: the mean overlap residual is added to the pre-splice synthetic returns and decays exponentially backward from the splice date with a 21-day half-life. The further back in time, the smaller the correction — reflecting the assumption that the bias was concentrated near the transition.

### 3.3 VNQ back-extension: IYR

VNQ (Vanguard Real Estate ETF) is back-extended using IYR (iShares US Real Estate ETF). Both track the MSCI US REIT Index, so no initial scaling is applied before TLS. The calibration window is September 2004 to December 2009, again chosen to include the GFC where the real estate correlation structure is most pronounced.

### 3.4 The five-feature panel

After splicing and inner-joining all four series on common trading days, the panel has columns:

| Feature | Description |
|---------|-------------|
| `spy_log_ret` | Daily log return on SPY |
| `agg_log_ret` | Daily log return on AGG (VBMFX pre-2003) |
| `psp_log_ret` | Daily log return on PSP (IWM-spliced pre-2006) |
| `vnq_log_ret` | Daily log return on VNQ (IYR-spliced pre-2004) |
| `spy_agg_corr_21d` | 21-day rolling Pearson correlation between SPY and AGG log returns |

The rolling correlation is the single most discriminating feature for separating Deflationary from Inflationary crises: it is strongly negative during flight-to-quality episodes and positive during inflationary selloffs. Including it as an explicit feature (rather than leaving the HMM to infer it from the return levels alone) substantially improves regime discrimination.

The first 20 rows (correlation warm-up period) are dropped before the panel is returned.

---

## 4. The 3-State Gaussian HMM

*Implementation: `hmm_regime.py`, function `_fit_hmm_best_of_n()`*

### 4.1 Model specification

The HMM assumes that on each trading day the market is in one of three hidden states $s_t \in \{0, 1, 2\}$. Conditional on the state, the five-dimensional feature vector $\mathbf{x}_t$ is drawn from a full-covariance multivariate Gaussian:

$$\mathbf{x}_t \mid s_t = k \;\sim\; \mathcal{N}(\boldsymbol{\mu}_k,\, \boldsymbol{\Sigma}_k)$$

The state evolves as a first-order Markov chain with a $3 \times 3$ daily transition matrix $\mathbf{A}$, where $A_{ij} = P(s_{t+1} = j \mid s_t = i)$.

### 4.2 Estimation via EM

The model is fitted by Expectation-Maximisation (Baum-Welch algorithm) using the `hmmlearn` library with `covariance_type="full"`. The E-step computes the forward-backward posteriors $P(s_t \mid \mathbf{x}_{1:T})$; the M-step updates the emission parameters $\{\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k\}$ and the transition matrix.

**Initialisation and fixed transition matrix.** EM is sensitive to starting conditions for mixture models. More importantly, when the transition matrix is free to be optimised by EM (`params="stmc"`), it tends to drift toward high-switching solutions because frequent transitions reduce the per-state residuals during the M-step. Economic regimes last quarters to years, not days; a model that switches freely at daily frequency produces fragmented quarterly labels that do not correspond to meaningful regimes.

To enforce persistence, the daily transition matrix is fixed at $P(\text{stay}) = 0.99$ and $P(\text{switch}) = 0.005$ per target state, and is excluded from EM optimisation (`params="smc"` — only means and covariances are updated). This gives an expected daily run length of $1/0.01 \approx 100$ trading days, or roughly 1.5 quarters. The result is that each quarter is typically dominated by a single HMM state before the plurality vote, producing coherent multi-quarter regime blocks rather than noisy single-quarter alternations.

The mean and covariance parameters are randomly initialised. **Multiple restarts.** To reduce sensitivity to random initialisation, the HMM is fitted `_HMM_RESTARTS = 5` times from different random seeds and the solution with the highest log-likelihood is retained.

### 4.3 Aggregating to quarterly states

The portfolio operates at quarterly frequency. The daily HMM state sequence must be collapsed to one state label per quarter. The chosen aggregation rule is **plurality vote**: each quarter is assigned the state that appeared on the most trading days within that quarter. This is more robust than taking the last-day state (which is noisy) or the mean posterior (which creates fractional states that are awkward to map to covariance matrices).

Formally, for quarter $(y, q)$ define $n_k(y,q)$ as the count of trading days where the HMM predicted state $k$. The quarterly state is $\hat{s}(y,q) = \arg\max_k\, n_k(y,q)$.

*Implementation: `_plurality_state_per_quarter()`*

---

## 5. Quarterly Regime Labelling

*Implementation: `_relabel_three_states()`*

The HMM assigns arbitrary numeric labels to its states; these must be mapped to economically meaningful regime identities. The labelling procedure is deterministic and two-step.

**Step 1: Identify Growth.** Growth is defined as the state with the lowest quarterly portfolio return variance. Formally, if $R_q = \mathbf{w}^\top \mathbf{r}_q$ is the portfolio return in quarter $q$, then Growth is the state $k$ minimising $\text{Var}(R_q \mid \hat{s}(q) = k)$ across all $k \in \{0,1,2\}$. This is economically natural: calm expansion periods are characterised by low portfolio volatility.

**Step 2: Distinguish Deflationary from Inflationary.** Among the two remaining states (the crisis pair), Deflationary Crisis is assigned to the state with the more negative mean daily SPY-AGG rolling correlation, and Inflationary Crisis to the state with the more positive mean daily SPY-AGG correlation. This distinction is grounded in the different macro dynamics of the two crisis types:

- **Deflationary Crisis** (canonical label 1): demand-side shock, recession fear, flight-to-quality. Equities fall and bonds rally. SPY-AGG correlation is negative.
- **Inflationary Crisis** (canonical label 2): supply-side shock, inflation spiral. Both equities and bonds sell off as rates rise. SPY-AGG correlation is positive.

The raw-to-canonical label mapping is stored internally and used to translate the terminal state posterior from the HMM's raw numbering into canonical regime probabilities.

### 5.1 Run-length smoothing

*Implementation: `_smooth_short_runs()`*

Even with a fixed high-persistence daily transition matrix, isolated single-quarter regime spikes can appear in the canonical quarterly sequence — for example a single Inflationary quarter embedded in an otherwise Growth run — due to noise in the plurality vote near a quarter boundary. These isolated spikes are economically implausible (a genuine inflationary crisis does not resolve in one quarter) and, if retained, would produce unreliable per-regime covariance estimates from very few observations.

A post-processing step merges any run of fewer than `_MIN_REGIME_RUN = 2` consecutive quarters into the adjacent regime (left neighbour preferred; right neighbour if the spike is at the start of the sequence). The algorithm iterates until no short runs remain, so even a pair of adjacent single-quarter spikes is resolved. The smoothed sequence is then used for all downstream estimation (covariances, transition matrix) and visualisation.

---

## 6. Per-Regime Return Parameters

*Implementation: `_fit_per_regime_params()`*

After quarterly regimes are labelled, per-regime return distributions are fitted to the quarterly portfolio returns. Three design choices require explanation.

### 6.1 Covariance estimation

**Growth (regime 0).** With typically 50–70 growth quarters available, shrinkage improves out-of-sample covariance accuracy. Ledoit-Wolf analytical shrinkage is applied toward the identity. This reduces the inflated eigenvalues that plague raw sample covariance matrices from finite samples.

**Crisis regimes (regimes 1 and 2).** Raw sample covariance (unbiased, $\text{ddof}=1$) is used deliberately. Ledoit-Wolf shrinks the covariance toward the identity, which systematically *understates* crisis severity — precisely the opposite of what a tail-risk model needs. In crises, asset correlations spike and volatilities surge; shrinkage would wash these out. The raw estimator preserves the full empirical severity at the cost of higher estimation variance, which is acceptable given that crisis periods are the realisation we are most concerned about.

**Sparse fallback.** When a crisis state has fewer than `_MIN_STATE_OBS = 8` quarterly observations (which can occur during rolling backtests early in the sample), there is insufficient data for direct estimation. In this case the global Ledoit-Wolf covariance is used, scaled up by `_CRISIS_FALLBACK_SCALE = 2.0`. This is explicitly conservative: it assumes crisis periods are twice as volatile as the unconditional average when the data is too thin to estimate directly.

### 6.2 EWMA severity floor

Historical crisis observations, by definition, are drawn from past crises. If the current environment is a more severe or structurally different crisis than any in the calibration sample, the historical covariance will underestimate it. A floor mechanism addresses this.

An EWMA covariance is computed over all historical quarters with a very fast decay parameter (λ = 0.33, meaning each new observation receives a weight of 0.67). At quarterly frequency this gives recent observations enormous weight — essentially a 1-2 quarter lookback. If the trace of this EWMA covariance (total variance across assets) exceeds the trace of any regime's fitted covariance, that regime's covariance is scaled up proportionally:

$$\boldsymbol{\Sigma}_k \leftarrow \boldsymbol{\Sigma}_k \cdot \frac{\text{tr}(\boldsymbol{\Sigma}_{\text{EWMA}})}{\text{tr}(\boldsymbol{\Sigma}_k)}$$

This preserves the correlation structure of the historical analogue but ensures the magnitude matches the lived severity of the current environment. The motivation is to prevent violation clustering: if the model is calibrated during a rapidly deteriorating market, the historical covariance may be stale relative to the current volatility level, leading to systematic tail-risk underestimation and backtest violations.

### 6.3 Return means

Each regime's simulated mean is set to the forward mean (from config) adjusted by the historical deviation of that regime from the full-sample mean:

$$\boldsymbol{\mu}_k^{\text{sim}} = \boldsymbol{\mu}^{\text{forward}} + (\bar{\mathbf{r}}_k - \bar{\mathbf{r}})$$

where $\bar{\mathbf{r}}_k$ is the sample mean return in regime $k$ and $\bar{\mathbf{r}}$ is the full-sample mean. This anchors the simulation to the forward-looking expected return while preserving the relative return differentials between regimes that are observed historically.

### 6.4 Tail heaviness: Student-t degrees of freedom

Each regime uses a multivariate Student-t distribution for simulation rather than a Gaussian. The degrees of freedom are literature-calibrated rather than fitted (fitting $\nu$ from a few dozen regime-specific observations would be extremely noisy):

| Regime | $\nu$ | Rationale |
|--------|--------|-----------|
| Growth | 8 | Near-Gaussian; tails only slightly heavier than normal |
| Deflationary Crisis | 3 | Very heavy tails; GFC-style liquidity freeze with extreme co-movements |
| Inflationary Crisis | 4 | Heavy tails; 1970s/2022-style inflation shock with fat-tailed rate moves |

$\nu = 3$ is the minimum allowing a finite mean (requires $\nu > 1$) while retaining meaningfully heavy tails; it is a widely used default for financial crisis scenarios. $\nu = 4$ is the minimum for finite kurtosis ($\nu > 4$ not required) and produces tails roughly twice as heavy as a Gaussian at the 99th percentile.

---

## 7. Quarterly Transition Matrix

*Implementation: `_dirichlet_transition()`*

The fixed daily HMM transition matrix ($P(\text{stay}) = 0.99$) is not used directly for simulation — it operates at daily frequency. Instead, a quarterly Markov transition matrix is estimated from the quarterly canonical state sequence via a Dirichlet MAP estimate.

Let $n_{ij}$ be the number of observed quarterly transitions from state $i$ to state $j$. The MAP estimate with Dirichlet prior $(\alpha_{\text{diag}}, \alpha_{\text{off}})$ is:

$$T_{ij} = \frac{n_{ij} + \alpha_{ij}}{\sum_j (n_{ij} + \alpha_{ij})}, \qquad \alpha_{ij} = \begin{cases} \alpha_{\text{diag}} & i = j \\ \alpha_{\text{off}} & i \neq j \end{cases}$$

With $\alpha_{\text{diag}} = 10$ and $\alpha_{\text{off}} = 1$, the prior strongly shrinks the matrix toward the diagonal — i.e., toward regime persistence. The diagonal pseudo-count of 10 is equivalent to adding 10 self-transition observations per state before any data is seen. With roughly 95 quarterly observations this prior meaningfully smooths the empirical counts, preventing transitions that appear infrequently in the historical sample from being estimated as near-zero and ensuring that the long-run simulation maintains realistic multi-quarter regime durations. The off-diagonal pseudo-count of 1 (Laplace smoothing) ensures every transition has non-zero probability even when the historical sample contains no observed direct transition between two states (e.g., Deflationary → Inflationary Crisis).

The resulting matrix governs regime evolution during the Monte Carlo paths. Its stationary distribution (computed by power iteration) represents the long-run fraction of time the portfolio spends in each regime and is stored in the model metadata for reference.

---

## 8. Starting-State Distribution

*Implementation: `HMMRegimeMCModel.fit()`, terminal posterior block*

The first simulated quarter must begin from some regime. A naive approach would use the most recent quarterly state, but this ignores the probabilistic nature of the regime assignment and would introduce over-confidence.

The approach here has two steps:

**Step 1: Terminal state posterior.** The HMM's forward-backward algorithm (`predict_proba`) is run on the full daily sequence and the posterior $P(s_T \mid \mathbf{x}_{1:T})$ is extracted from the last time step. This is the filtered probability of being in each regime at the end of the calibration window.

**Step 2: One-step-ahead propagation.** The terminal posterior is propagated forward through the quarterly transition matrix:

$$P(s_{T+1} \mid \mathbf{x}_{1:T}) = P(s_T \mid \mathbf{x}_{1:T}) \cdot \mathbf{T}$$

This step is critical. The first simulated quarter is $T+1$, not $T$. Propagating through $\mathbf{T}$ converts the state at the end of calibration into a forecast of the state at the start of simulation, incorporating regime-transition uncertainty.

**Why this matters in practice.** During a calm calibration window the filtered terminal posterior might assign 95% probability to Growth and 5% to crisis states. After propagation through $\mathbf{T}$, the one-step-ahead probability of being in a crisis state rises to approximately 15–20% — consistent with the long-run quarterly transition odds. Without this step, the model would under-weight tail scenarios whenever calibration ends in a calm period, which is precisely the situation (calm → shock) that is most dangerous and most important to capture.

---

## 9. Monte Carlo Simulation

*Implementation: `HMMRegimeMCModel.simulate()`*

Given $S$ scenarios and $H = 12$ quarters, the simulation proceeds in two stages.

### 9.1 Regime path generation

For each scenario $s$, a regime path $\{k_{s,1}, \ldots, k_{s,H}\}$ is drawn as follows:

- $k_{s,1} \sim \text{Categorical}(\mathbf{p}_0)$, where $\mathbf{p}_0$ is the one-step-ahead starting distribution from Section 8.
- $k_{s,h} \mid k_{s,h-1} \sim \text{Categorical}(\mathbf{T}[k_{s,h-1}, :])$ for $h = 2, \ldots, H$.

This is vectorised across all $S$ scenarios simultaneously.

### 9.2 Return draws via multivariate Student-t

For each (scenario, quarter) cell assigned to regime $k$, a quarterly asset return vector is drawn from a multivariate Student-t distribution. The standard construction is used:

$$\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \quad \chi^2 \sim \chi^2_{\nu_k}, \quad \mathbf{r} = \boldsymbol{\mu}_k + \mathbf{L}_k \cdot \mathbf{z} \cdot \sqrt{\frac{\nu_k}{\chi^2}}$$

where $\mathbf{L}_k$ is the Cholesky factor of the per-regime covariance $\boldsymbol{\Sigma}_k$.

### 9.3 Degrees-of-freedom correction for Growth

For a random vector drawn via the construction above, the covariance is not $\boldsymbol{\Sigma}_k$ but $\frac{\nu_k}{\nu_k - 2} \boldsymbol{\Sigma}_k$. For the Growth regime ($\nu = 8$), this inflation factor is $8/6 \approx 1.33$, which would cause the Growth regime to have higher variance than the fitted covariance matrix implies.

A correction factor $\sqrt{(\nu - 2)/\nu}$ is applied to the Cholesky factor before drawing, so that the realised covariance equals $\boldsymbol{\Sigma}_k$ exactly in expectation.

**This correction is deliberately withheld for crisis regimes.** For Deflationary Crisis ($\nu = 3$), the inflation factor is $3/1 = 3$; for Inflationary Crisis ($\nu = 4$) it is $4/2 = 2$. These inflations are intentional features, not bugs: they are what give the Student-t tails their heaviness for crisis scenarios. Applying the correction would shrink the crisis tails below a Gaussian at the 95th percentile, completely defeating the purpose of the heavy-tailed distribution. The choice of $\nu$ for crisis regimes should therefore be understood as specifying a scale-matrix parameterisation, not the covariance matrix directly.

### 9.4 Terminal loss computation

The `simulate()` method returns the raw $S \times H \times N$ array of quarterly asset returns. Terminal losses are computed downstream by the framework's `compute_path_losses()` function, which compounds quarterly rebalanced portfolio returns:

$$\text{loss}_s = 1 - \prod_{h=1}^{H} \left(1 + \sum_i w_i\, r_{s,h,i}\right)$$

All simulated returns are clamped to $> -0.9999$ before return to prevent compounding singularities.

---

## 10. Design Decisions and Known Limitations

### Decisions worth understanding

**Daily HMM, quarterly simulation.** Fitting the HMM on daily data gives approximately 6,500 observations rather than ~95 quarterly observations, enabling much more stable estimation of the emission covariances and the transition matrix. The daily regime sequence is then collapsed to quarterly frequency for simulation, accepting some granularity loss in exchange for statistical robustness.

**TLS over OLS for proxy betas.** OLS assumes the regressor is error-free, which is incorrect for ETF proxies. TLS symmetrically accounts for noise in both the proxy and the target, producing a more realistic Liquidity Beta. In practice the difference from OLS is modest (~5–15%) but conceptually cleaner.

**Dirichlet smoothing over unregularised MLE.** With roughly 95 quarterly observations and three states, there are approximately 6 transition counts per cell on average — too few for unregularised MLE to produce a reliable matrix. Laplace smoothing with $\alpha = 1$ ensures no probability is zero without materially distorting the empirical frequencies.

**No degrees-of-freedom fitting.** Fitting $\nu$ for a multivariate Student-t from 8–15 crisis observations would produce extremely wide confidence intervals. Literature values ($\nu = 3$ for deflationary crisis, $\nu = 4$ for inflationary) are well-supported by empirical studies of financial crises and are far more stable than any MLE estimate from this sample size.

### Known limitations

**The HMM is a Gaussian mixture at daily frequency.** The emission distribution within each state is Gaussian, not Student-t. Extreme daily moves (flash crashes, circuit breakers) may not be well-captured by the within-state distribution. The fat tails in the simulation come entirely from the Student-t draws at quarterly frequency and the regime-switching mechanism, not from heavy-tailed daily emissions.

**Three states may not be sufficient.** The model distinguishes two crisis types, but real episodes are heterogeneous. The 2008 GFC had multiple distinct phases; the 2020 COVID shock was very brief; the 1987 crash was a single-day event. All of these map to the same Deflationary Crisis state, which means the state's covariance matrix averages over meaningfully different dynamics. A richer model might use more states or allow state-dependent durations.

**Private assets are simulated parametrically alongside public assets.** PE and RE quarterly returns are drawn from the same per-regime Student-t distribution as SPY and AGG, calibrated on the unsmoothed historical quarterly returns. This means PE/RE co-movement with public markets is captured through the fitted per-regime covariance matrix rather than through an explicit proxy-loading model. Attempts to draw PE/RE conditionally on simulated PSP/VNQ proxy paths produced VaR estimates roughly 2× too high, because the listed proxy ETFs (PSP, VNQ) are substantially more volatile than the appraisal-lagged private-asset series even after de-smoothing — PSP quarterly std ≈ 0.144 vs Cambridge PE ≈ 0.124, with a worst quarter of −54% vs −32% respectively.

**Backtest sensitivity.** Early windows of the rolling backtest have fewer crisis observations, triggering the sparse fallback covariance. This produces less differentiated regime parameters in early windows, which may cause the model to appear more conservative than it is in full calibration.

---

## 11. Parameter Reference

| Constant | Value | Description |
|----------|-------|-------------|
| `_N_REGIMES` | 3 | Number of HMM states |
| `_HMM_RESTARTS` | 5 | Number of random restarts for HMM fitting |
| `_HMM_ITER` | 300 | Maximum EM iterations per restart |
| `_NU_GROWTH` | 8 | Student-t degrees of freedom, Growth |
| `_NU_DEFLATIONARY` | 3 | Student-t degrees of freedom, Deflationary Crisis |
| `_NU_INFLATIONARY` | 4 | Student-t degrees of freedom, Inflationary Crisis |
| `_DIRICHLET_ALPHA_DIAG` | 10.0 | Diagonal pseudo-count, quarterly transition prior (enforces persistence) |
| `_DIRICHLET_ALPHA_OFF` | 1.0 | Off-diagonal pseudo-count, quarterly transition prior |
| `_MIN_REGIME_RUN` | 2 | Minimum consecutive quarters for a regime to be retained after smoothing |
| `_MIN_STATE_OBS` | 8 | Minimum observations before direct covariance estimation |
| `_CRISIS_FALLBACK_SCALE` | 2.0 | Global covariance scale-up when crisis obs < minimum |
| `_TERMINAL_WINDOW` | 21 | Trading days used for terminal state posterior |
| `_PE_PROXY_SCALE` | 1.35 | Initial IWM scaling before TLS for PE splice |
| `_PE_OVERLAP` | Oct 2006 – Dec 2008 | TLS calibration window, PE splice |
| `_RE_OVERLAP` | Sep 2004 – Dec 2009 | TLS calibration window, RE splice |
| `_ROLLING_CORR_WINDOW` | 21 | Trading days for SPY-AGG rolling correlation feature |
| `_MEAN_REV_HALFLIFE` | 21 | Half-life (trading days) for splice mean-reversion correction |
