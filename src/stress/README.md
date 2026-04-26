# Historical Stress Testing Module

## Overview

This module implements **historical, data-driven stress testing** for the portfolio, complementing the probabilistic CVaR models in the main framework.

The scenarios here are **calibrated using actual observed market data**, making them economically grounded and interpretable.

---

## Purpose

The stress testing module answers:

> *“What is the portfolio loss under extreme, historically observed market conditions?”*

Together:

* **CVaR models** → probabilistic tail risk (model-based)
* **Stress testing** → realized extreme events (data-based)

---

## Methodology

### Step 1: Data Construction

Quarterly returns are constructed for each asset:

* **SPY (Equities)** and **AGG (Bonds)**
  → Derived from daily index levels (total return or adjusted close)

* **Private Equity (Cambridge Associates)**

* **Real Estate (NCREIF)**
  → Directly use reported quarterly returns

All assets are aligned on common quarter-end dates.

---

### Step 2: Scenario Generation

Two types of stress scenarios are created:

#### 1. Worst Historical Portfolio Quarter

* Identifies the quarter with the lowest weighted portfolio return
* Captures **real cross-asset co-movement during crisis**

#### 2. Worst Single-Asset Quarters

* Identifies the worst observed quarter for each asset individually
* Helps isolate **asset-specific tail risks**

---

### Step 3: Stress Application

Each scenario is applied as:

* **Shock occurs in Quarter 1**
* **Remaining quarters assume zero return**

This represents an **immediate crisis event**, not a full multi-year downturn.

---

### Step 4: Loss Calculation

Using the same portfolio configuration as the CVaR models:

* portfolio weights
* 3-year horizon
* rebalancing assumptions

The module computes:

* portfolio loss
* terminal value
* first-quarter return
* per-asset contributions

---

## Key Output

Results are written to:

```text
results/stress/
  historical_stress_summary.csv
  historical_stress_losses.png
  historical_stress_report.md
```

---

## Interpretation

Historical stress testing provides a **reality check on model-based risk estimates**.

### Key Insights

* Identifies **worst observed market conditions**
* Highlights **dominant loss drivers**
* Evaluates **diversification effectiveness**
* Benchmarks CVaR estimates against actual data

---

## Important Assumptions

* Stress is applied as a **one-quarter shock**
* No recovery or further dynamics assumed
* Uses historical sample (2008–present)

---

## Limitations

* Does not model full multi-period crisis paths
* Limited by available historical data
* Private assets (PE, Real Estate) are **smoothed**, potentially understating true volatility

---

## Usage

Run from project root:

```bash
uv run python -m src.stress.scenario_stress
```

---
