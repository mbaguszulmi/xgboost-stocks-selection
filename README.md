# XGBoost Stock Return Prediction & Portfolio Optimization

## 1. Project Setup & Execution

### Dependencies

```bash
pip install pandas xgboost scikit-learn
```

### Run

```bash
python main.py
```

The script reads all 10 CSV files from the `datasets/` directory, trains one `XGBRegressor` per
stock, and predicts the closing price **120 trading days (~6 months)** into the future.
It then selects the top 5 stocks by projected return and allocates **$100,000,000 USD**
proportionally to their projected gains.

**Output files generated:**

- `portfolio_allocation.csv` — machine-readable allocation table
- `README.md` — this document

---

## 2. All Stocks — 6-Month Price Prediction

| Ticker | Current Price (USD) | Predicted Price (USD) | Projected Return (%) |
|--------|--------------------|-----------------------|----------------------|
| META | $566.9800 | $738.1773 | +30.1946% |
| MSFT | $390.7400 | $433.7090 | +10.9968% |
| NVDA | $205.1900 | $216.9421 | +5.7274% |
| AMZN | $238.5500 | $250.3046 | +4.9275% |
| AVGO | $382.0700 | $395.0754 | +3.4039% |
| GOOGL | $359.6800 | $365.7257 | +1.6809% |
| AAPL | $291.1300 | $295.7691 | +1.5935% |
| GOOG | $358.1600 | $360.1022 | +0.5423% |
| 2330.TW | $2,310.0000 | $2,227.6809 | -3.5636% |
| TSLA | $406.4300 | $325.2903 | -19.9640% |

---

## 3. Results — Top 5 Portfolio Allocation

| Ticker | Current Price (USD) | Predicted Price (USD) | Projected Return (%) | Weight (%) | Allocation (USD) |
|--------|--------------------|-----------------------|----------------------|------------|-----------------|
| META | $566.9800 | $738.1773 | +30.1946% | 54.6507% | $54,650,661.90 |
| MSFT | $390.7400 | $433.7090 | +10.9968% | 19.9036% | $19,903,638.36 |
| NVDA | $205.1900 | $216.9421 | +5.7274% | 10.3663% | $10,366,297.32 |
| AMZN | $238.5500 | $250.3046 | +4.9275% | 8.9185% | $8,918,519.75 |
| AVGO | $382.0700 | $395.0754 | +3.4039% | 6.1609% | $6,160,882.68 |

> **Total Capital:** $100,000,000 USD
> **Expected Portfolio Return:** 19.9332% (weighted average of projected returns)

---

## 4. Portfolio Analysis

### Expected Portfolio Return Calculation

The expected portfolio return is the **weighted average** of each stock's projected return,
where weights are proportional to the projected return percentage itself:

```
E[R_p] = Σ (w_i × R_i)
       = (54.6507% × +30.1946%)
         + (19.9036% × +10.9968%)
         + (10.3663% × +5.7274%)
         + (8.9185% × +4.9275%)
         + (6.1609% × +3.4039%)
         = 19.9332%
```

### Strategy Characterization

This Machine Learning-driven portfolio is **highly aggressive and growth-oriented**.
The XGBoost model captures nonlinear relationships between technical indicators
(moving averages, momentum, volatility) and future price movements, allocating capital
strictly in proportion to projected absolute returns.

**Characteristics of this strategy:**

- **Pure return maximization** — no explicit constraint on variance, volatility, or drawdown.
- **Sector concentration risk** — if multiple top-ranked stocks belong to the same sector
  (e.g., large-cap technology), the portfolio will be heavily concentrated without the
  diversification benefits that covariance-aware models provide.
- **Non-linear feature capture** — XGBoost learns from patterns that linear models miss,
  such as momentum acceleration and volatility regime changes.
- **Zero risk aversion** — the allocation is entirely return-driven, making it suitable
  for aggressive growth investors with a high risk tolerance and a 6-month horizon,
  but ill-suited for conservative or risk-constrained mandates.

---

## 5. Comparative Analysis: XGBoost vs. Markowitz Non-Linear Programming

### 5.1 Markowitz Optimization Results (`stock-optimizing.csv`)

| Stock | Weight | Allocation (USD) |
|-------|--------|-----------------|
| AAPL | 39.48% | $39,477,845.10 |
| NVDA | 6.00% | $6,000,000.00 |
| MSFT | 44.39% | $44,388,313.97 |
| GOOG | 6.13% | $6,133,840.95 |
| 2330.TW | 4.00% | $4,000,000.00 |

| Metric | Value |
|--------|-------|
| Target Return | 7.48% (based on inflation + 3%) |
| Achieved Portfolio Return | 14.58% |
| Portfolio Variance | 0.0598 |
| Total Capital | $100,000,000 USD |

### 5.2 Method Comparison

| Dimension | XGBoost (ML) | Markowitz (NLP) |
|-----------|-------------|-----------------|
| **Objective** | Maximize projected 120-day return | Minimize variance subject to a return target |
| **Risk treatment** | Implicit — not directly optimized | Explicit — variance/covariance matrix |
| **Return source** | Model-predicted future prices | Historical mean returns |
| **Diversification** | Not guaranteed — weight ∝ raw return | Built-in via covariance minimization |
| **Sector concentration** | High risk | Naturally mitigated |
| **Data requirements** | OHLCV history → technical features | Return covariance matrix |
| **Interpretability** | Moderate (feature importance) | High (closed-form Lagrangian weights) |
| **Nonlinear patterns** | ✅ Captured | ❌ Linear approximation |
| **Forward-looking** | ✅ ML-predicted future | ❌ Historical returns only |

### 5.3 Key Insight

Markowitz focuses on **risk minimization through low covariance** among assets — it accepts a
lower expected return in exchange for diversification benefits and variance control. XGBoost,
by contrast, **chases maximum absolute returns** derived from learned price-momentum patterns,
with no inherent penalty for variance. This can produce concentrated bets in trending sectors —
precisely the sectors Markowitz would underweight to reduce correlation risk.

Neither approach is universally superior:
- In **trending bull markets**, the ML approach typically outperforms due to momentum capture.
- In **high-volatility or mean-reverting markets**, the Markowitz approach tends to be more
  resilient because it explicitly penalizes correlated drawdowns.

---

## 6. Proposed Solution: Black-Litterman / Hybrid Approach

The most rigorous framework **synthesizes both methods**:

### How It Works

1. **ML-Driven Views** — Use the XGBoost-predicted 6-month returns as the **Investor Views**
   (the `P` and `Q` matrices in Black-Litterman notation). These represent forward-looking
   alpha signals derived from historical price data.

2. **Equilibrium Prior** — Combine these views with the **market equilibrium returns**
   (derived from a cap-weighted benchmark) using the Black-Litterman formula to produce a
   blended expected return vector `μ_BL`.

3. **Markowitz Optimization** — Feed `μ_BL` into the mean-variance optimizer as the expected
   return input and solve the NLP:

   ```
   minimize   w^T Σ w
   subject to w^T μ_BL ≥ R_target
              Σ w_i = 1
              w_i ≥ 0
   ```

### Why This Is Superior

| Property | ML Only | Markowitz Only | Black-Litterman Hybrid |
|----------|---------|---------------|----------------------|
| Forward-looking returns | ✅ | ❌ (historical) | ✅ |
| Risk management | ❌ | ✅ | ✅ |
| Diversification | ❌ | ✅ | ✅ |
| Nonlinear pattern capture | ✅ | ❌ | ✅ |
| Avoids overconcentration | ❌ | ✅ | ✅ |

The XGBoost projected returns generated by this pipeline should **not** be used directly as
final portfolio weights. Instead, they should be fed as the **expected return inputs** (`μ`)
into a Markowitz solver. This synthesizes AI-driven foresight with rigorous mathematical risk
management — producing a portfolio that is both predictive and prudent.

---

*Generated by `main.py` · XGBoost v3.2.0 · 2026-06-16*
