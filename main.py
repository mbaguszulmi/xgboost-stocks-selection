import os
import glob
import pandas as pd
import xgboost as xgb
from xgboost import XGBRegressor

DATASETS_DIR = "datasets"
TOTAL_CAPITAL = 100_000_000  # USD

FEATURE_COLS = ["MA_20", "MA_50", "Lag_Return_5d", "Lag_Return_20d", "Volatility_20d"]

# ── Phase 1 & 2: Feature Engineering + Model Training ─────────────────────

results = []
csv_files = sorted(glob.glob(os.path.join(DATASETS_DIR, "*.csv")))

print(f"Found {len(csv_files)} stock files. Training XGBoost models...\n")

for filepath in csv_files:
    ticker = os.path.basename(filepath).split("_")[0]

    df = pd.read_csv(filepath)
    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    df = df.sort_values("Date").reset_index(drop=True)

    # Current price from the most recent row (before target shift trims the tail)
    current_price = df["Close"].iloc[-1]

    # Feature engineering on the full dataset
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()
    df["Lag_Return_5d"] = df["Close"].pct_change(5)
    df["Lag_Return_20d"] = df["Close"].pct_change(20)
    df["Volatility_20d"] = df["Close"].rolling(20).std()
    df["Target_120d"] = df["Close"].shift(-120)

    # Training set: rows with all features AND a known future target
    df_train = df.dropna(subset=FEATURE_COLS + ["Target_120d"])
    X_train = df_train[FEATURE_COLS]
    y_train = df_train["Target_120d"]

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)

    # Predict from the latest row that has valid features (today's features → price in 120 days)
    df_features = df.dropna(subset=FEATURE_COLS)
    last_features = df_features[FEATURE_COLS].iloc[[-1]]
    predicted_price = float(model.predict(last_features)[0])

    projected_pct = (predicted_price - current_price) / current_price * 100

    results.append(
        {
            "Ticker": ticker,
            "Current Price (USD)": round(current_price, 4),
            "Predicted Price (USD)": round(predicted_price, 4),
            "Projected Return (%)": round(projected_pct, 4),
        }
    )
    print(
        f"  {ticker:10s}  Current: ${current_price:10.2f}"
        f"  Predicted: ${predicted_price:10.2f}  Return: {projected_pct:+.2f}%"
    )

# ── Phase 3: Portfolio Selection & Allocation ──────────────────────────────

results_df = (
    pd.DataFrame(results)
    .sort_values("Projected Return (%)", ascending=False)
    .reset_index(drop=True)
)

print("\n=== All Stocks — Ranked by Projected Return ===")
print(results_df.to_string(index=False))

top5 = results_df.head(5).copy()
total_projected = top5["Projected Return (%)"].sum()
top5["Weight"] = top5["Projected Return (%)"] / total_projected
top5["Weight (%)"] = (top5["Weight"] * 100).round(4)
top5["Allocation (USD)"] = (top5["Weight"] * TOTAL_CAPITAL).round(2)

print("\n=== Top 5 Portfolio Allocation ===")
display_cols = [
    "Ticker",
    "Current Price (USD)",
    "Predicted Price (USD)",
    "Projected Return (%)",
    "Weight (%)",
    "Allocation (USD)",
]
print(top5[display_cols].to_string(index=False))

top5.to_csv("portfolio_allocation.csv", index=False)
print("\nSaved → portfolio_allocation.csv")

# ── Phase 4: README.md Generation ─────────────────────────────────────────

expected_portfolio_return = (top5["Weight"] * top5["Projected Return (%)"]).sum()

# All-stocks prediction table
all_header = "| Ticker | Current Price (USD) | Predicted Price (USD) | Projected Return (%) |"
all_sep    = "|--------|--------------------|-----------------------|----------------------|"
all_rows = []
for _, r in results_df.iterrows():
    all_rows.append(
        f"| {r['Ticker']} "
        f"| ${r['Current Price (USD)']:,.4f} "
        f"| ${r['Predicted Price (USD)']:,.4f} "
        f"| {r['Projected Return (%)']:+.4f}% |"
    )
all_stocks_table = "\n".join([all_header, all_sep] + all_rows)

# Top-5 allocation table
header = "| Ticker | Current Price (USD) | Predicted Price (USD) | Projected Return (%) | Weight (%) | Allocation (USD) |"
sep = "|--------|--------------------|-----------------------|----------------------|------------|-----------------|"
rows = []
for _, r in top5.iterrows():
    rows.append(
        f"| {r['Ticker']} "
        f"| ${r['Current Price (USD)']:,.4f} "
        f"| ${r['Predicted Price (USD)']:,.4f} "
        f"| {r['Projected Return (%)']:+.4f}% "
        f"| {r['Weight (%)']:.4f}% "
        f"| ${r['Allocation (USD)']:,.2f} |"
    )
results_table = "\n".join([header, sep] + rows)

weighted_return_formula_rows = "\n".join(
    f"         + ({r['Weight (%)']:.4f}% × {r['Projected Return (%)']:+.4f}%)"
    if i > 0
    else f"       = ({r['Weight (%)']:.4f}% × {r['Projected Return (%)']:+.4f}%)"
    for i, (_, r) in enumerate(top5.iterrows())
)

readme_content = f"""# XGBoost Stock Return Prediction & Portfolio Optimization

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

{all_stocks_table}

---

## 3. Results — Top 5 Portfolio Allocation

{results_table}

> **Total Capital:** $100,000,000 USD
> **Expected Portfolio Return:** {expected_portfolio_return:.4f}% (weighted average of projected returns)

---

## 4. Portfolio Analysis

### Expected Portfolio Return Calculation

The expected portfolio return is the **weighted average** of each stock's projected return,
where weights are proportional to the projected return percentage itself:

```
E[R_p] = Σ (w_i × R_i)
{weighted_return_formula_rows}
         = {expected_portfolio_return:.4f}%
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

*Generated by `main.py` · XGBoost v{xgb.__version__} · {pd.Timestamp.now().strftime('%Y-%m-%d')}*
"""

with open("README.md", "w") as f:
    f.write(readme_content)

print("Saved → README.md")
print(f"\nDone. Expected portfolio return: {expected_portfolio_return:.4f}%")
