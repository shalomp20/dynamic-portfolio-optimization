# Dynamic Portfolio Optimization with Transaction Costs

Markowitz mean-variance optimization extended to a **multi-period problem with L1 transaction costs**, solved with two methods: **Projected Gradient Descent (first order)** and **Newton's Method (second order)**. Both are implemented from scratch in NumPy and compared on real S&P 500 data.

Final project for the *Algorithms in Optimization* course at HIT (Holon Institute of Technology), July 2026.
Authors: **Shalom Priav** and **Idan Goldfarb**.

> The notebook's text is in Hebrew. The code, plots and this README are in English.

## The problem

Classic Markowitz assumes you can rebalance for free. In reality every trade costs money (commissions, bid-ask spread, market impact), so today's decision depends on yesterday's portfolio. For each period *t* we solve:

```
min  Σ_t   w_tᵀ Σ w_t   −   μ_tᵀ w_t   +   λ ‖w_t − w_{t−1}‖₁
      (risk)            (return)        (transaction cost)

s.t.  Σ_i w_i = 1,   0 ≤ w_i ≤ 0.30     (bounded simplex: fully invested, no shorting, max 30% per stock)
```

The notebook also covers the theory: it shows the problem is convex, derives the KKT conditions, gives the Lipschitz constant (L = 2·λ_max(Σ)) and compares the convergence rates (O(1/k) for PGD, quadratic for Newton).

## Methods

| | Projected Gradient Descent | Newton's Method |
|---|---|---|
| Update | `w ← Π(w − α∇f)` with α = 1/L | `w ← Π(w − β·t·H⁻¹∇f)` with backtracking line search |
| Order | First (gradient) | Second (Hessian, constant: H = 2Σ) |
| Cost per iteration | O(n²) | O(n³) (one-time inverse here) |
| Projection | Euclidean projection onto the bounded simplex (bisection on the threshold) |

## Data

Daily adjusted close prices for 8 stocks from different sectors (**AAPL, MSFT, GOOGL, AMZN, NVDA, JPM, JNJ, XOM**), 2020-01-01 to 2024-01-01, downloaded with `yfinance` (1,005 trading days). The data is split into 12 periods (about one month each).

## Results

**Convergence (12 periods):** Newton needs **1.8 iterations on average versus 41.9 for PGD**, about 24× fewer. But in most periods it ends at a slightly worse objective value.

**Why does Newton lose accuracy?** The inverse Hessian has very large eigenvalues, so the Newton step shoots far outside the simplex. The Euclidean projection then snaps the solution to a vertex (a corner solution), and the next step projects back to the same corner. PGD takes small steps and can "crawl" along the simplex faces to the true minimum. Smaller Newton step sizes (β = 0.1 … 0.005) did not fix this, so the problem is geometric, not a tuning issue. Natural fixes would be interior-point methods or a reduced Newton step.

![PGD vs Newton overview](figures/pgd_vs_newton_overview.png)

![Convergence curve](figures/convergence_curve.png)

**Wealth simulation:** a 1.5M ILS portfolio over 12 periods, using real historical returns and a deliberately high fee of 5% of turnover:

| Scenario | Final value (ILS) | Total fees (ILS) |
|---|---|---|
| Theoretical, zero costs | 6,068,272 | 0 |
| Projected GD (λ = 0.05) | **5,660,184** | 178,401 |
| Newton's Method | 5,187,273 | 210,272 |
| Naive (ignores costs, pays them) | 4,961,339 | 601,486 |

Taking transaction costs into account inside the objective cut fees by about 70% and ended about 700K ILS ahead of the naive strategy.

![Wealth simulation](figures/wealth_simulation.png)

![Fees per period](figures/wealth_simulation_2.png)

## Limitations

- Expected returns per period (μ_t) are simulated with Gaussian noise around the historical mean. A real system would forecast them.
- The fee level and λ are illustrative, not calibrated to a real broker.
- Quasi-Newton (BFGS) and interior-point methods are natural next steps.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook portfolio_optimization.ipynb
```

The notebook downloads the data itself with `yfinance` (internet connection needed).

## References

- Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance.
- Boyd, S. & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Nocedal, J. & Wright, S. (2006). *Numerical Optimization*. Springer.
- Lobo, M., Fazel, M. & Boyd, S. (2007). *Portfolio Optimization with Linear and Fixed Transaction Costs*.
