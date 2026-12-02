# Formal Methodology: Compositional Conformal Pareto Routing

## 1. Constrained Multi-Objective Optimization
Let $\mathcal{X}$ denote incoming prompt queries and $\mathcal{M} = \{m_1, \dots, m_K\}$ denote a heterogeneous pool of $K$ language models ordered by increasing capability and inference cost. For a routing/cascading policy $\pi$, let $\ell(y, \hat{y}_{\pi(x)}) \in [0, 1]$ denote task loss (e.g., $1 - \text{exact\_match}$ or normalized error), $C(x, \pi(x))$ denote monetary cost, and $L(x, \pi(x))$ denote response latency.

We formulate the risk-constrained optimization problem:
$$\min_{\pi} \; \mathbb{E}_{x \sim \mathcal{P}}\big[\lambda_c C(x, \pi(x)) + \lambda_l L(x, \pi(x))\big] \quad \text{s.t.} \quad \mathbb{E}_{(x, y) \sim \mathcal{P}}\big[\ell(y, \hat{y}_{\pi(x)})\big] \le \alpha$$

## 2. Compositional Conformal Risk Control (CRC)
Given an exchangeable calibration set $\mathcal{D}_{\text{cal}} = \{(x_i, y_i)\}_{i=1}^n$ and non-conformity scores $u_{i,k} \in \mathbb{R}$ measuring uncertainty prior to escalating from tier $k$ to tier $k+1$, we select threshold vector $\boldsymbol{\tau} \in \mathbb{R}^{K-1}$ minimizing expected cascade cost while satisfying the finite-sample Conformal Risk Control bound:
$$\frac{n}{n+1}\hat{R}_n(\boldsymbol{\tau}) + \frac{B}{n+1} \le \alpha$$
where $B$ is the upper bound on loss $\ell$ (default $B = 1.0$). Under exchangeability of $\mathcal{D}_{\text{cal}} \cup \{(x_{n+1}, y_{n+1})\}$, this yields distribution-free finite-sample risk control on unseen queries.

## 3. Online Primal-Dual Budget Adaptation
When per-query or rolling budget targets drift online, `PrimalDualParetoRouter` combines Augmented Chebyshev scalarization with projected subgradient ascent on Lagrangian multiplier $\lambda_t \ge 0$:
$$\lambda_{t+1} = \max\big(0,\; \lambda_t + \eta (c_t - \beta)\big)$$
where $c_t$ is realized cost at step $t$ and $\beta$ is the target per-query budget.
