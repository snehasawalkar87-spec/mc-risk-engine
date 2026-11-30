"""Parallel Monte Carlo Risk Engine
- European & Asian call option pricing under Geometric Brownian Motion
- Validation against Black-Scholes closed form
- Multi-asset portfolio VaR / CVaR (correlated returns via Cholesky)
- Parallel speed-up benchmark (multiprocessing)
"""
import argparse
import time
from math import erf, exp, log, sqrt
from multiprocessing import Pool, cpu_count

import numpy as np

BATCH = 50_000  # paths per batch, keeps memory bounded


# ----------------------------- Finance maths -----------------------------
def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def black_scholes_call(S, K, T, r, sigma):
    d1 = (log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return S * norm_cdf(d1) - K * exp(-r * T) * norm_cdf(d2)


# ----------------------------- Option pricing -----------------------------
def _price_chunk(args):
    """Simulate n paths; return sums needed for mean and std error."""
    S, K, T, r, sigma, n, steps, seed = args
    rng = np.random.default_rng(seed)
    dt = T / steps
    drift = (r - 0.5 * sigma**2) * dt
    vol = sigma * sqrt(dt)
    s_eu = s_eu2 = s_as = s_as2 = 0.0
    done = 0
    while done < n:
        m = min(BATCH, n - done)
        z = rng.standard_normal((m, steps))
        paths = S * np.exp(np.cumsum(drift + vol * z, axis=1))
        eu = np.maximum(paths[:, -1] - K, 0.0)
        asi = np.maximum(paths.mean(axis=1) - K, 0.0)
        s_eu += eu.sum(); s_eu2 += (eu**2).sum()
        s_as += asi.sum(); s_as2 += (asi**2).sum()
        done += m
    return s_eu, s_eu2, s_as, s_as2, n


def price_options(S, K, T, r, sigma, n_paths, steps=252, workers=1, seed=42):
    """Split n_paths across workers; independent RNG streams via SeedSequence."""
    seeds = np.random.SeedSequence(seed).spawn(workers)
    base, extra = divmod(n_paths, workers)
    jobs = [(S, K, T, r, sigma, base + (i < extra), steps, seeds[i]) for i in range(workers)]
    if workers == 1:
        parts = [_price_chunk(jobs[0])]
    else:
        with Pool(workers) as p:
            parts = p.map(_price_chunk, jobs)
    tot = np.sum(parts, axis=0)
    N = tot[4]
    disc = exp(-r * T)

    def stats(s, s2):
        mean = s / N
        var = s2 / N - mean**2
        return disc * mean, disc * sqrt(var / N)

    return stats(tot[0], tot[1]), stats(tot[2], tot[3])


def price_pure_python(S, K, T, r, sigma, n_paths, steps=252, seed=1):
    """Naive pure-Python baseline (for benchmark comparison only)."""
    import random
    random.seed(seed)
    dt = T / steps
    drift, vol = (r - 0.5 * sigma**2) * dt, sigma * sqrt(dt)
    tot = 0.0
    for _ in range(n_paths):
        s, acc = S, 0.0
        for _ in range(steps):
            s *= exp(drift + vol * random.gauss(0, 1))
            acc += s
        tot += max(s - K, 0.0)
    return exp(-r * T) * tot / n_paths


# ----------------------------- Portfolio VaR -----------------------------
def _var_chunk(args):
    mu, cov_chol, weights, value, horizon, n, seed = args
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, len(mu)))
    rets = mu * horizon + sqrt(horizon) * z @ cov_chol.T
    return value * (rets @ weights)  # P&L per scenario


def portfolio_var(mu, cov, weights, value=1_000_000, horizon=10 / 252,
                  n=2_000_000, conf=0.99, workers=1, seed=7):
    chol = np.linalg.cholesky(cov)
    seeds = np.random.SeedSequence(seed).spawn(workers)
    base, extra = divmod(n, workers)
    jobs = [(mu, chol, weights, value, horizon, base + (i < extra), seeds[i])
            for i in range(workers)]
    if workers == 1:
        pnl = np.concatenate([_var_chunk(j) for j in jobs])
    else:
        with Pool(workers) as p:
            pnl = np.concatenate(p.map(_var_chunk, jobs))
    var = -np.percentile(pnl, (1 - conf) * 100)
    cvar = -pnl[pnl <= -var].mean()
    return var, cvar


# ----------------------------- CLI / benchmark -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Parallel Monte Carlo Risk Engine")
    ap.add_argument("--paths", type=int, default=1_000_000)
    ap.add_argument("--steps", type=int, default=252)
    ap.add_argument("--workers", type=int, default=cpu_count())
    ap.add_argument("--benchmark", action="store_true", help="run scaling benchmark")
    a = ap.parse_args()

    S, K, T, r, sigma = 100.0, 105.0, 1.0, 0.06, 0.2
    bs = black_scholes_call(S, K, T, r, sigma)
    print(f"Black-Scholes European call (analytic): {bs:.4f}")

    t = time.perf_counter()
    (eu, eu_se), (asi, asi_se) = price_options(S, K, T, r, sigma, a.paths, a.steps, a.workers)
    dt = time.perf_counter() - t
    print(f"MC European  : {eu:.4f} +/- {1.96*eu_se:.4f} (95% CI)  | error vs BS: {abs(eu-bs):.4f}")
    print(f"MC Asian     : {asi:.4f} +/- {1.96*asi_se:.4f} (95% CI)")
    print(f"{a.paths:,} paths x {a.steps} steps on {a.workers} workers: {dt:.2f}s")

    # Portfolio VaR demo (3 assets)
    mu = np.array([0.08, 0.06, 0.10])
    vols = np.array([0.18, 0.12, 0.25])
    corr = np.array([[1, .4, .6], [.4, 1, .3], [.6, .3, 1]])
    cov = np.outer(vols, vols) * corr
    w = np.array([0.5, 0.3, 0.2])
    var, cvar = portfolio_var(mu, cov, w, workers=a.workers)
    print(f"\nPortfolio (on 1,000,000) 10-day 99% VaR: {var:,.0f} | CVaR: {cvar:,.0f}")

    if a.benchmark:
        print("\n--- Scaling benchmark ---")
        n_small = 20_000
        t = time.perf_counter(); price_pure_python(S, K, T, r, sigma, n_small, a.steps)
        py = (time.perf_counter() - t) / n_small * a.paths
        print(f"Pure Python (extrapolated to {a.paths:,} paths): {py:.1f}s")
        base = None
        w_list = sorted({1, 2, 4, a.workers})
        for w_ in w_list:
            t = time.perf_counter()
            price_options(S, K, T, r, sigma, a.paths, a.steps, w_)
            el = time.perf_counter() - t
            base = base or el
            print(f"workers={w_:<2} time={el:6.2f}s speedup={base/el:4.2f}x "
                  f"vs-pure-python={py/el:6.0f}x")


if __name__ == "__main__":
    main()