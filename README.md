# Parallel Monte Carlo Risk Engine

A high-performance computing project in Python that combines **quantitative finance** with **parallel computing**.

## Features
- European and Asian (path-dependent) call option pricing under Geometric Brownian Motion
- Validation against the Black-Scholes closed-form price, with 95% confidence intervals
- Multi-asset portfolio **VaR / CVaR** using correlated returns (Cholesky decomposition)
- Parallelism with `multiprocessing`, with independent random streams via `numpy.random.SeedSequence`
- Benchmark: pure Python vs multi-process scaling

## How to run
```bash
pip install -r requirements.txt
python mc_engine.py --paths 1000000 --workers 8 --benchmark
```

## Sample output
```
Black-Scholes European call (analytic): 8.4909
MC European  : 8.4325 +/- 0.0589 (95% CI)  | error vs BS: 0.0584
MC Asian     : 3.6890 +/- 0.0287 (95% CI)
200,000 paths x 252 steps on 4 workers: 0.74s

Portfolio (on 1,000,000) 10-day 99% VaR: 63,912 | CVaR: 73,728
```

## How it works
1. Simulate thousands of random stock price paths (GBM model).
2. Compute the option payoff on each path, average it, and discount it to today's value.
3. Check the result against the Black-Scholes formula.
4. Simulate correlated portfolio returns to estimate VaR and CVaR.
5. Split the simulations across CPU cores, since each path is independent.

## Concepts used
Monte Carlo simulation, GBM, risk-neutral pricing, standard error, VaR/CVaR, data parallelism, Amdahl's law.

## Future work
GPU version (CuPy / Numba CUDA), MPI (mpi4py) across nodes, antithetic variates for variance reduction, option Greeks.