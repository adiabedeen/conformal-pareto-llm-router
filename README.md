# conformal-pareto-llm-router

**Distribution-Free Multi-LLM Inference Optimization via Compositional Conformal Risk Control and Scalarized Pareto Routing**

An M.Tech AI/ML research and engineering repository combining:
1. **Compositional Conformal Risk Control (CRC)** for distribution-free finite-sample risk guarantees across multi-tier LLM cascades.
2. **Augmented Chebyshev + Primal-Dual Lagrangian Routing** to balance quality, cost, and latency under online budget constraints.
3. **Evaluation & Statistical Testing** using 2D dominated hypervolume and paired bootstrap confidence intervals.

## Repository Layout

- `configs/`: Model pool definitions (`model_pool.yaml`) and experiment hyperparameters (`experiment_pareto.yaml`).
- `docs/methodology.md`: Problem formulation, CRC bound, and online dual update equations.
- `src/cplr/`: Core package (`schemas.py`, `embeddings/`, `predictors/`, `optimization/`, `execution/`, `evaluation/`).
- `experiments/run_benchmark_simulation.py`: Reproducible calibration, evaluation, hypervolume, and bootstrap benchmark runner.
- `tests/test_conformal_and_pareto.py`: Unit tests for CRC calibration and primal-dual budget updates.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python experiments/run_benchmark_simulation.py
```
