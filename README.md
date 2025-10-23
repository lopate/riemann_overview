# PyRiemann Hurricane Position Regression

A small example project implementing a Riemannian regression pipeline inspired by the attached paper (2411.18339v2).

This project uses pyriemann to compute covariance matrices from multivariate timeseries (e.g., atmospheric variables along storm tracks), maps them to a tangent space, then trains a scikit-learn regressor (Ridge by default) to predict hurricane latitude/longitude.

Structure
- src/pyriemann_hurricane/: library code
- examples/: training and prediction scripts using synthetic data
- tests/: pytest unit tests

Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the example training script:

```bash
python examples/train.py
```

Notes
- This is a minimal, reproducible scaffold. Replace the synthetic data loader with your real NetCDF/CSV loader.
- The implementation uses pyriemann; for large datasets prefer incremental covariance estimators or batching.
