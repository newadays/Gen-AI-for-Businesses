# GPU pandas on NVIDIA: cuDF + XGBoost (GTC 2025, updated December 2026)

Notebook: [`cuda-df-gtc2025.ipynb`](cuda-df-gtc2025.ipynb). AMD version: [`../rocm-df-hipdf`](../rocm-df-hipdf/README.md).

Predicts Ames house prices with unchanged pandas code that runs on the GPU through `cudf.pandas`,
and trains XGBoost on the GPU with `device="cuda"`.

## Setup
- Any NVIDIA GPU (T4/L4 is plenty), e.g. on Vertex AI Workbench.
- RAPIDS 26.10: `pip install "cudf-cu12==26.10.*"` for a CUDA 12 driver, or `-cu13` for CUDA 13.
  Install one suffix only. CUDA 11 is no longer supported.
- `pip install "xgboost>=3.1" "mlflow>=3" scikit-learn matplotlib`

The notebook falls back to the CPU when there is no GPU, so it runs anywhere.

## What changed in the December 2026 update
- Install cell moved to RAPIDS 26.10 (`-cu12`/`-cu13`); the old cell mixed `-cu11` and `-cu12` wheels.
- Text columns are now actually converted to categories: `select_dtypes("string")` matched
  nothing on pandas 2.x, and missing values are `NaN`, not `""`.
- `Order` and `PID` (row IDs) are no longer used as features; the unneeded `StandardScaler` is gone.
- Baseline is timed on CPU and GPU side by side instead of hand-written comments.
- MLflow 3: `mlflow.xgboost.log_model(name=...)` with params, metrics and a signature; the model is
  loaded from `model_info.model_uri` instead of a hard-coded `mlruns/0/<run_id>/...` path.
- Steps 6 and 7 are now implemented: native categorical features, a 5-fold randomized
  hyperparameter search, and a final score on the held-out test set
  (R² 0.909 → 0.934 on CPU, MAE about $13k).
- New "Scale it up" cell: a group-by on 2.9M rows to see the GPU's lead on larger data.
