# GPU pandas on AMD: hipDF + ROCm XGBoost

Notebook: [`rocm-df-hipdf.ipynb`](rocm-df-hipdf.ipynb). NVIDIA version: [`../cuda-df-gtc-2025`](../cuda-df-gtc-2025/gtc-cuda-pandas.md).

The same Ames house-price workflow as the CUDA notebook, on AMD Instinct GPUs with
[ROCm-DS](https://rocm.docs.amd.com/projects/rocm-ds/en/latest/):

| NVIDIA | AMD |
|---|---|
| RAPIDS cuDF | hipDF (`amd-hipdf`), a port of cuDF: still `import cudf` / `%load_ext cudf.pandas` |
| XGBoost `device="cuda"` | ROCm XGBoost (`amd_xgboost`), also `device="cuda"` (HIP backend) |
| `nvidia-smi` | `amd-smi` / `rocm-smi` |

## Setup (ROCm 7.2.3)
- AMD Instinct GPU: hipDF supports gfx90a (MI210/MI250), gfx942 (MI300X/MI325X), gfx950 (MI350X/MI355X);
  ROCm XGBoost lists MI300X, MI325X, MI355X. Ubuntu 24.04, Python 3.10–3.12.
- In a fresh environment (do not mix RAPIDS and ROCm-DS packages):

```bash
conda create -n rocm-ds python=3.12 -y && conda activate rocm-ds
export ROCM_HOME=/opt/rocm
pip install "mlflow>=3" scikit-learn matplotlib
pip install amd-hipdf==3.0.0 --extra-index-url=https://pypi.amd.com/rocm-7.2.3/simple
pip install amd_xgboost==3.2.0 --extra-index-url=https://pypi.amd.com/rocm-7.2.3/simple
```

Change `rocm-7.2.3` in the index URL to your ROCm version, and check AMD's
[hipDF](https://rocm.docs.amd.com/projects/hipDF/en/latest/install/INSTALL.html) and
[XGBoost](https://rocm.docs.amd.com/projects/xgboost/en/latest/install/install.html) install pages for matching pins.
Don't `pip install xgboost` from PyPI afterwards: it replaces the ROCm build.

ROCm-DS is early access; AMD does not recommend it for production yet.
The notebook falls back to the CPU when no AMD GPU is found.
