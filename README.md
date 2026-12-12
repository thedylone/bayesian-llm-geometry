# Quantifying the Geometry of Concepts: A Two-Stage Bayesian Framework

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thedylone/bayesian-llm-geometry/blob/main/notebooks/run_full_pipeline.ipynb)

This codebase provides the tools to systematically evaluate and extract the geometric structure (linear vs. circular) of representations in Large Language Models (LLMs). It includes the mathematical derivations and implementations for our Bayesian Model Comparison (BMC) framework and the Sparse Circular Autoencoder (SCAE).

## 📁 Repository Structure

- `src/`: Core Python modules.
  - `bmc/`: Implementations of the linear and circular generative models, Expectation-Maximization (EM) algorithm, and Laplace approximation.
  - `sae/`: Architecture and training loops for the standard SAE and our novel SCAE.
  - `data/`: Utilities for synthetic data generation and LLM activation extraction, loading, and preprocessing.
  - `vis/`: Visualization utilities for plotting manifolds, training curves, and evaluation metrics.
- `scripts/`: Executable pipeline scripts for end-to-end reproduction of the paper's experiments.
  - `config.py`: Centralized configuration file for hyperparameters and paths.
- `notebooks/`: End-to-end Google Colab runner (`run_full_pipeline.ipynb`).
- `figures/`: Output directory where generated plots and evaluation metrics are saved.

---

## 💻 Compute Resources & Requirements

To fully reproduce the experiments detailed in the paper, the following compute resources are recommended:

- **Hardware:**
  - 1x NVIDIA A100, L4, or V100 GPU (Minimum 16GB VRAM) for extracting Llama-3-8B-Instruct activations and training the autoencoders.
  - Standard multi-core CPU (e.g., 8+ cores, 16GB+ RAM) for the BMC

- **Execution Time:**
  - **Data Extraction:** ~15 minutes.
  - **BMC Fitting:** ~1 minute.
  - **SAE/SCAE Training:** ~2 minutes per concept (K=10 features, 5000 epochs).

- **Storage:** < 200 MB of disk space for saving data, models, and figures. 5 GB for Python packages and dependencies.

---

## ☁️ Running on Google Colab

Click the **Open in Colab** badge above (or open [`notebooks/run_full_pipeline.ipynb`](notebooks/run_full_pipeline.ipynb) in Colab) to run the full LLM + synthetic pipeline end to end:

1. Select a GPU runtime (`Runtime → Change runtime type → L4` or `A100` recommended for Llama-3-8B).
2. Add your HuggingFace token (with access to `meta-llama/Meta-Llama-3-8B-Instruct`) as a Colab Secret named `HF_TOKEN`, or enter it when prompted.
3. Toggle options in Step 0 (`USE_GOOGLE_DRIVE`, `RUN_LLM_PIPELINE`, `RUN_SYNTHETIC_PIPELINE`, `RUN_ABLATIONS`, `INSTALL_LATEX`) and run all cells. Outputs are persisted to Google Drive and bundled into `bayesian_llm_geometry_outputs.zip`.

---

## ⚙️ Installation

1. Clone this repository and navigate to the root directory:

```bash
git clone https://github.com/thedylone/bayesian-llm-geometry.git
cd bayesian-llm-geometry

```

2. Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
pip install -e .

```

**Note on Llama 3:** To run the real LLM experiments, you must request access to the Llama-3-8B-Instruct weights via HuggingFace and provide your HuggingFace token. You must agree to the Meta Llama 3 Community License Agreement.

---

## 🚀 Running the Framework Pipeline

The pipeline is split into logical steps housed within the `./scripts` directory. Execute them in the following order from the repository root.

### Step 1: Data Preparation

You can run the framework on synthetic data or extract actual activations from Llama 3.

`01_extract_activations.py` extracts the activations from the LLM and saves them in a structured format for downstream analysis.

`02_generate_synthetic.py` generates synthetic datasets with known linear and circular structures for validation.

`02a_generate_synthetic_multiple.py` generates multiple synthetic datasets at once.

`03_process_activations.py` processes the extracted activations by subtracting template means (if available) and PCA reducing the data.


### Step 2: Bayesian Model Comparison (BMC)

Fit the linear and circular generative models via MAP EM and compute the Bayes Factor via full-Hessian Laplace approximation (with $O(2)$ orbit-volume and mode-counting corrections) as well as BIC.

```bash
python scripts/04_run_bmc.py
python scripts/05_plot_bmc.py
```

Useful flags on `04_run_bmc.py` and `04a_run_bmc_synthetic_multiple.py`:
- `--noise {isotropic,diagonal}`: isotropic ($\sigma^2 I$, default) or per-dimension diagonal noise.
- `--s0 FLOAT`: prior scale for location parameters (default: standard deviation along PC1).
- `--force`: recompute even when up-to-date cached results exist.

`04a_run_bmc_synthetic_multiple.py` runs BMC across multiple synthetic datasets and summarises mean ± SD log Bayes Factors across seeds.

### Step 3: Train Sparse Autoencoders

Train both the standard SAE (unit-norm decoder columns) and the Sparse Circular Autoencoder (SCAE, orthonormal $W_k^\top W_k = I_2$ subspaces with learned gain $g_k$), with per-coordinate L1 regularisation and dead-atom resampling.

```bash
python scripts/06_train_sae.py
python scripts/07_plot_sae.py
```

Useful flags on `06_train_sae.py` and `06a_train_sae_synthetic_multiple.py`:
- `--l1-coeff FLOAT`: L1 sparsity weight (divided by ambient dimension $m$, default `0.6`).
- `--activation {relu,topk}` and `--k-active INT`: ReLU + L1 (default) or fixed-$L_0$ TopK activation.
- `--cv-folds INT` (`06_train_sae.py`): when $\ge 2$, runs template-grouped (or random for synthetic data) $k$-fold cross-validation and stores `sae_held_out` / `scae_held_out`.
- `--force`: retrain even when up-to-date cached results exist.

`06a_train_sae_synthetic_multiple.py` trains SAE and SCAE across multiple synthetic datasets and summarises `loss`, `mse`, `nmse`, `l1`, and `L0`.

---

## 📊 Reproducibility

The hyperparameters for all experiments are centralised in `scripts/config.py`. Saved BMC and SAE/SCAE results record `results_version` and the run settings (`noise`, `s0`, `num_features`, `l1_coeff`, `activation`, `k_active`, `cv_folds`), so stale caches from older versions or mismatched hyperparameters are recomputed automatically (and rejected by `05_plot_bmc.py` / `07_plot_sae.py`).

## 🧪 Testing

```bash
pip install -e ".[dev]"
pytest
```

GitHub Actions (`.github/workflows/ci.yml`) runs the test suite on Python 3.10 and 3.12 with CPU-only PyTorch on pushes to `main` and pull requests.

## 📝 License & Acknowledgements

- The code in this repository is released under the **MIT License**.
- Usage of the Llama 3 model is subject to the **Meta Llama 3 Community License Agreement**.
