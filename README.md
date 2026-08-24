# MetaCaDI: A Meta-Learning Framework for Causal Discovery from Multiple Environments with Unknown Interventions

[![Paper](https://img.shields.io/badge/PMLR-UAI_2026-blue.svg)](https://proceedings.mlr.press/v337/ong26a.html)

Official implementation of **MetaCaDI**, presented at the **42nd Conference on Uncertainty in Artificial Intelligence (UAI 2026)**.

**Hans Jarett Ong**¹ · **Yoichi Chikahara**² · **Tomoharu Iwata**²  
¹ *Nara Institute of Science and Technology (NAIST)* · ² *NTT Communication Science Laboratories*

---

## Repository Structure

Here is an overview of the key files and directories in this repository:

```
.
├── store/                          # Contains pre-generated datasets for convenience.
│
├── generate_data.py                # Script to generate all synthetic and SERGIO datasets.
├── utils.py                        # Utility functions used across scripts.
├── metrics.py                      # Scripts for calculating evaluation metrics.
│
├── # --- MetaCaDI (Our Model & Ablations) ---
├── metacadi_base.py                # MetaCaDI-Analytical (our proposed model).
├── metacadi_intv_maml.py           # Ablation: MetaCaDI-I-MAML.
├── metacadi_full_maml.py           # Ablation: MetaCaDI-IO-MAML
├── run_metacadi_experiments.py     # Main script to run hyperparameter search for MetaCaDI models.
├── train_single_trial_metacadi.py  # Worker script called by run_metacadi_experiments.py for a single trial.
│
├── # --- Baseline Models & Evaluation ---
├── run_baseline_experiments.py     # Main script to run all baselines (DCDI, IGSP, JCI-PC).
├── get_results_bacadi.py           # Script to run and evaluate the BaCaDI baseline.
│
├── baseline_dcdi.py                # DCDI-G baseline script.
├── evaluate_dcdi.py                # Evaluation script for DCDI-G results.
│
├── baseline_igsp.py                # UT-IGSP baseline script.
├── evaluate_igsp.py                # Evaluation script for UT-IGSP results.
│
├── baseline_jcipc.py               # JCI-PC baseline script.
└── evaluate_jcipc.py               # Evaluation script for JCI-PC results.
```

---

## Dependencies and Setup

This project depends on **BaCaDI** and **Differentiable-DAG-Sampling**.

### 1. Differentiable-DAG-Sampling Setup

Our model uses the `probabilistic_dag_model` module from the Differentiable-DAG-Sampling library.

Clone the repository:

```bash
git clone https://github.com/sharpenb/Differentiable-DAG-Sampling.git
```

Copy the required module into the root of this project directory:

```bash
cp -r Differentiable-DAG-Sampling/probabilistic_dag_model/ .
```

---

### 2. Environment Setup (BaCaDI)

The data generation script and several baselines depend on the BaCaDI library.

Clone the repository:

```bash
git clone https://github.com/haeggee/bacadi.git
```

Rename the `eval` directory inside the bacadi repository to `experiments`:

```bash
mv bacadi/eval bacadi/experiments
```

Set up the Conda environment named `metacadi`:

```bash
cd bacadi
conda env create --name metacadi --file environment.yml
conda activate metacadi
```

(Optional) Build `jaxlib` from source if needed:

```bash
# python ./jax_source_code/build/build.py
# pip install ./jax_source_code/dist/jaxlib-0.1.70-cp38-none-manylinux2010_x86_64.whl
```

Install dependencies:

```bash
pip install -e .
pip install -r requirements.txt
pip install ./CausalDiscoveryToolbox/
pip install ./gputil
conda install -c conda-forge libstdcxx-ng
```

Install R dependencies:

```bash
chmod +x ./install_R.sh
sudo ./install_R.sh
Rscript -e 'install.packages(c("energy", "kernlab", "RSpectra"), repos="https://cloud.r-project.org")'
Rscript -e 'install.packages("https://cran.r-project.org/src/contrib/Archive/kpcalg/kpcalg_1.0.1.tar.gz", repos=NULL, type="source")'
```

> ⚠️ Remember to modify the path in `bacadi/baselines/jci/pc.R` to point to your `pc_wrapper.R`

Return to the root:

```bash
cd ..
```

---

## How to Run Models

All commands should be run from the root of the `AAAI-Code-Appendix` directory.

---

### Step 0: Data Generation (Optional)

This step generates the synthetic and SERGIO datasets used for training and evaluation.

If you use the pre-generated data in the `store/` directory, you can skip this step.

Command:

```bash
conda activate metacadi
python generate_data.py [ARGUMENTS]
```

**Arguments:**

| Argument        | Type   | Default     | Description |
|-----------------|--------|-------------|-------------|
| `--n_nodes`     | int    | 20          | Number of nodes in the generated graphs. |
| `--query_size`  | int    | 10          | Support size for the meta-learning generation tasks. |
| `--num_envs`    | int    | 20          | Total number of environments to generate (1 observational + N-1 interventional). |
| `--n_sergio`    | int    | 20          | Number of SERGIO datasets to generate. |
| `--n_sf_gp`     | int    | 0           | Number of Scale-Free (SF) GP-based datasets to generate. |
| `--n_er_gp`     | int    | 20          | Number of Erdős-Rényi (ER) GP-based datasets to generate. |
| `--difficulty`  | str    | asymmetric  | For GP data, affects function complexity and noise. Choices: `easy`, `medium`, `hard`, `asymmetric`. |
| `--seed_offset` | int    | 0           | Seed offset for generation, allowing for creating different datasets. |
| `--clear_store` | flag   | -           | If set, deletes the contents of the `./store` directory before running. |

---

### Step 1: Run MetaCaDI and Ablations

This script runs the hyperparameter search for our proposed models in parallel across available GPUs.

Command:

```bash
conda activate metacadi
python run_metacadi_experiments.py --model_type <model_name> [ARGUMENTS]
```

**Example:**

```bash
# Run 100 trials for the full MAML model on all datasets, using 8 workers
python run_metacadi_experiments.py --model_type full_maml --num_trials 100 --max_workers 8
```

**Arguments:**

| Argument         | Type   | Default            | Description |
|------------------|--------|--------------------|-------------|
| `--model_type`   | str    | *Required*         | Model to run. Choices: `base`, `intv_maml`, `full_maml`, `all`, or a `+`-separated list (e.g., `base+full_maml`). |
| `--num_trials`   | int    | 200                | Number of random hyperparameter trials to run per dataset, per model. |
| `--dataset_dir`  | str    | `store/`           | Directory containing the `.pk` dataset files. |
| `--results_dir`  | str    | `results/parallel_search/` | Parent directory to save all experiment results. |
| `--max_workers`  | int    | 90                 | Max number of parallel processes (and GPUs) to use. |
| `--timeout`      | int    | 3600               | Timeout in seconds for a single training job. |
| `--skip_sid`     | flag   | -                  | If set, skips SID/SHD metric calculations during evaluation. |

---

### Step 2: Run Baseline Experiments (DCDI, IGSP, JCI-PC)

This script runs the baseline models on all datasets found in the data directory.

Command:

```bash
conda activate metacadi
python run_baseline_experiments.py [ARGUMENTS]
```

**Example:**

```bash
# Run only the igsp and jcipc baselines using 16 parallel workers
python run_baseline_experiments.py --baselines igsp jcipc --workers 16
```

**Arguments:**

| Argument         | Type   | Default   | Description |
|------------------|--------|-----------|-------------|
| `--baselines`    | list   | igsp jcipc dcdi | List of baselines to run. Choices: `dcdi`, `igsp`, `jcipc`. |
| `--data-dir`     | str    | store     | Directory containing the `.pk` dataset files. |
| `--results-dir`  | str    | results   | Directory to save the output CSV files. |
| `--workers`      | int    | 40        | Number of parallel processes to use. |
| `--no-gpu`       | flag   | -         | If set, disables GPU usage for DCDI. |

---

### Step 3: Run BaCaDI Baseline

Command:

```bash
conda activate metacadi
python get_results_bacadi.py [ARGUMENTS]
```

**Example:**

```bash
# Run BaCaDI using the fast configuration for a quick test
python get_results_bacadi.py --config fast
```

**Arguments:**

| Argument      | Type   | Default | Description |
|---------------|--------|---------|-------------|
| `--config`    | str    | default | Configuration to use. `default` for full run, `fast` for quick test. |

---
