# MetaCaDI: A Meta-Learning Framework for Causal Discovery from Multiple Environments with Unknown Interventions

[![Paper](https://img.shields.io/badge/PMLR-UAI_2026-blue.svg)](https://proceedings.mlr.press/v337/ong26a.html)

Official implementation of **MetaCaDI**, presented at the **42nd Conference on Uncertainty in Artificial Intelligence (UAI 2026)**.

**Hans Jarett Ong**¹ · **Yoichi Chikahara**² · **Tomoharu Iwata**²  
¹ *Nara Institute of Science and Technology (NAIST)* · ² *NTT Communication Science Laboratories*

---

## Repository Structure

Here is an overview of the key files and directories in this repository:

```text
.
├── generate_data.py                       # Main script to generate synthetic and SERGIO datasets.
├── replace_with_gp.py                     # Script to generate GP-based SCM data.
├── replace_with_linear_gaussian.py        # Script to generate Linear Gaussian data.
├── utils.py                               # Utility functions used across scripts.
├── metrics.py                             # Scripts for calculating evaluation metrics.
│
├── # --- MetaCaDI (Our Model & MAML Variants) ---
├── metacadi_base.py                       # MetaCaDI-Analytical (our proposed model).
├── metacadi_intv_maml.py                  # Variant: MetaCaDI-I-MAML.
├── metacadi_full_maml.py                  # Variant: MetaCaDI-IO-MAML.
├── metacadi_complete_maml.py              # Variant: MetaCaDI-Full-MAML.
├── run_metacadi_experiments.py            # Main script to run hyperparameter search for MetaCaDI models.
├── train_single_trial_metacadi.py         # Worker script for a single trial of MetaCaDI.
│
├── # --- Structural Ablations ---
├── metacadi_ablations.py                  # Definitions for structural ablations (1A-C, 2A-C).
├── run_ablation_study.py                  # Script to run the structural ablation study.
├── train_ablation.py                      # Worker script for ablation training.
│
├── # --- Scalability Experiments ---
├── run_scalability_experiment.py          # Script to run scalability tests across different graph sizes.
│
├── # --- Baseline Models & Evaluation (Single-Task Protocol) ---
├── run_baseline_experiments_single_task.py # Main script to run DCDI, IGSP, and JCI-PC baselines.
├── baseline_dcdi.py / evaluate_dcdi_single_task.py     # DCDI-G baseline & evaluation.
├── baseline_igsp.py / evaluate_igsp_single_task.py     # UT-IGSP baseline & evaluation.
├── baseline_jcipc.py / evaluate_jcipc_single_task.py   # JCI-PC baseline & evaluation.
│
├── # --- BaCaDI Sequential Baseline ---
├── get_results_sequential.py              # Script to run the sequential BaCaDI baseline.
└── bacadi_sequential_worker.py            # Worker script for sequential BaCaDI evaluation.
```

---

## Dependencies and Setup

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

Rename the `eval` directory inside the `bacadi` repository to `experiments`:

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

Install Python dependencies:

```bash
pip install -e .
pip install -r requirements.txt
pip install ./CausalDiscoveryToolbox/
pip install ./gputil
conda install -c conda-forge libstdcxx-ng
```

Install R dependencies (required for JCI-PC):

```bash
chmod +x ./install_R.sh
sudo ./install_R.sh

Rscript -e 'install.packages(c("energy", "kernlab", "RSpectra"), repos="https://cloud.r-project.org")'
Rscript -e 'install.packages("https://cran.r-project.org/src/contrib/Archive/kpcalg/kpcalg_1.0.1.tar.gz", repos=NULL, type="source")'
```

⚠️ **Note:** Remember to modify the path in `bacadi/baselines/jci/pc.R` to point to your `pc_wrapper.R`.

Return to the root:

```bash
cd ..
```

---

## How to Run the Code

All commands should be run from the root of the project directory.

---

### Step 0: Data Generation

This step generates the synthetic (Linear Gaussian, GP) and SERGIO datasets.  

```bash
conda activate metacadi
python generate_data.py --n_nodes 20 --num_envs 20 --n_sergio 20 --n_er_gp 20 --n_linear 20
```

---

### Step 1: Run MetaCaDI and MAML Variants

This script runs the hyperparameter search for our proposed models in parallel across available GPUs.

```bash
conda activate metacadi
# Example: Run 100 trials for the full MAML model on all datasets using 8 workers
python run_metacadi_experiments.py --model_type full_maml --num_trials 100 --max_workers 8
```

**Note:** Include the `--linear_gaussian` flag if you are evaluating on Linear Gaussian datasets to enable I-CPDAG metrics.

---

### Step 2: Run Baseline Experiments (DCDI, IGSP, JCI-PC)

This script runs the baseline models on all datasets found in the data directory using the strictly harder single-task protocol.

```bash
conda activate metacadi
# Example: Run IGSP and JCI-PC using 16 workers
python run_baseline_experiments_single_task.py --baselines igsp jcipc --workers 16
```

---

### Step 3: Run BaCaDI Sequential Baseline

Evaluate the BaCaDI model using a sequential adaptation process.

```bash
conda activate metacadi
# Use --config fast for a quick functionality test, or omit for a full run
python get_results_sequential.py --config default
```

---

### Step 4: Run Structural Ablation Studies

This evaluates the architectural ablations (1A-C, 2A-C) based on the best configurations found during the main MetaCaDI runs.  
**Note:** Step 1 must be completed first.

```bash
conda activate metacadi
python run_ablation_study.py --max_workers 4 
```

---

### Step 5: Run Scalability Experiments

Tests MetaCaDI performance across varying graph sizes.  
You must generate the scaled data first, then run the experiment.

```bash
conda activate metacadi
python run_scalability_experiment.py --generate_only
python run_scalability_experiment.py --run_d 30
```

---

# Licence 
This repository is licensed under NTT License. See "NTTSoftwareLicenseAgreement.txt" for details.
