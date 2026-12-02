# CO₂ mineralization model code

This archive contains the model source code, synthetic experiment workflows, PHREEQC model decks, and run instructions for the manuscript. The scripts generate their numerical inputs and outputs locally. The PHREEQC decks are executable model configurations. The PHREEQC program and thermodynamic database are separate dependencies.

## Installation

Use Python 3.12. Run the commands below from the extracted archive root, preferably in a fresh virtual environment.

```text
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install the pinned dependencies.

```text
python -m pip install -r requirements.txt
python weight_study/check_likelihood.py
```

The last command checks the isotope likelihood against direct normal-density calculations using synthetic draws. It prints a discrepancy and exits with an error if the check fails.

## Model implementations

- `weight_study/run_weight.py` implements the dual-path forward response, sampling mixture, and F/H/U/A inversions in the paired sampling experiment. Input parameters, shared noise, and both integration sets are generated from the recorded seeds. `weight_study/PROTOCOL.md` preserves the original experiment settings.
- `observation_design/model.py`, `experiment.py`, and the two integration modules implement the baseline and perturbed reduced models, synthetic observations, and Bayesian integration used in the observation-set study.
- `historical/base_model/model.py` and `integration.py` are the reduced-model modules used by `reference/recompute_inversion.py`. The latter implements the single-path comparator and the two numerical integration sets for the PHREEQC benchmark.

## Synthetic experiments

```text
python weight_study/run_weight.py --output-dir runs/weight_study
python observation_design/simulate.py --output-dir runs/observation_design
python observation_design/summarize.py --run-dir runs/observation_design
python observation_design/paired_refine.py --run-dir runs/observation_design
python observation_design/component_ablation.py --run-dir runs/observation_design
```

The paired experiment writes generated observations, posterior predictions, summaries, and paired comparisons into the specified output directory. The observation-design run generates all six conditions, including baseline selection, prior sensitivity, and perturbation screening and confirmation. It can resume from its own checkpoints. For a smaller baseline-only run, use `--task baseline --context 0` and a separate output directory. Full observation design and perturbation runs are CPU-intensive. The summarizer uses the completed checkpoints in its run directory. Refined WG versus WCG comparisons require contexts 0, 2, and 4, and component comparisons require contexts 2 and 3.

## PHREEQC reference and paired inversions

Obtain the PHREEQC 3.8.6-17100 command-line program and the matching `phreeqc.dat` from the [USGS PHREEQC distribution](https://www.usgs.gov/software/phreeqc-version-3). Substitute full local paths in the commands below. Use new output directories.

```text
python reference/run_forward.py --phreeqc "/path/to/phreeqc" --database "/path/to/phreeqc.dat" --output-dir runs/forward
python reference/recompute_inversion.py --forward-dir runs/forward --write-dir runs/reference
python phreeqc_paired/run_paired.py runs/forward runs/paired
```

The forward runner executes the 48 archived input decks, checks carbon mass balance, and exports the time series and case index required by both inversion workflows. The reference inversion regenerates eight noisy observation sets per case and recalculates the single- and dual-path estimates. The paired inversion builds the 12 fast/slow path pairs and evaluates F, H, U, and K, followed by the integration and time-alignment checks.

A small engine and input check can be run with `--case R0_v1_k0.003_flux` and a separate output directory. For the 48-cell grid check, use `--grid-check` with another output directory. The two inversion commands require the full 48-case run. On Windows, set the PHREEQC path to the command-line executable, typically `phreeqc.exe`.
