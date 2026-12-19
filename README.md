# RDT-GCN

Research code for **When Accuracy Saturates: A Feature-Node Graph Representation for Deployable and Transportable Clinical Risk Models**.

This repository contains the original PyTorch Geometric implementation, experiment scripts and aggregate reference results for the UCI Heart Disease study. It supports internal nested selection, external validation, paired uncertainty estimation, explanation analysis and minimum spanning tree (MST) checks. The models are for research only. Non-significant differences do not establish equivalence or clinical utility.

## Citation

*When Accuracy Saturates: A Feature-Node Graph Representation for Deployable and Transportable Clinical Risk Models*. 15 December 2026 (date supplied by the repository owner). [Companion code by Bhuvan Nayak and Kanniga Devi R](https://github.com/Bhuvan3005/GNN-paper).

The title follows the archived study materials. The publication venue, author byline and DOI have yet to be independently verified. When citing this implementation, include the Git commit used.

## Installation

Use 64-bit Python 3.13.2, the version recorded for the Windows 11 rerun. Run the following from a terminal.

```sh
git clone https://github.com/Bhuvan3005/GNN-paper.git
cd GNN-paper
python -m venv .venv
```

On Linux, use `python3.13` to create the environment if necessary. Activate it in PowerShell with `.\.venv\Scripts\Activate.ps1` or in Bash with `source .venv/bin/activate`.

```sh
python -m pip install -r requirements-tested.txt
python -m pip check
```

The pinned file records direct dependencies. Transitive dependencies can vary by platform. The broader ranges in `requirements.txt` are provided for alternative environments. Use the pinned versions for comparison with the archived results.

## Data and installation checks

```sh
python tools/prepare_data.py
python run_all.py --check-only
python -m tools.check_package
python run_all.py --scope primary --plan
```

The first command retrieves the [UCI Heart Disease archive](https://archive.ics.uci.edu/dataset/45/heart+disease), reconstructs the 303-row Cleveland input and verifies all six files against [the recorded SHA-256 hashes](reference/data_sha256.json). For offline use, run `python tools/prepare_data.py --archive path/to/heart.zip`. See [data preparation](docs/DATA.md) for the fixed recodings and missing-value replacements. The remaining commands check the environment, experiment files and execution plan without training.

## Reproduction

Choose one command from the table. Each starts a separate run and trains models. The larger scopes repeat the primary analyses.

| Command | Analyses |
| --- | --- |
| `python run_all.py --scope primary` | Five primary stages using the original PyG backend |
| `python run_all.py --scope reviewer` | Primary stages and seven [follow-up analyses](docs/REVIEWER_EXPERIMENTS.md) |
| `python run_all.py --scope all` | Reviewer scope plus historical experiments and diagnostics |
| `python run_all.py --scope all --extras` | All 43 stages including supplementary exploratory work |

Each run writes to a new `runs/<run-id>/` directory. Check `stage_status.json`, `environment.json`, `logs/` and `report/REPORT.md`. Inspect `report/paper_value_comparison.csv` for individual manuscript comparisons. A nonzero exit warrants investigation before interpreting the outputs. Keep raw inputs, predictions and `return_for_review.zip` private.

To audit an existing run without training, replace RUN_ID below with the directory name. For a run that includes historical outputs, append `--historical-results runs/RUN_ID/historical/results`.

```sh
python tools/audit_results.py --results runs/RUN_ID/primary/results --report reports/RUN_ID
```

## Reference results and limitations

The [archived audit](reference/rerun_summary.json) reports matches for 252 transcribed values from main Tables 1, 2, 8 and 9, 5,828 aggregate cells and 20 headline checks. All 11 integrity checks passed. The audit evaluates saved outputs against the supplied references. It cannot establish that a fresh training run will give identical values.

- [Current references](reference/current/) are comparison targets. The audit uses the printed precision for [manuscript values](reference/paper_cells.csv) and an absolute tolerance of 0.00005 for aggregate comparisons.
- [Historical snapshots](reference/historical/) yielded 1,143 matches, 120 differences and 27 missing-column entries. Older formatting scripts and exploratory diagnostics can reflect earlier versions of the analysis.
- Exact generating artifacts are unavailable for the historical matched inductive comparator, matched latency, independent missing-data and loss-convention experiments, and some fold records. Later diagnostics use their own documented protocols.
- Floating-point ties and package versions may affect numerical comparisons. See the [table coverage map](reference/paper_coverage.csv) and [reproducibility notes](docs/REPRODUCIBILITY.md).

## License

The [MIT license](LICENSE) covers the code. Please cite the original UCI dataset and observe its distribution terms.
