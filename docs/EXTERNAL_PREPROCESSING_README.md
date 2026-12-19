# External preprocessing correction

Two original scripts, `experiments/run_external.py` and `experiments/run_external_stats.py`, fit the baseline StandardScaler on MinMax-transformed Cleveland data but applied it to raw external inputs. Both now transform external data with the Cleveland-fitted MinMax scaler first (`Xe_s`), then the Cleveland-fitted StandardScaler. No external observations fit either scaler. Bootstrap and deployment scripts calling `fit_and_score` inherit the correction.

## Executed verification
`python experiments/audit_external_preprocessing.py --baselines-only` was executed successfully for LR and RF across all three external cohorts and five seeds. Outputs are in `results/external_corrected_baselines_only/`. The audit reproduces the buggy path as a diagnostic, checks the corrected transformation against direct standardization of raw inputs, and exports patient predictions, source splits and locked thresholds, per-seed metrics, ensemble calibration, decision curves and source-target metrics. Source sensitivity thresholds are selected separately per seed, not tuned externally. Summary standard deviations use pandas sample SD; legacy tables use population SD.

## Original backend follow-up
From the repository root in the original PyG environment run:

```
python experiments/audit_external_preprocessing.py
```

This independent audit selects the graph threshold on Cleveland validation only, then scores external cohorts. It exports paired AUC tests and conditional patient-bootstrap intervals as well as the above files. It is a new protocol, not an exact reproduction of the historical fixed-tau analysis. The full GCN mode was NOT executed in the current environment because PyG is unavailable. Use original PyG; the historical dense fallback assumes 13 nodes.

For legacy fixed-tau external analyses (now consistently scaled), run `python experiments/run_external.py`, `python experiments/run_external_stats.py`, `python experiments/run_external_bootstrap.py --pooled`, and `python experiments/run_deployment.py` in the original environment, then regenerate affected tables/figures. Historical fixed tau remains exploratory because it was selected using internal outer-fold results. These legacy commands overwrite historical result files; archive them first. New audit writes separate outputs.

The existing historical tables and figures have NOT been overwritten or declared corrected. Exact full GCN evaluation, paired sensitivity and net-benefit uncertainty analyses, and manuscript updates remain pending. The original-backend nested internal results supplied by the user are included under `results/nested_pyg` without modification.
