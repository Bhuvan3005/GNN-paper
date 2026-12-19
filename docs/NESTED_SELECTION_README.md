# Nested correlation-threshold evaluation

## Status
The `results/nested_dense` results were actually computed on the supplied 303-patient CSV in a CPU environment with Python 3.13.5, PyTorch 2.10.0 and scikit-learn 1.8.0. The original PyTorch Geometric package was unavailable and could not be installed. The explicitly optional dense backend computes the same symmetric normalized unweighted GCN equation with self-loops, but differs in initialization implementation, floating-point operations and software environment. These results are a separate reimplementation, not exact PyG verification. The original data and original results remain intact. The default script path uses the original PyG implementation, not the fallback.

## Run in your original environment
From the extracted RDT-GCN folder, using the environment that ran your original experiments:

```
python experiments/run_nested_selection.py
```

Outputs are saved in `results/nested_pyg/`. For the alternative dense backend in a compatible CPU environment, set `RDT_DENSE_BACKEND=1` before running. This writes to `results/nested_dense/`. The script resumes completed folds from those folders; use a fresh output folder (move the existing one away) for a fresh run. Do not mix results from different environments in a single output folder.

## Method
- 5 stratified outer folds for each seed (42, 7, 123), with 15% of the outer training partition reserved for inner validation.
- Fit the scaler and graph on inner training only; train each candidate tau in [0.05, 0.10, 0.15, 0.20, 0.30] (the grid in the supplied run_sensitivity.py).
- Use the original architecture, epochs, early stopping, optimizer, and threshold search. Choose tau by maximum inner-validation F1, then validation AUC, then smallest tau. Retain the selected checkpoint and its inner-validation decision threshold. No outer performance is used to select a candidate. This rule was chosen for the new experiment, not prospectively registered in the original study.
- Score the held-out partition for the selected candidate and separately for fixed tau=0.15 as a diagnostic, not a confirmatory estimate for that historically selected value.
- Rerun all six supplied baseline configurations with matching outer/inner splits. Compute approximate Nadeau-Bengio corrected paired tests with ratio 0.25 (outer partition convention); Holm within metric and across all 42 tests. McNemar is secondary, per seed, with no training-overlap adjustment. No equivalence or noninferiority claim is supported by these tests.
- All other historical hyperparameters remain fixed; independent provenance of those settings is not established. This addresses tau selection in the implemented procedure, not all possible historical model selection bias. Independent confirmation is still valuable.

## Outputs
- candidate_validation.csv: 75 candidate validation results
- fold_metrics.csv: 120 outer-fold metrics (8 model variants × 15 folds)
- oof_predictions.csv: 7,272 patient predictions (8 variants × 3 seeds × 303 patients)
- split_membership.csv: exact train/validation/test indices
- summary.csv: all seven metrics, mean and population SD (same convention as supplied code)
- corrected_tests.csv: approximate corrected tests and unadjusted 95% intervals
- mcnemar_secondary.csv: exact McNemar tests by seed
- pooled_metrics.csv: one pooled metric row per model per seed
- metadata.json: execution environment and protocol

Checks passed: every fold has 303 unique patient memberships, every model/seed has 303 unique held-out predictions, and every selected tau and decision threshold matches the validation-only rule.

## Additional audit findings
The uploaded pipeline uses `nn.BCEWithLogitsLoss()` without a `pos_weight` or sample weights despite manuscript wording 'class-weighted' or 'balanced'. The graph helper calls NetworkX minimum_spanning_tree with its default algorithm (Kruskal), not explicit Prim. Verify and correct the manuscript descriptions, or rerun with the intended implementations. The ZIP's sensitivity script lists five tau candidates, while the latest manuscript mentions seven; reconcile the actual grid. External-cohort, explanation and other ablation analyses have not been rerun in this package. Do not replace all historical tables or submit as an exact reproduction before running the native backend and reconciling the relevant downstream analyses.
