# Corrected explanation experiment
From the repository root in the original PyG environment (with Captum installed), run:

    python experiments/run_xai_corrected.py

Outputs: results/xai_corrected/. Historical results are preserved. The separate 70/15/15 split uses all held-out patients, chooses tau by validation F1 then AUC then smaller tau, and saves split IDs and patient-level attributions. Fidelity and deletion/insertion use training medians for continuous features and modes for categorical features. Stability applies Gaussian noise only to continuous features plus one valid categorical substitution per trial; this is a mixed perturbation stress test, not a local derivative. Individual categories remain valid, not necessarily joint clinical plausibility. IG uses a whole-graph batch wrapper; its continuous interpolation may still pass through fractional categorical values, a limitation of standard IG on scalar codes. Data-associated feature overlap is not clinical validation. Script syntax checked; runtime not tested here because PyG/Captum unavailable. Do not use historical tables as corrected results.
