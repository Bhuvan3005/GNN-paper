# Study inputs

Run `python tools/prepare_data.py` from the repository root. For offline preparation, download the [UCI Heart Disease archive](https://archive.ics.uci.edu/static/public/45/heart+disease.zip) separately and run `python tools/prepare_data.py --archive path/to/heart.zip`.

The script reads heart-disease.names and the four processed cohorts (Cleveland, Hungarian, Switzerland and VA) into data_external/. It reconstructs Heart_disease_cleveland_new.csv from the 303 processed Cleveland rows in source order. The following rules reproduce the supplied derivative exactly.

- Subtract one from cp and slope.
- Replace four missing ca values with zero.
- Map thal codes 3, 6 and 7 to 1, 2 and 3 respectively. Assign both missing values to 1.
- Set target to 1 for any positive disease grade and 0 otherwise.

These fixed replacements reproduce the internal study input. External evaluation uses the original processed files. All six SHA-256 digests must match reference/data_sha256.json before writing. Existing differing files are preserved. Run python run_all.py --check-only to recheck local inputs and imports.

Credit the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) and follow the source terms. Raw data and individual predictions are excluded from Git.
