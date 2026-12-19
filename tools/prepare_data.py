"""Prepare hash-verified study inputs from the UCI Heart Disease ZIP."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
INTERNAL = "Heart_disease_cleveland_new.csv"


def cleveland(raw):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow("age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal target".split())
    for row in csv.reader(raw.decode("ascii").splitlines()):
        row[11] = "0" if row[11] == "?" else row[11]
        row[12] = {"3.0": "1", "6.0": "2", "7.0": "3", "?": "1"}[row[12]]
        values = [float(x) for x in row]
        values[2] -= 1
        values[10] -= 1
        values[13] = int(values[13] > 0)
        writer.writerow(format(x, "g") for x in values)
    return output.getvalue().encode("utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local UCI ZIP instead of downloading")
    args = parser.parse_args()
    source = args.archive
    if source is None:
        with urlopen(URL, timeout=60) as response:
            source = io.BytesIO(response.read())
    expected = json.loads((ROOT / "reference/data_sha256.json").read_text())
    with ZipFile(source) as archive:
        files = {name: archive.read(Path(name).name) for name in expected if name != INTERNAL}
    files[INTERNAL] = cleveland(files["data_external/processed.cleveland.data"])
    for name, data in files.items():
        if hashlib.sha256(data).hexdigest() != expected[name]:
            raise SystemExit(f"Unexpected SHA-256 for {name}")
        path = ROOT / name
        if path.exists() and path.read_bytes() != data:
            raise SystemExit(f"Refusing to overwrite a different file at {path}")
    for name, data in files.items():
        path = ROOT / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            with path.open("xb") as out:
                out.write(data)
    print(f"Verified {len(files)} study files.")


if __name__ == "__main__":
    main()
