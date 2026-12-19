"""Check experiment packaging without running any training code."""
import ast
import importlib
import tempfile
from pathlib import Path

import run_all


def main():
    stages = run_all.PRIMARY + run_all.REVIEWER + run_all.HISTORICAL + run_all.EXTRAS
    seen = set()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory) / "study"
        run_all.populate(work)
        for name, script, dependencies, *_ in stages:
            if name in seen or set(dependencies) - seen:
                raise ValueError(f"Invalid stage order or duplicate stage: {name}")
            seen.add(name)
            if not (work / "experiments" / script).is_file():
                raise FileNotFoundError(script)
        for path in work.rglob("*.py"):
            ast.parse(path.read_bytes(), filename=str(path))
    for module in ("pipeline", "patient_graph", "conv_variants", "_fastauc",
                   "tools.audit_results", "tools.reviewer_report", "tools.make_current_figures"):
        importlib.import_module(module)
    print(f"Checked {len(seen)} stages and imported the research and reporting modules.")


if __name__ == "__main__":
    main()
