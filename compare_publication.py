"""Compare two complete publication runs with a common design and random streams.

This checks computational agreement, not reproducibility on new participants.
It accepts reordered arms, checks identity before arithmetic, and never rewrites
a simulation. The environment fields describe this comparison process. Run it
in the same environment as the repeated simulation and record versions separately.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy

from run_publication import BASE, hashes, read

ARM_KEY = ("batch", "draw", "variant", "replica", "arm")
RAW = {"primary.csv": ARM_KEY, "sensitivity.csv": ARM_KEY,
       "incidence_batch1.csv": ("arm", "person"), "incidence_batch2.csv": ("arm", "person")}
SUMMARY = ("batch_diagnostics", "event_accounting", "initial_precision", "nested_variation",
           "observation_analysis", "outcome_distribution", "paired_changes", "paired_endpoints",
           "precision", "r_checks", "sensitivity_summary", "slope_diagnostic", "thresholds")
TOLERANCE = 1e-10


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def align(df, key):
    if len(df) == 0 or not df.columns.is_unique:
        raise ValueError("Empty table or duplicate column")
    if key:
        cols = list(key)
        if df[cols].isna().any().any() or df.duplicated(cols).any():
            raise ValueError("Missing or duplicate identity")
        return df.sort_values(cols).reset_index(drop=True)
    return df.reset_index(drop=True)


def compare_table(original, repeated, key=()):
    """Absolute tolerance only. No rounding of floating point values or missing data."""
    if set(original) != set(repeated) or len(original) != len(repeated):
        raise ValueError("Changed columns or row count")
    a, b = align(original, key), align(repeated, key)
    changed, max_error, float_fields, changed_cells = [], 0., 0, 0
    for col in a:
        x, y = a[col], b[col]
        if not x.isna().equals(y.isna()):
            raise ValueError("Missingness differs for " + col)
        if col in key or not pd.api.types.is_float_dtype(x.dtype):
            pd.testing.assert_series_equal(x, y, check_exact=True, check_dtype=True)
            continue
        if not pd.api.types.is_float_dtype(y.dtype):
            raise ValueError("Numeric type changed for " + col)
        float_fields += 1
        left = x.dropna().to_numpy()
        right = y.dropna().to_numpy()
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("Unexpected nonfinite value in " + col)
        errors = np.abs(left - right)
        err = float(np.max(errors, initial=0.))
        if err > TOLERANCE:
            raise ValueError(f"Excess error in {col}, maximum {err:.5g}")
        max_error = max(max_error, err)
        if err > 0:
            changed.append(col)
            changed_cells += int(np.count_nonzero(errors))
    return dict(rows=len(a), columns=len(a.columns), floating_fields=float_fields,
                exact_fields=len(a.columns)-float_fields, changed_float_fields=changed,
                changed_float_cells=changed_cells, max_abs_error=max_error)


def check_lock(original, repeated):
    left, right = (json.loads((p/"lock.json").read_text(encoding="utf-8"))
                   for p in (original, repeated))
    setup = {k: v for k, v in left.items() if k not in ("python", "platform")}
    if (setup != {k: v for k, v in right.items() if k not in ("python", "platform")}
            or left["hashes"] != hashes()):
        raise ValueError("Design, input digests or options changed")
    if (left["n"], left["primary_per_seed"], left["matched_per_seed"],
            len(left["seeds"]), len(left["options"])) != (2000, 1200, 100, 2, 20):
        raise ValueError("Expected the completed full-scale publication design")
    if any((d/"extension.csv").exists() for d in (original, repeated)):
        raise ValueError("The reported run has no precision extension")
    return left, right


def compare_runs(original, repeated):
    if original.samefile(repeated):
        raise ValueError("Use two different simulation directories")
    left, right = check_lock(original, repeated)
    files = {**RAW, **{name+".csv": (ARM_KEY[:-1] if name == "paired_endpoints" else ())
                       for name in SUMMARY}}
    counts = {"primary.csv": 4800, "sensitivity.csv": 9240, "incidence_batch1.csv": 4000,
              "incidence_batch2.csv": 4000, "paired_endpoints.csv": 7020, "r_checks.csv": 433}
    tables = {}
    for name, key in files.items():
        x, y = original/name, repeated/name
        if x.samefile(y):
            raise ValueError("Same file used twice for " + name)
        a, b = read(x), read(y)
        if name in counts and len(a) != counts[name]:
            raise ValueError("Incorrect number of rows in " + name)
        if key == ARM_KEY and len(a.columns) != 87:
            raise ValueError("Expected all 87 arm columns")
        if name == "r_checks.csv" and not (a["pass"].eq(True).all() and b["pass"].eq(True).all()):
            raise ValueError("R verification failed")
        if name == "precision.csv" and not (a.adequate.iloc[0] and b.adequate.iloc[0]):
            raise ValueError("Review the stopping rule before comparison")
        comparison = compare_table(a, b, key)
        tables[name] = dict(original_sha256=digest(x), repeated_sha256=digest(y), **comparison)
    environment = dict(python=platform.python_version(), platform=platform.system(),
                       numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)
    return dict(comparison_environment=environment, original_python=left["python"],
                repeated_python=right["python"], repeated_platform=right["platform"],
                same_design=True, locked_input_files=len(left["hashes"]),
                policy="Same missingness, exact text, integers, booleans and keys, absolute float tolerance only",
                tolerance=TOLERANCE, pairs=(counts["primary.csv"]+counts["sensitivity.csv"])//2,
                arm_values=sum(tables[n]["rows"]*tables[n]["columns"] for n in ("primary.csv", "sensitivity.csv")),
                max_abs_arm_error=max(tables[n]["max_abs_error"] for n in ("primary.csv", "sensitivity.csv")),
                max_abs_error=max(r["max_abs_error"] for r in tables.values()),
                tables=tables, passed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repeated", type=Path, help="Separate completed run with summaries, audit and R checks")
    parser.add_argument("--original", type=Path, default=BASE/"results")
    parser.add_argument("--out", type=Path, help="Optional unused JSON filename for the comparison")
    args = parser.parse_args()
    result = compare_runs(args.original, args.repeated)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "tables"}, indent=2))
