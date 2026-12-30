# Separating pain episodes from care seeking: a QSP model of imatinib and hydroxyurea in sickle cell anemia

Code, frozen inputs and results for a quantitative systems pharmacology study of hypothetical
add-on imatinib in adults with sickle cell anemia already taking hydroxyurea. The study asks how
far a change in *medically attended crises*, the endpoint trials record, can diverge from a change
in the *underlying rate of painful episodes*, and which measurements would tell the two apart.

The analysis is a simulation. It uses published group summaries, public trial records and virtual
patients. No individual clinical records, identifiable information or biospecimens were used, and
nothing here supports prescribing imatinib, a dose, or a trial.

## What is here

| Path | Contents |
|---|---|
| `src/` | The model: exposure, erythroid dynamics, episode and attendance processes, endpoints, priors, virtual population |
| `tests/` | Unit and replication tests |
| `publication/results/` | Frozen simulation outputs, including the locked inputs recorded in `results/lock.json` |
| `publication/evaluation/` | Comparisons against published cohorts and the historical MSH reconstruction |
| `publication/inputs/` | Extracted published aggregates with their provenance |
| `publication/assay/` | Band 3 assay design calculations |
| `publication/refit/`, `revised/` | Calibration rerun, posterior draws and the virtual population |
| `publication/REPRODUCE.md` | How to repeat the analysis, and what each study distinction means |
| `publication/ANALYSIS_PLAN.md`, `EVALUATION_PLAN.md` | The plans frozen before the full run |
| `publication/*_DIAGNOSTIC.md`, `MSH_LABORATORY.md` | Post hoc diagnostics, labelled as such |
| `verify_publication.R`, `verify_public_diagnostics.R` | Independent recalculation of the endpoints in R |
| Root `*.py` | Run, replay, summarize, evaluate, diagnose and plot scripts |

Manuscript text is deliberately not included in this repository.

## Reproducing the analysis

```
pip install -r requirements.txt     # pinned versions in tested_versions.txt
python verify_package.py            # file hashes, internal links and locked inputs
python -m pytest tests              # unit and replication tests
python run_publication.py           # full run; hours, writes to publication/results
python replay_publication.py        # replay frozen results without rerunning the model
```

Read `publication/REPRODUCE.md` first. The original run combined NumPy 2.5.2 with SciPy 1.15.3,
outside the stated compatibility range of that pair, so the calibration and all 7,020 cohort pairs
were repeated with NumPy 2.3.5, and Base R 4.5.1 recalculated the endpoints independently.

## Status

A manuscript reporting this analysis is in preparation. This repository is the reproducibility
record that accompanies it; results here are frozen and should not be edited in place.

## License

Code is released under the MIT License (`LICENSE`). Data, results and figures are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Published aggregates reproduced in
`publication/inputs/` remain under the terms of their original sources, which are recorded with
their provenance in `source_register.csv`.

## Citation

See `CITATION.cff`.
