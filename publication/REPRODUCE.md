# Reproducing the QSP analyses

This supplement accompanies the Interdisciplinary Medicine Research Article on pain episodes and care seeking in adult sickle cell anemia. Its archived simulation outputs are the source for the reported results. Simulated person histories are virtual data. The archive contains public aggregate extracts and no individual patient or laboratory donor records.

## Contents and provenance

- [Analysis plan](ANALYSIS_PLAN.md), [evaluation plan](EVALUATION_PLAN.md), [model description](MODEL_SUPPLEMENT.md) and the unchanged [simulation lock](results/lock.json).
- [Public inputs and extraction notes](inputs/README.md), [source audit](REFERENCES.md), simulation scripts, figure scripts and focused software tests.
- [Archived simulations and summaries](results/), [public comparison outputs](evaluation/), [refit checks](refit/) and the numerical [Band 3 assay planning calculations](assay/RESOLUTION.md).
- The numerical files, computational source and locked plans are copied byte for byte from the source review package. This archive omits the earlier manuscript, institutional request materials, prospective laboratory worksheets, synthetic workflow demonstrations, pre-rendered figures, caches and unrelated legacy reports. A small number of retained background notes are adapted to resolve paths to assets included in this supplement.

The source review package has SHA-256 digest
16b3b86fc955316710f94b0591ee5a49243e0d358f2b8279055b4c7d65bf2448.
The included SHA256SUMS file covers every file in this supplement except itself. The verification script also checks the 21 files fixed by the simulation lock. Use a trusted copy of the archive before executing code.

## Software and version check

The original calculation used CPython 3.12.4, NumPy 2.5.2, SciPy 1.15.3, pandas 2.3.3, joblib 1.5.2 and ArviZ 0.23.4 on 64-bit Windows. NumPy 2.5.2 was outside that SciPy release's supported range. The full compatible repeat used NumPy 2.3.5 with the same interpreter and SciPy. Start with the [compatible direct requirements](requirements.txt) or consult the [full inventory](tested_versions.txt) from a separate locally staged 37-distribution test environment. Base R 4.5.1 provided independent arithmetic checks. Full compatible and original results were checked on the same computer. A fresh installation from a package repository and other platforms were not tested.

The archived [full comparison report](results/compatible_full.json) covers all 7,020 paired simulations and 17 tables. Both stored risk histories reproduced byte for byte. The maximum absolute difference was 2.84e-13 and the comparison tolerance was 1e-10. Counts and classifications matched exactly. The [selected replay](results/compatible_replay.json) and [refit comparison](refit/compatible_check.csv) report separate checks. Numerical reproducibility does not establish clinical validity.

## Verify and rerun

Preserve a pristine extraction. Run all commands from the root of a disposable second extraction. In a shell with Python 3.12 and R available, begin here:

    python verify_package.py
    python -m venv .venv

Activate the environment using the usual shell command for the platform. On Windows PowerShell use `.\.venv\Scripts\Activate.ps1`. Install and validate the pinned direct dependencies:

    python -m pip install -r publication/requirements.txt
    python -m pip check

The following commands check the supplied source and archived results. The R endpoint script rewrites its report, so use a disposable extraction.

    python -m pytest -q -p no:cacheprovider
    python replay_publication.py --jobs 2 --all-variants
    Rscript verify_publication.R publication/results
    Rscript verify_public_diagnostics.R

To recalculate reports from the archived arm-level results and regenerate figures:

    python summarize_publication.py
    python audit_primary.py
    Rscript verify_publication.R publication/results
    python plot_publication.py
    python plot_assay.py

The main figure script writes six files in each of PDF, PNG and TIFF formats under publication/figures. The Band 3 script writes the supplementary planning figure in the same directory. Fonts and graphics libraries can change rendering and binary contents.

Run a brief simulation in an unused folder before a full repeat. These rehearsal outputs are solely for software verification.

    python run_publication.py --mode smoke --out rehearsal --jobs 2
    python summarize_publication.py --out rehearsal
    Rscript verify_publication.R rehearsal
    python replay_publication.py --results rehearsal --jobs 2

For a full independent calculation, use new output folders. This can take several hours. The refit verifies the archived fit. The simulation still reads the archived frozen inputs.

    python refit_publication.py --out recheck_fit
    python run_publication.py --mode main --out replication --jobs 6
    python summarize_publication.py --out replication
    Rscript verify_publication.R replication
    python audit_primary.py --out replication
    python compare_publication.py replication --out full_report.json

The primary run contains 2,400 model draws across two seed sequences. Each draw compares two policies in the same virtual cohort of 2,000 adults. The archive holds 4,800 primary arm records, 9,240 additional arm records and 7,020 paired rows. The extra rows comprise 4,000 matched structural comparisons, 600 additional cohort replications and 20 numerical checks. Common random numbers support paired comparisons. The first 100 primary draws in each seed sequence are the matched references. The scripts check the first-stage Monte Carlo precision rules. If directed by the precision report, repeat with --mode extend in the same new replication folder and regenerate summaries. The archived result did not require an extension.

## Additional diagnostic analyses

These commands write into the disposable extract. The historical MSH event and dosing comparison runs for 91 weeks. The separate laboratory analysis compares week 10 with late observations using week 90, week 104 and last-visit conventions. The attendance analysis uses 200 matched primary draws to simulate 400 additional comparisons outside the frozen 7,020 pairs. It uses an aggregate ELIPSIS estimate for an exploratory comparison. The Band 3 calculations explore modeled signal scale, kinetic bounds and precision under hypothetical variability. They contain no donor measurements.

    python evaluate_public.py
    python evaluate_kinshasa.py
    python evaluate_msh.py
    python diagnose_msh_transfer.py
    python diagnose_msh_counts.py
    python diagnose_msh_labs.py
    python check_forward_calibration.py
    python mechanism_diagnostics.py
    python evaluate_attendance.py --jobs 2
    python band3_kinetics.py
    python assay_resolution.py
    Rscript verify_public_diagnostics.R

The original study procedures are recorded in the locked plans. The retrospective diagnostics and subsequent reviews are labeled in the [model description](MODEL_SUPPLEMENT.md) and the accompanying manuscript. This supplement includes materials for peer review. The authors should approve the files, software licensing and release rights before public deposit.
