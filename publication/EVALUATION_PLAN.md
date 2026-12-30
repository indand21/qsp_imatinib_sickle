# Evaluation criteria for the adult HU model and the paired assay

Version 1, 29 December 2026 UTC. This is a local analysis amendment written after inspection of the earlier simulations, Paule, Hebert, Tayo, Quinn and the published MSH results. It is neither a prospective trial registration nor a blind evaluation of those sources. The original [model analysis plan](../MODEL_ANALYSIS_PLAN.md) remains unchanged. The context of use for this amendment is prioritization of measurements for research. No clinical regimen will be selected.

## Evidence roles and model development

Paule month 6 remains calibration for the three HU amplitudes and Quinn for baseline survival. Preserve the previous fit as a comparator. Correct the conversion from production of hemoglobin mass to the number of released cells by allowing cell hemoglobin to track changing cell volume. Keep the constant concentration of hemoglobin per cell volume as a testable approximation. Examine feedback and delayed release separately. A production or residence function beyond this correction must be marked as an assumption unless identifiable from a development cohort. Check positivity, mass balance at baseline, direct dose withdrawal and restart response, sensitivity to integration step and effects of applying holds.

Seek adult cohorts with observations at more than one HU exposure or time. Prefer absolute reticulocyte counts (ARC) with Hb, MCV, dose and withdrawal timing. Keep only one extraction per underlying cohort and assign a single role per outcome. Use the previously viewed Tayo low-dose on-treatment MCV data for dose-response development if needed. Its off-treatment trajectories then become same-study diagnostics. Use Hebert for a descriptive ARC comparison. Do not fit any MSH outcome. Evaluate the corrected model without adjustment on any newly located, unrelated adult cohort with usable baseline, dose, timing and follow-up. Identify mixed age, heterogeneous dose or follow-up cohorts separately. Do not pool percentage reticulocytes with absolute counts, individual data with cohort summaries, or changes with unpaired levels.

## Screening criteria

These research tolerances are analyst choices intended to flag material discrepancies. They are not clinical acceptability bounds. Keep the signed error, observation, estimate, available denominator and data limitations for each comparison. Compare means with means and medians with medians. Report conditional 90% simulation intervals for cohort summaries wherever a sample size is known. Such intervals quantify finite cohort variation under the model and cannot repair selection bias.

| Check | Criterion for a compatible point estimate |
|---|---|
| ARC during and after HU | Within 25% of the observed level, with the direction of change reproduced for reported changes of at least 10% |
| MCV, Hb, HbF, absolute neutrophils, platelets | Absolute error at most 5 fL, 1 g/dL, 3 percentage points, 1 × 10⁹/L and 25% of the observed platelet count, respectively |
| MSH randomized-phase crisis rates | Both medians and their ratio within 25% of reference, HU below placebo |
| MSH time from randomization to first and second crisis | Each arm and event order within 25% of the reported Kaplan–Meier median |
| MSH dose attainment | End-of-study HU prescription at 35 mg/kg/day within 10 percentage points of observed share. Distinguish all randomized from those with a known last dose |
| MSH acute chest syndrome | Risk by arm within 10 percentage points. This check is partly informed by historical assumptions |
| Observed HU holds | For an evaluable first toxicity hold, time to first measured ARC ≥80 × 10⁹/L after a low count (<80 with Hb <9 g/dL) within 14 days of observed median and probability of recovery by day 28 within 15 percentage points. Censor at last assessable time. Report the number with eligible holds, competing deaths and transfusions separately |

Mark unobserved endpoints, incompatible estimands and unreached medians as unevaluable. For recovery, distinguish biochemical recovery from restarting drug and record interval censoring between lab visits. Use measured dose histories for conditional laboratory predictions only. Evaluate predicted dose attainment with a separate forward policy simulation. Use the randomized period only. Death censors in historical time-to-crisis comparisons. Present competing risks separately for the proposed add-on analysis. A failed domain stays visible and prevents a clinical interpretation even when the joint simulation target is frequent. A descriptive benchmark cannot replace independent prospective evaluation.

## Laboratory analysis

Within donors, require usable vehicle and positive controls in each matrix. Match the same donor, visit and time. Measure extracellular total and free parent drug separately and correct cell-associated amounts for extracellular carryover. Compare vehicle-normalized phospho-Band 3/total Band 3 at common **measured free** exposure, with a paired donor contrast and donor-level resampling. Analyze oxygen-gradient deformability as a separate functional outcome. Evaluate out-of-donor prediction error against zero, flat and linear alternatives, assay range and sensitivity to measurement error. Flag extrapolation, no exposure overlap, inadequate quantification and weak identification. Set analytical criteria and donor precision targets before using measured data. Use synthetic measurements only for software checks. An assay signal will not be translated directly into a clinical effect.
