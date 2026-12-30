# Early and late MSH blood counts

## Analysis choice before computing this check

29 December 2026 UTC. This additional diagnostic follows inspection of the trial aggregates, earlier model failures, the frozen publication run and its original [evaluation plan](EVALUATION_PLAN.md). It does not change any calibrated value, endpoint, simulation draw or stopping rule. The two review editions use the same MSH participants. This comparison cannot count as a second independent trial.

### Question and targets

Can one version of the model describe the early and late blood responses in both randomized arms? The main diagnostic is the trajectory of the between-arm difference in absolute reticulocyte count (ARC). Compare the group means at week 10 and at the reported late assessment, then subtract the early HU-minus-placebo contrast from the late one. A positive value means the negative difference narrowed, provided both contrasts remain negative. Retain each component of the comparison. Show the same contrasts for Hb, MCV, ANC and platelets. Evaluate HbF at the late assessment only. Use no end-of-study pooled estimate from other trials.

The [2017 review](https://doi.org/10.1002/14651858.CD002202.pub2) reports means, SDs, sample sizes and between-group differences. The [updated review](https://pmc.ncbi.nlm.nih.gov/articles/PMC9435593/) reports MSH baseline and late summaries. The latter labels the late time as two years. The trial stopped early with a mean of 21 months of follow-up. Some summaries refer to study end. The number randomized is used in several published analyses and need not equal the number with a complete measurement. Do not assume a uniform observed final visit, complete follow-up or availability of paired observations.

### Design and uncertainty

Retain the [historical cohort generator](../evaluate_msh.py) and its 4,000 profiles, 12% assumed withdrawal over the simulated period, no explicit deaths or transfusions, dose escalation, monitoring, laboratory error and count-triggered treatment interruptions. Generate both arms for 104 weeks with identical random streams within profiles. The 91-week historical event analysis remains separate. Compare week 10 (day 70) and week 104 (day 728) scheduled measurements among those still observed. Repeat the late contrast at week 90 (day 630, the fortnightly visit near 21 months) and at the last observed fortnightly visit by week 104 for each profile. The last-visit convention is a timing check. It does not impute outcomes for a fixed visit.

Use the same assay errors as the titration model for Hb, ARC, ANC and platelets. Use underlying MCV and HbF because the model does not generate an assay error for them. Compare simulated and reported means, signed errors and the marker-specific level tolerances in the evaluation plan. Show baseline means separately. For ARC, report whether the direction agrees where the reported relative change is at least 10%. Pooled baseline approximations may leave small arm-specific errors.

Use 2,000 independent trial-sized resamples of virtual participants per arm, retaining repeated measurements within person. For each marker draw the number of observed participants used in the review's forest plot from the eligible profiles at that visit. For the change in the between-arm contrast use the same resampled profiles for both visits from those with both measurements, with the smaller of the two nominal sizes per arm. Preserve the absolute level contrasts among all available participants separately. Show conditional 5th and 95th percentiles. They describe finite sampling within the simulation. Unknown visit overlap and repeated-measure correlations preclude reconstructing a corresponding observed interval for the change in the contrast. No statistical significance or equivalence testing is planned.

### Alternatives

Repeat without selection under the previous cell model, reticulocyte residence proportional to relative cell release within the tested limits, an additional 15% or 30% independent variation at visits, and full adherence to prescribed doses outside treatment interruptions. Preserve the reference population and random streams. Assess the timing pattern even when either level lies inside its tolerance. There is no new tolerance for contrasts. Do not use these data to select a preferred mechanism. Reconstruct the study's laboratory windows, observed dose histories, transfusion dates, holds and recovery under an approved MSH access plan before extending the interpretation.

## Extraction and quality checks

The [input table](inputs/msh_laboratory.csv) gives the reported means, SDs, nominal denominators and sources. See Nevitt et al. for the individual MSH rows for [hemoglobin](https://livrepository.liverpool.ac.uk/3007643/1/Nevitt_et_al-2017-The_Cochrane_Library.pdf#page=80), [MCV](https://livrepository.liverpool.ac.uk/3007643/1/Nevitt_et_al-2017-The_Cochrane_Library.pdf#page=81), [reticulocytes](https://livrepository.liverpool.ac.uk/3007643/1/Nevitt_et_al-2017-The_Cochrane_Library.pdf#page=83), [platelets](https://livrepository.liverpool.ac.uk/3007643/1/Nevitt_et_al-2017-The_Cochrane_Library.pdf#page=84), [neutrophils](https://livrepository.liverpool.ac.uk/3007643/1/Nevitt_et_al-2017-The_Cochrane_Library.pdf#page=76) and [HbF](https://livrepository.liverpool.ac.uk/3007643/1/Nevitt_et_al-2017-The_Cochrane_Library.pdf#page=75). The review uses 152 and 147 for most comparisons and 119 and 120 for late neutrophils. The [diagnostic code](../diagnose_msh_labs.py) reconstructs all 11 HU-minus-placebo estimates and 95% confidence limits to rounding from the nominal group sizes and reported SDs. This arithmetic check does not establish complete ascertainment.

For late outcomes the two review editions agree on means and SDs. For the HU baseline, the review reports Hb of 8.5 g/dL and the [trial overview](https://sickle.bwh.harvard.edu/msh.html) reports 8.4. The extraction preserves 8.5 and the simulation retains the original 8.4 and 8.5 arm inputs. The simulated common baseline means for Hb, ARC and neutrophils were 8.45 g/dL, 326.0 × 10⁹/L and 7.13 × 10⁹/L. The ANC input of 6.8 was a lognormal location before screening. None of these starting values were recalibrated.

## Results



**Figure 3. Contrasts from the same randomized trial.** A. Reported means are solid and simulations are dashed. B. Published confidence intervals use 95% limits. Simulated distributions use the 5th and 95th percentiles of trial-sized means. C. The reported change is the difference of aggregate contrasts. Simulation uses complete profiles across both visits. Lines join the two assessments for readability. No intervening course was observed here.

### Absolute counts and the effect of timing

At week 10 the [simulated HU mean](evaluation/msh_lab_levels.csv) was 249.6 × 10⁹/L versus 194 reported, an overestimate of 28.7%. On placebo the corresponding means were 325.3 and 324. At the nominal two-year visit the model underestimated HU mean ARC (184.6 versus 231) and overestimated placebo (326.6 versus 300). Both late mean errors fell inside the 25% research tolerance. The sign of the time trend in the HU–placebo difference was wrong.

The reported difference narrowed by 61 × 10⁹/L. The model predicted a widening of 66.2 × 10⁹/L using 3,546 profiles with both measurements. With week 90 as the late visit, the widening was 66.1. With last observed visits it was 64.4. In the latter comparison, an early withdrawal can leave a final visit before week 10. The 3,959 people with both measurements have final visits at or after week 10. Last visits are a sensitivity analysis only.

### Arm differences by marker

The [cross-sectional contrasts](evaluation/msh_lab_contrasts.csv) use every profile observed at the indicated visit. Values are HU minus placebo. Counts are in 10⁹/L. Parentheses are 90% conditional simulation intervals. The reported differences are from individual MSH rows, including when the review also reported pooled estimates from other trials.

| Marker | Week 10 reported | Week 10 simulated | Late reported | Week 104 simulated |
|---|---:|---:|---:|---:|
| ARC | −130 | −75.7 (−97.3, −54.2) | −69 | −142.0 (−163.8, −121.2) |
| Hb, g/dL | 0.50 | −0.36 (−0.60, −0.12) | 0.60 | 0.11 (−0.20, 0.41) |
| MCV, fL | 12.3 | 17.2 (14.7, 19.6) | 10.0 | 41.4 (38.3, 44.5) |
| ANC | −1.9 | −1.92 (−2.35, −1.54) | −1.5 | −3.33 (−3.75, −2.89) |
| Platelets | −35 | −94.2 (−121.2, −65.7) | −24 | −164.5 (−191.9, −137.4) |
| HbF, percentage points | — | — | 3.9 | 7.80 (6.81, 8.77) |

The week 10 Hb contrast had the wrong sign. At the late visit, simulated HU mean MCV and HbF were 135.0 fL and 12.9% versus 103 fL and 8.6%. Mean HU neutrophils and platelets at that visit were 3.81 and 298.4 × 10⁹/L versus 4.9 and 399. The excessive escalation seen in the [historical policy analysis](MSH_DIAGNOSTIC.md) may contribute. The early discrepancy predates the first scheduled dose escalation. An ARC mechanism alone cannot explain the discrepancies across all markers.

### Which assumptions matter?

The [longitudinal table](evaluation/msh_lab_trajectory.csv) estimates within-person change separately by simulated arm, then subtracts placebo change from HU change. A difference of cross-sectional means can differ slightly because the sets still under observation change. The last two columns below refer to complete simulated profiles at week 10 and week 104.

| Scenario | Week 10 ARC difference | Week 104 ARC difference | Paired change | 90% interval |
|---|---:|---:|---:|---:|
| Reference | −75.7 | −142.0 | −66.2 | −72.8 to −58.6 |
| Earlier cell model | −31.8 | −63.6 | −31.9 | −38.0 to −25.5 |
| Variable residence | −131.5 | −206.2 | −74.6 | −83.6 to −65.2 |
| Extra variation of 15% | −74.9 | −134.9 | −59.9 | −73.6 to −45.5 |
| Extra variation of 30% | −72.4 | −116.2 | −43.8 | −69.2 to −16.7 |
| Full adherence | −92.6 | −169.3 | −76.6 | −83.1 to −69.5 |

Allowing reticulocyte residence to vary described the early ARC difference closely but worsened the late result. The earlier cell model came close at the late visit and missed the early contrast. The direction of change was inconsistent with the reported trajectory for every alternative and both other late visit definitions.

Linking repeated blood counts to the actual timing of escalation, interruption, ingestion and transfusion could distinguish a changing exposure from a changing biological response. The two aggregate assessments cannot determine that cause, resolve informative missingness or supply recovery times after interruptions. This finding strengthens the case for controlled longitudinal access.
