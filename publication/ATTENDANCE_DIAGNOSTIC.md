# Checking what the attendance assumption changes

This is an additional diagnostic after examining the frozen results and the public ELIPSIS aggregates. The design below was specified locally on 29 December 2026 UTC before computing these new contrasts. It does not change the [primary analysis](ANALYSIS_PLAN.md), its 20 alternatives or its stopping rule. This check uses published summaries and simulated records only.

## Which percentage to use

[Pittman et al., Table 1 and Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8057263/#F2) reported a six-month diary study. Of 37 participants with sickle cell disease aged 13–48 years, 20 were taking HU at entry and 35 completed the study. The highest level of care across each reported event determined its classification. An event could include a gap of one day and resolved after two consecutive days without a crisis. Across 114 events, 17.5% involved direct medical care without admission and 18.4% involved hospitalization. The reported in-person total was 35.9%. Another 1.8% involved indirect contact and 62.3% were self-treated. The 20.5% of 346 crisis **days** managed in health care settings has a different denominator. The [extraction](inputs/elipsis.csv) retains both.

The study reported 67% diary compliance and multiple events per participant. Dependence, missing reports, mixed ages, prior treatment and a different crisis definition limit comparison with the adult simulation. We used 0.359 as a sensitivity setting. We did not treat it as an estimate for adults on HU, calculate a binomial confidence interval over dependent events, infer a drug effect or reconstruct individual episodes.

## Two ways to change the probability

Use the same first 100 parameter draws per seed as the other matched comparisons, including the same prior-year screen, individuals, treatment, episode uniforms, follow-up and 0.35 log-odds shift at full engagement. Keep all blood-count processes unchanged. Compare each case with its corresponding reference, in which the baseline probability of attendance p₀ is 0.55 and probability of acute chest syndrome (ACS) per episode a₀ is 0.0385.

1. **Fixed underlying episodes.** After prior screening, multiply the forward rate parameter by p/p₀ and set the ACS fraction conditional on baseline attendance to a₀/p. Dividing the adjusted parameter by p recovers the original latent intensity. This holds both episode and ACS histories fixed. Verify the counts for each arm, the follow-up and the blood-count results against the saved reference. A change in the control rate is expected.
2. **Fixed nominal attended intensity.** Replace p₀ with p in the original model but retain the forward rate parameter and 7% ACS fraction among baseline attendances. Latent intensity on eligible days increases by p₀/p and ACS probability per episode becomes 0.07p. Expected daily attended intensity before the onset transformation stays fixed. The realized count need not be constant. At most one onset can occur per day, and each onset blocks the next three days.

For both cases report the medians of attended and underlying arm rates, within-draw ratios, changes relative to matched reference, event counts, and numbers meeting the joint and attended thresholds. Keep the original sign of the susceptibility slope and distinguish its nonnegative subset. These 200 comparisons illustrate model dependence. They cannot estimate a clinical frequency.

## Selective reporting and the attendance limit

Let r be the fraction with in-person care among reported events. In a simplified model, events without in-person care are v times as likely to be reported as those with care. The implied share among all events is p = rv/(1−r+rv). Consider v equal to 0.5, 1 or 2. These ratios illustrate differential ascertainment and have no estimated distribution. Neither total diary completion nor the number of diary days identifies v. This algebra assumes correct classification, and that reporting can omit whole events without splitting or merging others.

For the 7% ACS mark rule calculate the lower limit on the expected attendance ratio with unchanged underlying episodes at maximal drug engagement. Evaluate log-odds shifts of 0.35 and 0.70, and the minimum shift required for an attended rate ratio of 0.75 in the absence of an episode effect. These conditional limits describe expected marks given the episode process. Finite simulations can cross them.

## Results

The [matched data](evaluation/attendance_pairs.csv) contain one reference and two new simulations for each of 200 parameter sets. The [full table](evaluation/attendance_summary.csv) includes all draws and a subset excluding negative susceptibility slopes. Arm rates below are medians per observed person-year. The rate ratio (RR) is the median of within-draw add-on to HU ratios.

| Model | HU attended | Add-on attended | HU underlying | Add-on underlying | Attended RR | Underlying RR |
|---|---:|---:|---:|---:|---:|---:|
| Reference, 55% | 4.75 | 4.39 | 8.61 | 8.39 | 0.942 | 0.994 |
| Fixed episodes, 35.9% | 3.08 | 2.81 | 8.61 | 8.39 | 0.925 | 0.994 |
| Fixed nominal intensity, 35.9% | 4.46 | 4.07 | 12.40 | 12.15 | 0.923 | 0.994 |

The [paired changes](evaluation/attendance_shifts.csv) show similar attendance effects on the ratio. Relative to the reference, the median change in attended RR was −0.0150 (central 95% of draws −0.0271 to −0.0023) at fixed underlying events and −0.0155 (−0.0291 to −0.0015) at fixed nominal intensity. The second approach raised the HU underlying rate by a median 3.77 episodes per year while reducing the attended rate by 0.29. The first left all underlying and ACS counts unchanged. Both alternatives reproduced exposure time and the scheduled signal risk in every matched arm. Six of 200 simulations met the attended threshold and the same two of 200 met both thresholds in each setting. These are too few to infer equal frequencies.

The two interpretations give similar relative effects but substantially different burdens of home-managed episodes. In the control arm, the median home-managed count per year was 3.87 in the reference, 5.52 with fixed episode histories and 7.98 with fixed nominal intensity. Distinguishing such mechanisms calls for a consistent definition of event onset, recording of nonattendance and verification of healthcare use alongside symptom reports.

The [reporting analysis](evaluation/attendance_reporting.csv) gives implied shares of 21.9%, 35.9% and 52.8% when v is 0.5, 1 or 2. Reconciling a reported 35.9% with 55% in this simplified model would require events without in-person contact to be 2.18 times as likely to be recorded. This ratio has not been estimated. With equal capture, the full-engagement lower attendance ratio is 0.799 at a 0.35 shift. Reaching an attended RR of 0.75 in expectation would require an underlying RR at most 0.939. With a 0.70 shift, the corresponding lower bound is 0.628, so unchanged underlying incidence is compatible with reaching the threshold.
