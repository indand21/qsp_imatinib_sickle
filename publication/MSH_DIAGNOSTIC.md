# Why the historical trial does not support the safety model

The primary analysis and its stopping rule were fixed before these diagnostic comparisons. The comparisons below were motivated by failure to reproduce event timing and HU dose attainment in the public MSH reconstruction. They use the original model with separate observation rules and sensitivity settings. They did not supply calibration targets or replace a result in the [locked analysis](ANALYSIS_PLAN.md).

## A control arm with no simulated marrow suppression

The [MSH follow-up protocol, page 2](https://biolincc.nhlbi.nih.gov/media/studies/MSH/PFU_Protocol.pdf#page=2) summarizes marrow suppression in the randomized phase in 79% of participants on hydroxyurea (HU) and approximately 35% on placebo. The [primary paper](https://www.nejm.org/doi/full/10.1056/NEJM199505183322001) describes frequent temporary interruptions in the HU group and recovery generally within two weeks. It gives no observed absolute reticulocyte recovery times for people meeting the specific low reticulocyte and low hemoglobin definition in this project.

The [Cochrane review](https://pmc.ncbi.nlm.nih.gov/articles/PMC9435593/) describes 120/152 HU and 54/147 placebo participants with hematologic toxicity leading to dose modification. Its listed thresholds resemble pre-toxic levels in the [randomized protocol, section 5.4](https://biolincc.nhlbi.nih.gov/media/studies/MSH/Clinical_Protocol.pdf#page=40). Its count units are inconsistent with the numeric magnitudes. The denominator and classification behind the difference between approximately 35% and 36.7% cannot be reconciled from these sources. They are reports of the same trial. We did not pool them.

The [diagnostic script](../diagnose_msh_counts.py) replays 45 scheduled fortnightly measurements through day 630, stopping at individual withdrawal. All 4,000 virtual adults contribute to each arm. It uses the same noise as the underlying historical simulation. For clinical reporting we separate the following definitions. Counts are in 10⁹/L and hemoglobin (Hb) is in g/dL.

- A protocol toxicity flag requires neutrophils below 2, platelets below 80, absolute reticulocytes below 80 with Hb below 9, Hb below 4.5, or Hb in the range 4.5–5.0 after baseline Hb above 7 with reticulocytes below 320. The inherited simulator uses baseline ≥7 for the last clause. No individual classifications changed when we applied the strict boundary.
- A broader flag includes simulated pre-toxic levels. This admits borderline counts without implying that a dose was modified.
- A proxy for the review summary uses neutrophils below 2.5, platelets below 95 or Hb below 5.3. It omits the ARC rule, interprets 2,500 and 95,000 as counts per µL, and cannot reproduce actual modification decisions. This is an interpretation of a secondary source only.

| Model setting | HU protocol % | Placebo protocol % | HU review proxy % | Placebo review proxy % |
|---|---:|---:|---:|---:|
| Published summaries, approximate | 79 | 35 | 78.95 | 36.73 |
| Reference model | 31.55 | 0.00 | 51.48 | 1.30 |
| Added 15% visit variation | 49.25 | 0.55 | 64.10 | 3.70 |
| Added 30% visit variation | 74.98 | 9.85 | 81.45 | 21.63 |
| Variable reticulocyte residence | 56.53 | 0.00 | 39.80 | 1.30 |

The two variations add independent mean-one lognormal multipliers to neutrophils, platelets and reticulocytes at each visit. The reference includes a 5% shared multiplicative error. All variants retain the original HU dose decisions based on the simulation's own toxicity and pre-toxicity rules. Alternative retrospective flags do not change these trajectories. A participant counts only once per definition. See [full results](evaluation/msh_counts.csv) for individual criteria, baseline exclusions and conditional 90% ranges. The latter use the binomial quantiles obtained by resampling a binary flag with replacement from the virtual cohort. A range of 0–0 when no simulated person was flagged reflects that resampling scheme. It provides no clinical upper bound.

The historical placebo comparison is particularly informative. The model initializes untreated individuals in equilibrium, bounds baseline counts and has no disease exacerbation that feeds back from a crisis to transient blood counts. Adding independent noise can raise the HU fraction close to its historical value while leaving placebo far below its historical value. An apparent match in one arm would therefore be misleading. The 30% setting is a stress test and was not selected as a new parameter. Increasing the variance without longitudinal data cannot distinguish correlated marrow changes, laboratory error, transfusion, infection, intercurrent illness and informative sampling. Verify actual calendar visits, timing of treatment, local interpretation of borderline results and the released definition before formal analysis.

## Transferring event rates between studies

The [transfer script](../diagnose_msh_transfer.py) conditions on identical selected adults and the historical prior-event distribution. The reference case repeats the original numbers in [the historical table](evaluation/msh_checks.csv). The inherited historical simulation scales individual deviations in susceptibility and injury by baseline SD with floors of 0.12 and 0.045. The primary add-on analysis uses 0.05 and 0.02. A narrower scale increases the log-rate change for the same physical deviation. An inherited multiplier of 1.1591 raises the historical pretreatment intensity relative to a calibration on background HU. Removing it only for forward follow-up isolates its effect while retaining the selected individuals. This conditional exercise is distinct from rescreening a population with lower prior intensity.

| Setting | HU median rate | Placebo median rate | HU first crisis, months | HU second crisis, months |
|---|---:|---:|---:|---:|
| Reported MSH | 2.50 | 4.50 | 3.00 | 8.80 |
| Historical model | 3.37 | 5.27 | 1.54 | 4.60 |
| Add-on scales | 1.72 | 5.27 | 1.68 | 6.70 |
| Remove intensity multiplier | 2.86 | 4.58 | 1.74 | 5.39 |
| Both changes | 1.72 | 4.58 | 2.00 | 8.31 |
| Additional six weeks | 3.23 | 5.38 | 1.54 | 4.60 |

Extending 91 to 97 weeks retained the original daily random draws and individual withdrawal uniforms. Withdrawal times remain relative to the horizon. The mean observed duration rose from 19.65 to 20.95 months, close to the reported 21 months. Rates are discrete medians of individual annualized counts. The two scale choices produce different treatment contrasts, and no combination resolves both timing and rates across arms. See the [arm-level results](evaluation/msh_transfer.csv).

## Which ACS probability is compatible with the episode counts?

For an individual with N latent episodes, independent acute chest syndrome (ACS) marks with probability a give an expected risk of 1 − (1 − a)ᴺ. In this model the mark does not change the subsequent episode process or follow-up. Averaging over simulated N and inverting this formula at each observed risk provides a diagnostic. For the historical reference, the assumed a = 3.85% gave expected risks of 33.39% and 46.94% in HU and placebo. The realized simulated proportions were 34.85% and 48.15%. The difference is finite sampling of the marks.

To reproduce 25/152 and 51/147 at those fixed episode counts, the implied per-episode probabilities are 1.58% and 2.47%, respectively. Inverting exact 95% binomial intervals for the observed proportions gives conditional ranges 1.00–2.40% and 1.78–3.36%. These ranges overlap and omit uncertainty in episode frequency, duration and ascertainment. Changing the episode scaling alone brought the two implied probabilities closer. The diagnostic cannot identify a treatment effect on ACS. No inverse estimate was substituted into the simulation.

## Implications for the access request

The [early and late laboratory comparison](MSH_LABORATORY.md) illustrates why the observation windows matter. Even where the mean reticulocyte levels in both arms met their late tolerance, the change in the HU–placebo difference was in the wrong direction. Reconcile week 10, the nominal two-year assessment and the actual last visit by participant, together with all doses, holds, missing measurements and transfusions.

Request baseline eligibility measurements, all observed and missing scheduled counts, trigger categories, linked temporary holds and decisions, documented recovery and explicit reasons for discontinuation in both arms. Record crisis and transfusion times relative to counts. Define placebo modification and end-of-study dose denominators before comparing results. Use simulated clinical events only to test software until permission and release documentation are in place. The existing data request and analysis handoff describe the secure workflow.
