# Model Analysis Plan (ICH M15-Aligned)
## Quantitative Systems Pharmacology Study: Adding Imatinib to Hydroxyurea in Adult Sickle Cell Anemia

**Document Status:** Final Frozen Computational Plan  
**Reference Proposal:** `Imatinib_Hydroxyurea_SCA_QSP_Proposal.docx` (28 December 2026)  
**Regulatory Alignment:** ICH M15 General Principles for Model-Informed Drug Development (Model Evaluation & Credibility Assessment)

---

## 1. Question of Interest
Can adding oral imatinib to stable, optimized background hydroxyurea reduce medically attended vaso-occlusive crises (VOCs) in adults (18–65 years, HbSS or HbSβ⁰-thalassemia, $\ge 2$ qualifying VOCs in the prior 12 months on stable hydroxyurea) by a clinically meaningful margin ($\text{RR} \le 0.75$) while preserving bone marrow function (excess 52-week hematologic toxicity signal $\le 5$ percentage points)?

## 2. Context of Use (COU) and Decision Consequence
* **Intended Use:** Research prioritization and translational decision support—selecting among three actions: (a) *Stop a regimen*, (b) *Obtain more data* (identifying the single highest-value assay or clinical measurement), or (c) *Consider a sentinel Phase Ib clinical study*.
* **Explicit Non-Uses (Out of Scope):** Individual patient dosing, clinical prescribing guidance, establishing human clinical safety, or extrapolation to children, HbSC disease, or pregnancy/lactation.
* **Consequence of Error:**
  * *False positive (overestimating efficacy or underestimating myelosuppression):* Exposing adults with SCA on effective hydroxyurea therapy to unnecessary cytopenias, hydroxyurea treatment interruptions (losing proven disease-modifying protection), fluid retention, hepatotoxicity, or renal decline.
  * *False negative (prematurely stopping a potentially active regimen):* Missing a repurposable therapy for patients with refractory VOCs.
  * Because human combination data remain sparse, **Model Risk is High for any go-decision**, justifying strict prespecified credibility gates, unweighted structural null scenarios (senicapoc/pain-only decoupling), and a high bar ($\ge 80\%$ joint target probability across empirically supported models) before recommending clinical investigation.

## 3. Evidence Register & Data Independence Architecture
All 23 literature and regulatory sources are catalogued in `source_register.csv` (`S01`–`S23`) and `nonhematologic_safety_review.csv`. Data independence is enforced strictly:
1. **PK & Protein Binding Calibration/Verification:** Pressiat et al. (2021) adult HU renal 2-cpt PK (`S01`), CPT 2026 adult HU 2-cpt disposition (`S03`), Paule et al. (2011) adult HU PK and HbF/MCV turnover PD (`S02`), Widmer et al. (2006) imatinib 1-cpt PK & CL–V covariance (`S04`), Haouala et al. (2013) 1:1 nonlinear AGP binding (`S05`), and Gleevec/Droxia USPIs (`S06`, `S07`).
2. **Marrow & Erythrocyte System Parameters:** Friberg et al. (2002) neutrophil myelosuppression (`S08`), Tsuji et al. (2017) platelet myelosuppression (`S09`), Pandey et al. (2022) HUSTLE SCD erythropoiesis/leukopoiesis (`S10`), Quinn et al. (2016) $^{15}\text{N}$-glycine direct RBC lifespan (`S11`), Moody et al. (2024) 30% HbF polymerization benchmark (`S12`).
3. **Mechanistic Hypotheses:** Noomuna et al. (2020) & Gupta et al. (2026) Band 3 phosphorylation (`S13`, `S14`; 5 µM buffer assay treated as non-EC50, allowing zero activity); Vincent et al. (2013) mast-cell/KIT pain modulation (`S15`); Ataga et al. (2011) senicapoc Phase III decoupling hemolysis from VOCs (`S19`).
4. **Baseline Event Calibration:** SUSTAIN placebo + hydroxyurea subgroup (`S16`: median 3.58, IQR 1.13–6.23 crises/year; placebo withdrawal 24/65 = 36.9%) via 4-chain Bayesian MCMC using joint quantile sampling covariance (`src/calibration.py`). Independent biomarker-to-VOC slope grounded in CSSCD natural history (`S18`, Platt et al. 1991).
5. **Reserved External Holdouts (NEVER Trained On):**
   * **MSH Randomized Controlled Trial (`S17`, Charache et al. 1995):** Simulated under original MSH design (HU-naive adults, $\ge 3$ prior VOCs/year, 21-month follow-up, HU titration vs. placebo).
   * **Odisha (Cuttack) Fixed-Dose Cohort (`S20`, Sethy et al. 2018):** Exploratory fixed-dose 10 mg/kg/day HbSS Arab-Indian haplotype scenario.
   * **Iranian Pilot (`S21`, Karimi et al. 2024):** Historical admission-count check (62 → 16 admissions; hospital days excluded due to source discrepancy).
   * **US IMPACT-SCA (`S22`, NCT03997903):** Safety and feasibility benchmark (3 treated HbSS adults; no annualization or zero-imputation).

## 4. Prespecified Acceptance Tests (Credibility Gates)
| Domain | Test | Prespecified Pass Criterion | Action on Failure |
|---|---|---|---|
| **Code Verification** | Positivity, equilibrium drift, paired zero-dose identity, `dt` step halving, marrow stress override integrity | All states $>0$; 52-wk drift $<5\%$; bitwise equality at 0 mg; $\Delta\text{Hb} < 1\%$; `ANC(no supp) > ANC(2x)` | Fix code and rerun all tests |
| **PK Reproduction** | Pressiat normal/CKD/hyperfiltration HU AUCs, Paule HU AUC, Widmer imatinib 200 mg/d concentrations & AUC24, Haouala AGP binding | Within 10% of published source/illustrative values | Audit dose, units, binding equation |
| **Biological Checks** | Paule 12-point longitudinal HbF & MCV trajectories; Quinn direct RBC lifespan; directional HU withdrawal & escalation | $\ge 80\%$ of $\ge 10$ points within 90% predictive intervals; lifespan 25–45 d; correct directions | Inspect structural bias and variance |
| **External Holdout** | Reserved MSH RCT under MSH trial design (no training on MSH) | Both placebo (4.50) and HU (2.50) medians within 25%, ordering preserved, RR within 25% | Suspend clinical ranking; retain passing components only |
| **MCMC & Precision** | 4-chain Bayesian calibration; full paired simulation (2,000 adults × 200 draws) | $\hat{R} < 1.01$ and ESS $> 400$ per key parameter; RR MCSE $< 0.02$; excess-risk MCSE $< 0.5\text{ pp}$ | Increase draws/sample size until met |
| **Independent Audit** | Base R verification script (`verify_endpoints.R`) | All summary, threshold, MCSE, and binomial CI diffs $\le 10^{-6}$ | Resolve numerical discrepancy |

## 5. Decision Rules
* **Primary Efficacy Estimand:** 52-week ITT qualifying VOC rate ratio (add-on ÷ control) and absolute crises avoided per 100 person-years (provisional target: $\text{RR} \le 0.75$, varied 0.65–0.85).
* **Primary Safety Estimand:** 52-week risk difference (percentage points, add-on minus control) of $\ge 1$ incident hematologic signal on scheduled blood counts using Droxia USPI Table 1 thresholds (`ANC < 2.0`, `Plt < 80`, `Retic < 80` if `Hb < 9`, `Hb < 4.5`), excluding pre-existing baseline abnormalities (provisional ceiling: $\le 5\text{ pp}$, varied 2–10 pp).
* **Decision Logic:**
  1. **Stop a regimen:** Required potency exceeds credible exposures across supported ranges, or marrow risk exceeds ceiling even under favorable supported assumptions.
  2. **Obtain more data (default):** Decision changes across credible assumptions, key potency/toxicity parameters are unidentifiable, or joint target probability $< 80\%$. Identify the measurement with highest EVPI/EVPPI and Shapley variance contribution.
  3. **Consider an early Phase Ib study:** All independent credibility checks pass, matrix-matched target engagement is reproducible, joint target probability reaches $\ge 80\%$ in every empirically supported model, non-hematologic risks are separately acceptable, and no plausible unresolved null mechanism remains.
