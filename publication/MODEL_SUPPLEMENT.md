# Model equations and evaluation

## What the model can tell us

An attended crisis requires both an episode and a decision or need to seek care. Can the same attended-event rate be compatible with different underlying rates? Which measurements would distinguish them? This model explores those questions for hypothetical imatinib added to hydroxyurea (HU) in adults with sickle cell anemia. The virtual arms are paired counterfactuals. Neither arm supplies individual clinical evidence. The model does not establish a therapeutic dose, suitability for human testing, net benefit or individual risk.

The reference comparison follows each cohort under HU alone and under HU with imatinib. Both policies start with the same people. The underlying episode is a model construct. An attended episode is one that reaches care. A monitored count signal is the first qualifying result observed on a study visit. These distinctions apply to every reported simulation.

### Evidence and reproducibility

The [analysis amendment](ANALYSIS_PLAN.md), [evaluation criteria](EVALUATION_PLAN.md) and [run manifest](results/lock.json) record the simulation design, input hashes, default values and overrides. They are a local freeze after previous development. The [original plan](../MODEL_ANALYSIS_PLAN.md) contains more demanding conditions for clinical interpretation. The limits in the amendment are research screens. The [parameter register](../revised/parameter_register.csv) documents the inherited model and the [current fit](inputs/adult_fit.json) and [prior adult fit](../implementation/hu_fit.json) specify replacements. See [aggregate extraction notes](inputs/README.md) and [reference checks](REFERENCES.md) for provenance. Time is in days unless hours are stated.

The numerical and experimental diagnostics on the final pages were added after the analysis freeze. Author review is pending. The analysis uses published group summaries and synthetic populations. No restricted clinical observations or measured donor responses are included.

## Virtual adults and prior episodes

### Starting distributions

The [population generator](../src/vpop.py) samples a Gaussian copula and transforms the ranks to the marginals below before clipping. A lognormal location is the median before clipping. We use the standard deviation (SD) for a normal marginal and the coefficient of variation (CV) for a lognormal marginal. Counts are in 10⁹/L. Mean corpuscular volume (MCV) is in fL and fetal hemoglobin (HbF) is a percentage.

| Baseline measure | Distribution | Location | SD or CV | Bounds |
|---|---|---:|---:|---|
| Age, years | Normal | 32 | 10 | 18 to 65 |
| Weight, kg | Lognormal | 61 | 0.18 | 38 to 115 |
| eGFR, mL/min/1.73 m² | Normal | 118 | 30 | 35 to 200 |
| HbF, % | Lognormal | 9.5 | 0.55 | 1.5 to 32 |
| Hemoglobin (Hb), g/dL | Normal | 8.8 | 1.15 | 5.5 to 12.5 |
| MCV | Normal | 102 | 11 | 72 to 132 |
| Absolute reticulocytes | Lognormal | 175 | 0.40 | 45 to 480 |
| Neutrophils | Lognormal | 5.2 | 0.35 | 1.8 to 16 |
| Platelets | Lognormal | 325 | 0.35 | 90 to 850 |
| AGP, g/L | Lognormal | 1.10 | 0.35 | 0.40 to 3.2 |

Before screening, female sex has probability 0.50 and HbSS genotype 0.92. The remaining genotype is HbSβ⁰. Weight is multiplied by 0.96 for females or 1.04 for males and restricted to 38 to 120 kg. For HbSβ⁰, MCV is reduced by 14 fL and restricted to 65 to 115 fL. The estimated glomerular filtration rate (eGFR) and blood counts represent a population on background HU.

### Dependence and eligibility

Mean-one frailty U has a gamma distribution with shape s and rate s. The assumed latent correlations with U are −0.30 for HbF, −0.25 for Hb, 0.20 for reticulocytes and 0.20 for alpha-1-acid glycoprotein (AGP). Other correlations are age with eGFR −0.35 and with weight 0.15, weight with eGFR 0.10, Hb with HbF 0.35 and with reticulocytes −0.45, HbF with MCV 0.45, and neutrophils with platelets 0.30.

$$ U\sim\mathrm{Gamma}(s,s),\qquad N_{\mathrm{prior}}\mid U\sim\mathrm{Poisson}(\lambda U) $$

The add-on cohort requires two or more prior events. Reject eGFR below 45, Hb below 5.8, Hb above 11.5 together with reticulocytes above 350, neutrophils below 1.5 or platelets below 80. Some exclusions are redundant after clipping.

## Calibration and parameter uncertainty

### A working likelihood for reported rates

The [SUSTAIN trial](https://doi.org/10.1056/NEJMoa1611770) enrolled people with two to ten prior events and a wider range of ages and genotypes. The placebo subgroup taking HU supplied three annualized-rate quantiles from 40 participants. The fraction discontinuing, 24/65, refers to the whole placebo arm. Let d be withdrawal probability, Q the simulated quantiles and V the estimated covariance of trial quantiles.

$$ q=(1.13,\ 3.58,\ 6.23)^\mathsf{T},\qquad \ell=-\frac{1}{2}(Q-q)^\mathsf{T} V^{-1}(Q-q) $$

The [calibration](../src/calibration.py) uses normal priors on log λ and log s centered at log 3 and log 0.8 with SD 0.45 and 0.50. A beta(24,41) density on d includes the logit Jacobian. Search ranges for log λ, log s and logit d are (−1,3), (−2,2.5) and (−3.5,1.5). The covariance uses 2,500 groups of 40 at (2.72, 0.69, 0.36), adding 0.0001 on the diagonal.

The evaluator uses 12,000 common random numbers, caps post-screen Poisson counts at 40 and requires at least 5% eligibility. Follow-up in years is normal with mean 1 and SD 0.03, bounded at 0.90 and 1.08. For withdrawals it is uniform on zero to one, clipped to 0.10 to 0.98. Annualization over observed time approximates a trial that imputed rates after early discontinuation.

Four adaptive Metropolis chains used 1,400 warm-up and 2,800 retained steps each. Adaptation stopped after warm-up. Each draw resampled one of 2,000 joint rows selected without replacement from the retained steps. The [chain diagnostics](../revised/mcmc_diagnostics.csv) and [refit](refit/calibration_check.csv) check computation.

### Inputs without an imatinib effect likelihood

The [remaining distributions](../src/priors.py) were sampled independently except that the injury coefficient was a multiple of the susceptibility coefficient. These distributions encode uncertainty judgments. They do not constitute a calibrated posterior for the effects of imatinib.

| Quantity | Sampling rule per outer draw |
|---|---|
| Membrane maximum and intracellular half-maximal concentration | Uniform 0 to 1 and log-uniform 0.2 to 20 µmol/L |
| Red-cell partition K and nominal free fraction | Log-uniform 0.5 to 20 and 0.025 to 0.10 |
| Change in log intensity per SD of susceptibility, and injury coefficient relative to it | Uniform −0.2 to 0.8 and 0.4 to 1.2 |
| Reference count retention for neutrophils and platelets | Uniform 0.70 to 1.00 and 0.80 to 1.00 |
| Reference erythroid flux retention for imatinib | Uniform 0.85 to 1.00 |
| Marrow interaction ω | Uniform −0.4 to 1 |
| Typical HU clearance and imatinib clearance transfer multiplier | 8.42 times exp[Normal(0,0.15²)] L/h, and log-uniform 0.5 to 2 |

## Drug exposure and adherence

### Two administration processes

The background prescription was 20 mg/kg daily at habitual equilibrium. The add-on scenario introduced oral imatinib 100 mg every 12 hours from zero exposure. The scheduling comparison used 200 mg every 24 hours. These are hypotheses. The simulated daily HU and morning imatinib adherence states each start with probability 0.8, remain on with probability 0.9 and resume with probability 0.4. Their innovations are separate. The evening dose is a fresh Bernoulli draw with probability ρ times the morning indicator plus (1−ρ) times 0.8, with ρ=0.5 in the reference. Holds override adherence.

### Hydroxyurea

Let D be daily dose in mg, W weight in kg and η the individual clearance multiplier. With clearance in L/h, the daily mean concentration is in mg/L. The hybrid renal model is informed by [Pressiat et al](https://doi.org/10.1111/bcp.14653).

$$ CL_{\mathrm{HU}}=CL_{70}\left(\frac{W}{70}\right)^{0.75}\left(\frac{\max(\mathrm{eGFR},10)}{112}\right)^{0.61}\eta,\qquad C_{\mathrm{HU}}=\frac{D}{24\,CL_{\mathrm{HU}}} $$

Direct initiation checks instead used 11.6 times the weight term and η following [Paule et al](https://doi.org/10.1186/1750-1172-6-30). Selected cohort checks also tested renal scaling. The 27.4% CV of the lognormal clearance multiplier comes from a [single-dose lactation model](https://doi.org/10.1002/cpt.70394). A companion two-compartment routine checks exposure. The daily driver assumes no residual HU on a missed day.

### Parent imatinib

The [exposure module](../src/dynamic_exposure.py) starts from zero, with oral doses added to depot G. For amounts in mg, time in hours and V in L, plasma concentration C is in µmol/L. The [oncology model](https://doi.org/10.1111/j.1365-2125.2006.02719.x) supplies typical absorption 0.61/h, apparent clearance 14.3 L/h and V = 347 L. The lognormal clearance and volume effects have CVs of 36% and 63% and latent correlation 0.8. A separate clearance multiplier describes transfer uncertainty.

$$ \frac{dG}{dt}=-k_aG,\qquad \frac{dA}{dt}=k_aG-\frac{CL}{V}A,\qquad C=\frac{1000A}{493.6 V} $$

The nominal free fraction is multiplied by 0.8/AGP and restricted to 0.005 to 0.40, with AGP in g/L. Under [nonlinear binding](https://doi.org/10.1111/j.1365-2125.2012.04422.x), solve for the positive unbound concentration using Bmax = AGP × 10⁶/41000 and Kd = 319/493.6, both in µmol/L. X is the effect-site concentration. The instantaneous terms E and Z enter the membrane and attendance pathways, respectively.

$$ C=C_u+\frac{B_{\max}C_u}{K_d+C_u},\qquad \frac{dX}{dt}=\frac{4}{24}(KC_u-X),\qquad E=\frac{E_{\max}X}{EC_{50}+X},\qquad Z=\frac{C_u}{0.06+C_u} $$

Depot and central amounts use analytic updates. The effect site integrates piecewise linear unbound concentrations. Daily means of E and Z use trapezoidal integration. Mean unbound concentration uses exact parent mass balance for linear binding and trapezoidal integration for nonlinear binding. The reference step is one hour. No active metabolite is included.

## Neutrophil and platelet feedback

### Exposure-dependent suppression

Each lineage j uses daily HU and free imatinib concentrations multiplied by separate drug slopes. The dimensionless effects H and I determine proliferation retention g. With s the specified retained fraction at the corresponding reference concentration and γ the feedback exponent,

$$ b_{j,d}=-\frac{\gamma_j\log(s_{j,d})}{C_{\mathrm{ref},d}},\qquad H_j=b_{j,\mathrm{HU}}C_{\mathrm{HU}},\qquad I_j=b_{j,\mathrm{IM}}\overline{C_u} $$

$$ g_j=\min\{1,\ \exp(-H_j-I_j-\omega H_j I_j)\} $$

The reference exposures are 5.2 mg/L HU and 0.059 µmol/L unbound imatinib. The imatinib retention fractions and interaction ω vary across draws. The two slope sensitivities affect the interaction term as well. For erythroid flux alone, use γ = 1 in the slope formula. The exponent for feedback from circulating Hb is separate.

| Lineage | HU retention | Exponent | Transit time | Loss per day |
|---|---:|---:|---:|---:|
| Neutrophils | 0.66 | 0.170 | 125 h | 2.77 |
| Platelets | 0.74 | 0.187 | 113 h | 0.11 |
| Erythroid flux | 0.86736 | 1.000 | Direct flux | Pool specific |

### Proliferation, maturation and circulation

For each nonerythroid lineage, define proliferating compartment P, transit compartments T₁ to T₃ and circulating count N. With T₀ = P and k equal to four divided by mean transit time in days, the [Friberg-type system](https://doi.org/10.1200/JCO.2002.02.140) is

$$ \frac{dP}{dt}=kP\left[g\left(\frac{N_{\mathrm{ref}}}{N}\right)^\gamma-1\right],\qquad \frac{dT_i}{dt}=k(T_{i-1}-T_i),\quad i=1,2,3 $$

$$ \frac{dN}{dt}=kT_3-k_{\mathrm{circ}}N,\qquad N_{\mathrm{ref}}=N_0\,g_0^{-1/\gamma},\qquad P(0)=T_i(0)=k_{\mathrm{circ}}N_0/k $$

N₀ is the baseline circulating count. The baseline retention g₀ averages the HU-treated and untreated values using the habitual adherence probability. Without a change in concentration, equilibrium requires g times the feedback term to equal one, so the steady count ratio is g raised to the power 1/γ. This gives the slope convention above.

The [platelet model analogy](https://doi.org/10.1111/bcp.13262) comes from another drug. The parameters do not establish imatinib toxicity or its interaction with HU in sickle cell anemia. Daily adherence, monitoring and dose holds can move these counts away from the initialized equilibrium.

## Red-cell pools and baseline survival

### Cell composition

Low- and high-HbF pools contain amounts of circulating Hb in g/dL. Their within-pool HbF fractions are 0.02 and 0.30. Let H be total Hb and w the fraction of Hb in the high-HbF pool. If b is the initial HbF fraction, the two-pool approximation implies

$$ H=R_l+R_h,\qquad w=\frac{R_h}{H},\qquad w_0=\mathrm{clip}\left(\frac{b-0.02}{0.28},0.01,0.95\right) $$

Reported HbF in percent equals 100 times (0.02 + 0.28w). The bounds can change the represented baseline HbF for extreme values. The two point masses approximate the heterogeneity seen in [single-cell measurements](https://doi.org/10.1002/ajh.25937). Their levels are assumptions.

### Phosphorylation, injury and loss

For pool j, P now denotes a fraction of phosphorylated Band 3 and D denotes injury. The susceptibility values are 0.7 for the low pool and 0.105 for the high pool. The [washed-cell evidence](https://doi.org/10.1111/bjh.16671) motivates the pathway. It does not identify its kinetic constants in vivo. A bar over E denotes the daily average. Release B is Hb mass entering circulation per dL per day. Fractions allocated to each pool are 1 − F and F.

$$ \frac{dP_j}{dt}=1.2 S_j(1-\overline{E})(1-P_j)-P_j,\qquad \frac{dD_j}{dt}=0.30 P_j(1-D_j)-0.25D_j $$

$$ \frac{dR_j}{dt}=Bf_j-c(k_j+0.035D_j)R_j,\qquad k_l=0.028,\quad k_h=0.012 $$

### Loss calibration

Each P and D starts at equilibrium without imatinib. The reciprocal of the initial mass-weighted loss rate before scaling is L₀. If initial volume is M₀ in fL and absolute reticulocyte count (ARC) is A₀ in 10⁹/L, assumed cellular Hb is M₀/3 pg and detectable reticulocyte Hb mass is Hret in g/dL.

$$ H_{\mathrm{ret}}=\frac{10^{-4}A_0 M_0}{3},\qquad L_{\mathrm{arc}}=\frac{2H_0}{H_{\mathrm{ret}}},\qquad L=1.08206 L_0\left(\frac{L_{\mathrm{arc}}}{31.9}\right)^{0.71990},\quad c=L_0/L $$

The two-day scale in the ARC term is a convention. The [turnover fit](../src/erythroid.py) used 1,847 HbSS profiles from the initial virtual cohort to match the 31.9-day mean and 12.0-day SD of [13 labeling studies in 11 people](https://doi.org/10.1002/ajh.24562). Two moments cannot determine individual lifetimes. The initial B₀ equals total scaled loss, and F₀ equals the high-pool share of that loss.

## HU response and reticulocyte counts

### Production and HbF allocation

The erythroid multiplier g is applied relative to its habitual pretreatment expectation g₀. The first equation gives the production flux in the reference model. The second specifies the fraction directed to the higher-HbF pool. Angle brackets denote expectation over habitual dosing and missed days before introduction of imatinib.

$$ B=B_0\frac{g}{g_0}\left(\frac{H_0}{H}\right)^{0.15},\qquad U_{\mathrm{HU}}=\frac{C_{\mathrm{HU}}}{1.8+C_{\mathrm{HU}}},\qquad F_b=\frac{F_0}{1+6.058\langle U_{\mathrm{HU}}\rangle} $$

$$ F^*=\min[0.95,F_b(1+6.058 U_{\mathrm{HU}})],\qquad \frac{dF}{dt}=0.013(F^*-F) $$

The cap can shift the average response away from the nominal pretreatment target. No direct imatinib effect on F is assumed. A sensitivity analysis smooths production with a three-day relaxation before the mass and count updates.

### Cell volume

$$ J=\min[0.45,0.041683\,C_{\mathrm{HU}}^{0.978365}],\qquad \frac{dM}{dt}=0.042[M_0(1-\langle J\rangle)-(1-J)M] $$

The [initial fit](../implementation/hu_fit.json) matched three Paule six-month medians with residual scales of one HbF point, 0.5 g/dL Hb and 3 fL MCV. The new MCV fit uses nested bracketing against 111 fL at week 26 and [95.5 fL at week 24 on 500 mg/day](https://doi.org/10.1002/ajh.25143). Each cohort used 600 profiles without holds. Two targets and two parameters leave no residual degrees of freedom. The [profile](inputs/mcv_profile.csv) fixes the high-dose target at each exponent. This leaves the uncertainty in response amplitudes unestimated.

### Converting Hb mass to cells

At constant cellular Hb concentration, cell production changes with Hb release divided by volume. For relative cell flux r, reference detectable residence τ₀ and residence multiplier h, the count dynamics are

$$ r=\frac{B}{B_0}\frac{M_0}{M},\qquad \tau_0=\frac{H_{\mathrm{ret}}}{B_0},\qquad \frac{dA}{dt}=\frac{A_0rh-A}{\tau_0 h} $$

The reference sets h = 1. The variable-residence alternative clips r to [0.5,2] and uses this as h. The earlier model omitted the volume ratio. Maturation adds no second mass flux. The mean circulating volume may misrepresent the Hb content of new cells. At steady flux the index Hb/(MCV × ARC) is proportional to lifespan divided by residence. Ratios of group medians alone cannot identify either process.

## From underlying episodes to care

### Onsets

At the end of each simulated day let the Hb mass-weighted susceptibility and injury be the means of the two corresponding pool values. Use deviations from each person's own starting value on background HU. Divide by the population SD at baseline, with floors of 0.05 for susceptibility and 0.02 for injury. For frailty U, baseline care probability p₀ = 0.55 and standardized deviations ΔS and ΔD, the daily latent intensity and conditional onset probability are

$$ \nu_{it}=\frac{\lambda U_i}{365p_0}\exp(\beta_S\Delta S_{it}+\beta_D\Delta D_{it}),\qquad \Pr(\mathrm{onset}\mid\mathrm{available})=1-e^{-\nu_{it}} $$

No more than one episode can start on a given day. An onset blocks another for the next three days, even if there was no attendance. This distinction from the gamma-Poisson calibration model affects transfer of the fitted rates. Susceptibility and injury slopes share the same sign. Negative slopes permit an intentionally reversed association. The analysis by sign was added after the primary simulation.

### Medical attendance

Acute chest syndrome (ACS) is marked before care seeking. It has per-episode probability a = 0.07p₀ and always leads to attendance. For other episodes the baseline conditional probability is q₀. Set θ = 0.35 and let Z denote the daily mean pain-pathway engagement. The overall attendance probability per episode is

$$ q_0=\frac{p_0-a}{1-a},\qquad p(Z)=a+(1-a)\,\mathrm{expit}\,[\mathrm{logit}(q_0)-\theta Z] $$

The shift can combine changes in symptom severity and the decision to seek care. Each home episode contributes four assumed pain days restricted to follow-up. This proxy is distinct from daily patient reports. Admission and opioid marks have assumed probabilities of 0.45 and 0.85 per attendance. They do not determine the endpoint. The proxy omits adjudication and duration requirements.

### Rate decomposition

For arm j with A attendances, L underlying episodes and T person-years, A/T equals (L/T)(A/L). With positive denominators, the realized rate ratios therefore satisfy

$$ RR_{\mathrm{attended}}=RR_{\mathrm{underlying}}\frac{A_1/L_1}{A_0/L_0} $$

This identity does not identify clinical mechanisms. In particular, an attended count cannot tell whether an episode was milder or an individual encountered a barrier to care.

## Blood counts, holds and risk sets

### Visit rules

Blood counts are observed weekly to day 56, every 14 days to day 112 and every 28 days thereafter, with a further check after seven days in a hold. One shared normal multiplicative factor with mean 1, SD 0.05 and floor 0.5 applies to all four laboratory measurements within a visit. The variation scenario adds independent mean-one lognormal multipliers with CV 15% to neutrophils, platelets and ARC. A signal is neutrophils below 2, platelets below 80, ARC below 80 with Hb below 9, or Hb below 4.5. Count units are 10⁹/L and Hb is in g/dL.

Daily counts below a threshold and laboratory signals at scheduled visits are separate outcomes. A transient low count can be missed. An error in a measured count can create a signal. At baseline, the risk set for incident signals excludes those already meeting any criterion. The policy applies to all assigned adults even if they are outside that risk set.

### Interruption and restart

Under the simulated policy a signal interrupts both treatments beginning the next day. Imatinib remains discontinued. After the first hold, HU may restart at 2.5 mg/kg/day less if neutrophils are at least 2.5, platelets at least 95, Hb above 5.3, and ARC at least 95 when Hb is below 9. HU stays off after a second hold. These [label-informed](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=4ad13dc6-a2ab-4308-96b3-7c642c92cc23) rules define a simulation. The combined-drug policy is untested. The first documented ARC recovery threshold of 80 in the separate MSH evaluation differs from this simulated restart rule.

### Observation and competing risk

Both arms have a 364-day horizon and share deaths and withdrawal times. Given withdrawal probability d, a withdrawing individual's observation length is a uniform fraction of the horizon rounded down to an integer day and floored at 36. Otherwise follow-up reaches day 364 unless death occurs. Death has a daily probability of 0.025/365 while observed and precludes observation that day. Withdrawal censors after the last observed day. Follow-up continues after drug discontinuation.

In the Aalen-Johansen calculation let n be the risk set immediately before day t. Let b and c be the numbers of first scheduled signals and competing deaths among those in that risk set. With survival S(0) = 1,

$$ S(t)=S(t-1)\left(1-\frac{b_t+c_t}{n_t}\right),\qquad F(364)=\sum_{t=1}^{364}S(t-1)\frac{b_t}{n_t} $$

Only days with a nonempty risk set contribute. The excess signal endpoint in percentage points is 100 times add-on incidence minus 100 times control incidence. The lineage-specific percentages are crude and may overlap. End-of-follow-up means of blood counts use completers. A marginal interpretation assumes independent censoring.

### Scope

The [imatinib label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=211ef2da-2868-4a77-8055-1cb2cd78e24b) and [safety inventory](../nonhematologic_safety_review.csv) describe risks outside these endpoints. The simulation omits drug-specific mortality, fluid retention, liver injury, infection, reproductive risks and clinically important drug interactions. A simulated count difference cannot establish tolerability.

## Simulation design and numerical checks

### Paired cohorts

Two independent seed sequences start at 31,000,000 and 41,000,000. Each contributed 1,200 primary draws. Every draw samples the parameters and generates a new cohort of 2,000 virtual adults. Common streams within the pair cover adherence, underlying events, their marks, laboratory error, loss to follow-up and death. The attended rate is the total number of events divided by total observed person-years, with a year defined as 365 days.

The [plan](ANALYSIS_PLAN.md) specifies the thresholds. The 2.5th and 97.5th draw percentiles mix parameter and finite-cohort variability. Mean standard errors use SD/√n. Clopper-Pearson intervals for threshold fractions address Monte Carlo sampling conditional on the stored calibration and distribution assumptions. They do not quantify uncertainty about the clinical truth. The joint rule requires an attended rate ratio (RR) ≤0.75 and excess signals ≤5 percentage points. Neither threshold incorporates nonhematologic toxicity.

### Precision and stopping

Use 2,000 bootstrap resamples of whole paired draws for the median standard errors. Both the mean and median standard errors must fall below 0.02 for the attended rate ratio and 0.5 percentage points for excess signals. The width of the exact 95% interval for the joint fraction must be at most two percentage points. The [pooled criteria](results/precision.csv) were met without extending either batch. The split in rare joint outcomes is reported separately.

### Within-draw variation

The first 100 draws from each sequence use three additional cohorts under the same parameters. For a scalar outcome, let W be the mean of 200 sample variances across the four replicates and B the variance of the 200 replicate means. Let k count replicates with both thresholds met within one draw.

$$ \widehat{V}_{\mathrm{cohort}}=W,\qquad \widehat{V}_{\mathrm{parameters}}=\max(0,B-W/4),\qquad D(k)=\frac{k(4-k)}{6} $$

D(k) is the fraction of unordered pairs of replicates that disagree. This analysis distinguishes finite-cohort variation from variation under the chosen distribution of inputs. Neither component measures uncertainty about an unmodeled mechanism.

### Integration and accounting

State updates are explicit at 0.25 day with bounded fractions, small positive floors and an exponential relaxation for reticulocytes. Within a step, production allocation precedes pool changes and the phosphorylated fraction precedes injury. The first ten matched draws per seed use 0.125-day steps and half-hourly exposure in a separate check. Mass-balance residuals test initialization. They do not prove conservation after numerical floors.

The audit tests denominator agreement, episode partitions, shared parameter generation and control pairing. Base R recalculates selected risk sets and arm-level endpoints. The [reproduction guide](REPRODUCE.md) describes the independent arithmetic and the second numerical environment.

## Interpreting the sensitivity comparisons

### Mechanisms

The [scenario definitions](../src/scenarios.py) operate on the sampled inputs before simulation. The [publication runner](../run_publication.py) selects the relevant alternatives. Each scenario retains its specified hematologic exposure model unless the corresponding override explicitly changes it. The name “no effect” refers to the absence of the two proposed direct efficacy pathways. Drug-related cytopenia and interruptions can still change HU exposure and event risk.

| Mechanism comparison | Change from the combined reference |
|---|---|
| No direct efficacy pathways | Set Emax and attendance shift to zero. Retain susceptibility and injury slopes. |
| Biomarker only | Retain membrane response, set event slopes and care shift to zero. |
| Care seeking only | Set membrane maximum and event slopes to zero. Use an attendance shift of 0.60. |
| Vascular only | Keep the membrane and blood-cell pathways. Set the care shift to zero. |
| Stronger care effect | Change the shift from 0.35 to 0.70, retaining membrane response. |
| No or strong membrane response | Set Emax to zero, or Emax to 0.95 with EC50 0.5 µmol/L. Keep the care shift. |

The care-only case disables feedback from changes in HU exposure to episode rates and uses a stronger attendance shift. To remove just the direct attendance shift, compare the vascular-only case with the combined reference. The zero membrane case isolates removal of direct membrane inhibition. Interruption-related effects can persist in the absence of both direct efficacy pathways.

### Thirteen further comparisons

| Domain | Change from the combined reference |
|---|---|
| Marrow and observation | Zero or double all imatinib suppression slopes, or add independent 15% visit variation to three counts. |
| HU and erythroid model | Restore the previous fitted model, restore the previous MCV relationship alone, smooth production over three days, vary residence with release, or scale three HU responses together by 0.8 or 1.2. |
| Schedule and exposure | Replace twice-daily administration by 200 mg once daily, set morning-evening adherence dependence to zero or one, or use nonlinear binding. |

The three scaled terms are HbF induction, the MCV coefficient and negative log erythroid retention. The previous fitted model disables the MCV correction in the cell-release equation and restores the earlier MCV relationship. The older MCV comparison alone retains corrected cell release.

Each alternative uses the identical 200 outer draws and streams from the reference subset. The [changes](results/paired_changes.csv) are alternative minus reference for each pair. A median of paired changes can differ from a difference of marginal medians. The scenarios have no assigned probabilities.

## Historical evaluation and transfer

### Trial reconstruction

The [MSH reconstruction](../evaluate_msh.py) uses reference parameters and the median SUSTAIN calibration. An inherited empirical factor increases the untreated rate. Historical SD floors for susceptibility and injury are 0.12 and 0.045. These choices differ from the add-on analysis.

$$ m=\exp\left[0.5\,\beta_S\times0.7\times0.85\times\frac{0.095-0.051}{0.28\times0.095}\right] $$

Pooled starting values and prior-event proportions of the [299 randomized adults](https://doi.org/10.1056/NEJM199505183322001) informed 4,000 profiles, shared across simulated HU and placebo arms. Trial-sized resamples of 152 and 147 were independent. We used median individual rates, times to first and second attended crisis from randomization, ACS risk and the last prescribed dose. A 91-week horizon with 12% assumed withdrawal, without an explicit death process, gave 19.65 months of mean observed follow-up versus 21 reported. The maximum-dose fraction depends on the study-end denominator.

The [titration code](../src/msh_policy.py) starts HU at 15 mg/kg/day with fortnightly checks, 12-week reviews and a ceiling of 35 mg/kg/day. Increments of 5 mg/kg/day reduce to 2.5 after toxicity. Borderline counts can postpone escalation. Repeated toxicity blocks a level. Anemia checks and maintenance rules approximate the [MSH protocol](https://biolincc.nhlbi.nih.gov/media/studies/MSH/Clinical_Protocol.pdf#page=40). There is no capsule reconciliation, transfusion process or event adjudication. Evaluating recovery after holds needs linked data.

### Control-arm checks

The [trial summary](https://biolincc.nhlbi.nih.gov/media/studies/MSH/PFU_Protocol.pdf#page=2) and [dose modification review](https://doi.org/10.1002/14651858.CD002202.pub3) describe the same participants. Distinguish [laboratory flags from recorded decisions](MSH_DIAGNOSTIC.md). A [separate comparison](MSH_LABORATORY.md) used [reported arm means](https://doi.org/10.1002/14651858.CD002202.pub2) at week 10 and the late assessment. Simulate visits at weeks 10 and 104, substituting week 90 or last observed visit for the latter in sensitivity checks. Subtract the early HU–placebo contrast from the late one. For this change, resample complete simulated profiles within each arm 2,000 times. The published aggregates lack visit overlap and covariance.

### Evidence roles

Paule and Tayo informed HU calibration. The French reticulocyte comparisons are descriptive because of possible overlap. Use ratios for the ambiguous count units in Guadeloupe. In Tanzania use within-person changes. The [Kinshasa comparison](KINSHASA_DIAGNOSTIC.md) uses annual means among completers and preserves uncertainty about attrition.

The [forward check](evaluation/forward_calibration.csv) used 200 fresh draws of 1,000 adults, each split into 25 disjoint groups of 40 sharing parameters. It compared the calibration approximation with the full HU model with and without a ceiling on prior events. This check, the extra MSH and Kinshasa results, the sign and batch analyses and the following diagnostics came after the freeze.

## What attendance can identify

### A bound under the assumed care shift

Holding the conditional ACS share fixed at 7% of baseline attendances, set a = 0.07p₀. Only the remaining episodes respond to θ. The smallest expected attendance ratio occurs at full engagement when θ is nonnegative. To achieve an attended rate ratio r with unchanged episode intensity, the minimum log-odds shift satisfies

$$ R_{\min}=\frac{a+(1-a)\,\mathrm{expit}[\mathrm{logit}(q_0)-\theta]}{p_0},\qquad \theta_{\min}=\mathrm{logit}(q_0)-\mathrm{logit}\left(\frac{rp_0-a}{1-a}\right) $$

This expression requires a < rp₀ < 1. At reference inputs, the minimum ratio is 0.848 and the minimum shift for r = 0.75 is 0.580. An underlying rate ratio no greater than 0.885 is then necessary to achieve r in expectation with θ = 0.35. Finite episode counts can fluctuate around these bounds. They constrain ratios of expected counts given the underlying events, without implying a causal interpretation.

### Diary reporting

The [ELIPSIS study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8057263/#F2) reported in-person contact for 35.9% of 114 self-reported events. The corresponding 20.5% of 346 crisis days has a different denominator. Of 37 participants aged 13 to 48, 20 were taking HU at entry and 35 completed the study. Diary compliance was 67%. Repeated events, selective reporting, ages, HU exposure and rules for merging days limit transport to the modeled cohort.

Let r now denote the reported share with direct contact. Suppose a whole event without in-person contact is v times as likely to be recorded as one with contact. If classification is accurate and records neither merge nor split episodes, the implied share with contact among all episodes is

$$ p=\frac{r v}{1-r+r v} $$

In the [sensitivity analysis](ATTENDANCE_DIAGNOSTIC.md), v of 0.5, 1 or 2 gives p of 0.219, 0.359 or 0.528. Overall completion cannot identify v.

### Two distinct perturbations

We set p = 0.359 and reused the 200 matched draws. In one contrast we multiplied the forward rate by p/p₀ after screening and preserved per-episode ACS risk. This holds episode histories fixed. In the other we kept the nominal attended intensity parameter fixed. That increases latent intensity on eligible days by p₀/p, with ACS probability per episode 0.07p. Discrete onsets and the three-day refractory period prevent exact preservation of attended counts. Both are post hoc illustrations. The two settings give median attended rate ratios of 0.925 and 0.923, yet HU-only underlying rates of 8.61 and 12.40 episodes per person-year.

## What a short assay can identify

### Partition and potency

With X(0) = 0 and a prescribed free-drug history, the linear effect compartment implies X(t) = K times the solution with K = 1. Multiplying partition K and half-maximal concentration by any common factor leaves the entire inhibition trajectory unchanged.

$$ \frac{E_{\max}\,b X(t)}{b\,EC_{50}+b X(t)}=\frac{E_{\max}X(t)}{EC_{50}+X(t)},\qquad b>0 $$

The [scale check](evaluation/partition_invariance.csv) includes missed doses, an interruption and two binding models. A measurement of cell-associated parent drug can constrain K only through a model linking the measured amount to unbound drug at the target.

### Time and exposure limits

In an idealized constant free bath C, define the fractional decline Y relative to an equilibrium vehicle, with forward rate f, removal rate r and effect-site equilibration rate k all expressed per day. Let T denote elapsed days.

$$ X(t)=KC(1-e^{-kt}),\qquad P_0=\frac{f}{f+r},\qquad Y(t)=1-P(t)/P_0 $$

$$ \frac{dY}{dt}=rE(t)-[r+f(1-E(t))]Y,\qquad Y(0)=0 $$

Abolishing new phosphorylation gives the bound Y(T) ≤ 1 − exp(−rT). With r = 1 per day it is 15.35% at four hours. Finite equilibration sharpens this result. Because Y is nonnegative and E is concave in time, the time-average inhibition cannot exceed its midpoint value.

$$ Y(T)\leq r\int_0^T E(t)\,dt \leq r T E(T/2) $$

At a fixed T the largest decline increases with E and decreases with f. For C = 0.04 µmol/L, k = 4 per day, K = 20, maximum inhibition 1 and EC50 = 0.2 µmol/L, the midpoint bound is 8.86%. Direct integration at these extremes gives 7.26% for the low-HbF pool and 7.40% for the high-HbF pool. With stable positive weights, the response of the mixture remains between the two.

The [integrating-factor calculation](assay/RESOLUTION.md) agrees with the [differential equation solver](../band3_kinetics.py). A higher reproducible decline could indicate different kinetics, an incorrect assumed parameter range, exposure changes or disagreement between assay and model state. A four-hour free measurement alone cannot establish a constant bath.

## Feasibility and paired precision



**Figure S1. Interpreting the experimental design.** A. The solid curve uses the reference low-HbF pool. The upper curve is the maximum over both cell classes and the specified membrane parameter ranges at fixed kinetics. B. The lines assume 75%, 85% and 95% donor usability with paired SD 0.20. The labels refer to 85% usability. The coverage requirement uses whole donors, which accounts for the steps.

### What the eight-donor pilot could resolve

The proposed laboratory study compares vehicle-normalized inhibition in autologous plasma minus washed cells at a common measured free concentration. A null paired contrast can indicate similar activity or inactivity. Report both matrix-specific estimates. At four hours and 0.04 µmol/L, the reference kinetic assumptions give a decline of about 0.2% in either class. An interval half-width of 10 percentage points cannot resolve a change of this size.

### Joint assurance

Let n donors independently yield usable pairs with probability u. Require at least six usable pairs and coverage of at least 80%. Given m pairs with normally distributed differences of SD σ, the 95% Student interval must have half-width no greater than h. For critical value t on m−1 degrees of freedom, the conditional probability of this width is

$$ W(m)=\Pr\left[\chi^2_{m-1}\leq (m-1)m\left(\frac{h}{\sigma\,t_{0.975,m-1}}\right)^2\right] $$

Sum W(m) times the binomial probability of m usable pairs over all m meeting coverage. With u = 0.85, σ = 0.20 and h = 0.10, [joint assurance](assay/joint_precision.csv) is 4.3% at eight enrolled and 80.7% at 30. These are planning examples. Correlated assay failures or informative loss of samples invalidate the assumptions. No observations from donors entered these calculations.
