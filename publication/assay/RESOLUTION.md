# What could the paired pilot detect?

The laboratory plan treats eight donors as a feasibility study. Two separate questions determine whether an experiment could inform the model. Can the proposed analytical system resolve a small change within one matrix? Can a paired comparison estimate the difference between matrices precisely? The second question also depends on how many donors provide quantifiable free drug, usable controls and overlapping exposures in both matrices.



**Supplementary Figure 1. Interpreting the design targets.** A. The solid curve uses the reference parameters for the low-HbF pool. The upper curve takes the largest response across both pools and the full ranges of partition, potency and maximum inhibition with fixed kinetics. B. The lines assume 75%, 85% and 95% donor usability with a paired SD of 0.20. Each study must have ≥80% coverage, at least six evaluable donors and a two-sided 95% interval half-width ≤0.10. Requiring a whole number of donors creates the steps. The labels refer to 85% usability.

## What would contradict the four-hour assumptions?

With an equilibrium vehicle, write f for the forward phosphorylation rate and r for the rate of removal. Let P be the phosphorylated fraction, P₀ = f/(f+r), Y = 1 − P/P₀ and E the inhibition of new phosphorylation. The state equation is

**dY/dt = rE − [r + f(1−E)]Y, with Y(0) = 0.**

The [model appendix](../MODEL_SUPPLEMENT.md) defines the rates. For nonnegative constant free bath C, zero initial effect-site drug and positive equilibration rate k, the effect-site concentration is X(t) = KC[1−exp(−kt)]. The inhibition E(t) = Emax X(t)/(EC50+X(t)) increases with K and Emax and decreases with EC50. It is concave in time. Being the composition of an increasing concave saturation function and a concave concentration curve suffices for this property. At fixed r, the differential equation makes Y nondecreasing in E and nonincreasing in f. The largest response in either cell pool therefore occurs at K = 20, Emax = 1 and EC50 = 0.2 µmol/L. This is a property of the [chosen parameter ranges](../../src/priors.py).

Since Y is nonnegative, dY/dt ≤ r E(t). Integrating to time T and applying the midpoint bound for a concave function gives Y(T) ≤ rT E(T/2). With T = 4/24 days, k = 4 per day, r = 1 per day and C = 0.04 µmol/L, this gives an upper bound of 8.86% using the most favorable parameters. The more general bound 1 − exp(−rT) gives 15.35% for instantaneous complete blockade. Both hold under the stated conditions.

Integrating the full equation at the most favorable parameter combination gives a maximum decrease of 7.26% in the low-HbF pool and 7.40% in the high-HbF pool. With the default parameters the corresponding decreases are 0.191% and 0.198%. A mixture with constant positive contributions to the baseline readout stays between its two class values. At 0.04 µmol/L none of the 2,400 primary parameter sets exceeded a 10% decline in either class. Multiplying both rates by six while preserving the initial equilibrium gave 54 and 80 such declines, respectively. These are deterministic responses to assumed parameters, without measurement noise. No donor-level distribution is inferred.

The [calculation](../../assay_resolution.py) uses an integrating factor. For t between zero and T, define I(t,T) as the integral of E from t to T. With z = KC and a = EC50,

I(t,T) = Emax [z(T−t) − (a/k) log{[a+X(T)]/[a+X(t)]}]/(a+z).

Then Y(T) is the integral of r E(t) exp[−(r+f)(T−t)+f I(t,T)] over zero to T. The [response table](response_scale.csv) checks 96 and 192 quadrature nodes after substituting t = T u². It compares both default and extreme parameter values with the independent [Radau integration](../../band3_kinetics.py). The free baths at 0.04 and 5 µmol/L are theoretical. A nominal concentration in a published experiment does not establish free exposure.

A reproducible 10% signal at the common free exposure could challenge the kinetic model, the assumed parameter ranges, the exposure time course or the mapping from state to immunoblot. A single end-of-incubation free measurement does not demonstrate constant bath exposure. Examine temporal drug measurements, vehicle stability, matrix interference, relative cell composition, handling and quantification before attributing a discrepancy to biology. An analytical positive control has a separate purpose. It must demonstrate that the measurement system recognizes a low signal independently of the hypothesized drug response.

## What would a small or null measurement mean?

The [single-matrix calculation](single_matrix_scale.csv) is a design illustration. For eight evaluable donors and an assumed SD of 0.05 for fractional inhibition within plasma, a mean of 0.0578 gives an 80% probability that the lower end of a two-sided 95% Student interval exceeds zero. A mean of 0.1578 gives the same probability against a 0.10 margin. These calculations use the noncentral t distribution with n−1 degrees of freedom and noncentrality (mean−margin)√n/SD. Under a true mean of 0.00191, the probability of a lower limit above zero is about 3.1%. This calculation conditions on a given number of usable donors. It assumes normal independent donor responses and accurate exposure measurements. It does not apply to the primary difference between matrices. A wide interval containing zero would leave small effects unresolved.

## What is the probability of a useful paired interval?

For n enrolled donors, assume each independently provides both measurements with probability u. Let M be the number of usable pairs, distributed as Binomial(n,u). The [separate sizing calculation](donor_precision.csv) asks how many complete pairs give 80% assurance of a specified width under normal differences and how many enrolled donors give 90% assurance of retaining that fixed number. It does not require retaining 80% of those enrolled.

The [joint calculation](joint_precision.csv) enforces that additional coverage criterion. Let m₀ = max(6, ceiling(0.8n)). For each m ≥ m₀, let t be the 97.5th percentile of Student’s distribution on m−1 degrees of freedom. If the paired SD is σ and usability is independent of response, the probability of half-width ≤h conditional on m is the chi-squared CDF on m−1 degrees of freedom at (m−1)m[h/(σt)]². Sum this quantity times Pr(M=m) from m₀ through n. The probability refers to precision and completeness. No required direction of effect is involved.

| Enrolled | Required evaluable | Probability of enough pairs | Probability of enough pairs and width |
|---|---:|---:|---:|
| 8 | 7 | 65.7% | 4.3% |
| 29 | 24 | 73.8% | 69.5% |
| 30 | 24 | 84.7% | 80.7% |
| 35 | 28 | 85.6% | 85.1% |

These examples assume h = 0.10, σ = 0.20 and u = 0.85. With 32 enrolled the minimum increases to 26, reducing joint assurance to 78.8%. A shared processing failure can affect several donors and informative exclusions can bias a contrast. Increasing enrollment cannot fix those problems. Review technical variability, donor variation, concentration overlap, control failures, temporal stability and interval widths before designing any follow-up.
