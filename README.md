# Bayesian Logistic Regression for Heart Disease Prediction

DTSC6010001 · Bayesian Data Analysis

Estimate the probability of the binary `HeartDisease` label using the
[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
compiled by fedesoriano.

## Reproduce the training run

The reference run used R 4.6.1, JAGS 5.0.2 with the glm module, rjags 5.6,
coda 0.19-4.1 and loo 2.10.1. Install JAGS first, then run
`install.packages(c("rjags", "coda", "loo"))` in R. Extract the original Kaggle
`heart.csv` to `data/heart.csv`.

Open [HeartDisease.Rproj](HeartDisease.Rproj) in RStudio. The numbers show
the order of the analysis. Two modules load automatically.

| Module | Task |
| --- | --- |
| [01_eda.R](R/01_eda.R) | Read the data, split by class and summarize the training set. Loaded by 02. |
| [02_prepare.R](R/02_prepare.R) | Impute missing values, encode categories and standardize predictors. |
| [03_train.R](R/03_train.R) | Check priors and fit both models with JAGS. |
| [04_diagnostics.R](R/04_diagnostics.R) | Check convergence and plot the chains. |
| [05_fit.R](R/05_fit.R) | Compute linear predictors for each posterior draw. Loaded by 06 and 07. |
| [06_ppc.R](R/06_ppc.R) | Run posterior predictive checks. |
| [07_compare.R](R/07_compare.R) | Compare model fit and test predictions. |
| [08_posterior.R](R/08_posterior.R) | Plot posterior densities and summarize odds ratios. |

Run these six commands in the R console from the repository root.

```r
source("R/02_prepare.R")
source("R/03_train.R")
source("R/04_diagnostics.R")
source("R/06_ppc.R")
source("R/07_compare.R")
source("R/08_posterior.R")
```

For a terminal run, use these commands from the repository root.

```sh
Rscript --vanilla R/02_prepare.R
Rscript --vanilla R/03_train.R
Rscript --vanilla R/04_diagnostics.R
Rscript --vanilla R/06_ppc.R
Rscript --vanilla R/07_compare.R
Rscript --vanilla R/08_posterior.R
```

The [posterior draws](results/) and summaries are included. Run only the
preparation step if you need the matching design matrices for those draws.
Raw records and `artifacts/prepared.rds` stay local.

## Training data

The file contains 918 unique rows and 508 positive labels. We stratified
by `HeartDisease` with seed 2884. The training set contains 406 positive
and 328 negative labels. The remaining 184 rows are reserved for evaluation.

We treated 172 zero cholesterol values and one zero resting blood pressure
as missing. Training medians of 237 mg/dL and 130 mm Hg, respectively,
replace these values in both splits. Single imputation treats those estimates
as fixed. We retained the missing cholesterol indicator because the measurement
is absent in almost one fifth of the records. In training, 125 of 141 records
with missing cholesterol have a positive label, compared with 281 of 593
with a recorded value. This indicator may capture differences in data collection
and could behave differently in a new cohort.

![Distributions before imputation](results/training_distributions.png)

The positive group has a higher median age and a lower median maximum
heart rate in training. The groups overlap on each continuous predictor.
See the [continuous summaries](results/continuous.csv) and
[categorical counts](results/categories.csv).

## Two nested specifications

Both specifications use the same training rows, transformations and priors for
shared coefficients. The comparison asks how much the additional symptom,
ECG and exercise variables contribute beyond demographics and basic measurements.

| Model | Original variables | Slopes after encoding |
| --- | --- | ---: |
| Reduced | Age, Sex, RestingBP, Cholesterol, FastingBS | 6 |
| Full | All reduced variables plus ChestPainType, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope | 16 |

Both counts include `CholesterolMissing`. Training means center all columns.
We divide Age, RestingBP, Cholesterol, MaxHR and Oldpeak by their training
sample standard deviations after centering. Binary contrasts retain a unit
difference. Reference levels are F, ASY, Normal, N and Flat for Sex,
ChestPainType, RestingECG, ExerciseAngina and ST_Slope, respectively.
Both designs use additive effects with a linear log-odds scale.

## Likelihood, priors and posterior

For each design, let $x_i$ include a leading 1 and let $\theta$ contain
the intercept and slopes. Assume conditionally independent binary outcomes.
The response is 1 for heart disease and 0 for absence of heart disease.

$$
\eta_i=x_i^\top\theta,\qquad p_i=(1+\exp(-\eta_i))^{-1},\qquad
Y_i\mid x_i,\theta\sim\mathrm{Bernoulli}(p_i).
$$

Multiplying the Bernoulli probabilities and substituting the logistic link gives

$$
L(\theta)=\prod_i p_i^{y_i}(1-p_i)^{1-y_i}
=\prod_i \frac{\exp(y_i\eta_i)}{1+\exp(\eta_i)}.
$$

Use independent $\theta_j\sim\mathcal N(0,s_j^2)$ priors. The intercept
has $s_j=1.5$, allowing a broad range of probabilities at the centered
profile. Continuous slopes use $s_j=0.5$, placing roughly 95% prior mass on
odds ratios from 0.38 to 2.66 per standard deviation. Binary contrasts use
$s_j=1$, allowing larger differences between categories (approximately
0.14 to 7.10). Zero-centered slopes regularize large effects, including
those for sparse categories. [JAGS](models/logistic.bug) takes precision
$1/s_j^2$ as the second normal parameter.

Bayes' rule divides the likelihood times the prior by its integral over
the parameters. Dropping factors constant in $\theta$ yields

$$
p(\theta\mid X,y)
=\frac{L(\theta)p(\theta)}{\int L(u)p(u)\,du}
\propto \exp\left\{
\sum_i [y_i\eta_i-\log(1+\exp(\eta_i))]
-\frac12\sum_j\frac{\theta_j^2}{s_j^2}
\right\}.
$$

The logistic likelihood and normal prior are nonconjugate. We approximate
this posterior by MCMC.

## Prior and sampling checks

For each model, 2,000 prior simulations generated replicated labels at
the training predictors. The observed positive fraction (55.3%) falls
inside both central 95% intervals. The [prior check](results/prior_predictive.csv)
also records the fraction of individual probabilities below 0.01 or above 0.99.

JAGS selected the Holmes–Held sampler. Each of four independently seeded
chains used 1,000 adaptation iterations, 2,000 burn-in iterations and 3,000
retained iterations without thinning. Seeds for the R simulations are 28840
and 28850. Each JAGS chain adds its chain index to the model seed.

| Model | Prior positive fraction, central 95% | Extreme probabilities | Max R-hat | Min ESS for the mean |
| --- | ---: | ---: | ---: | ---: |
| [Full traces](results/full_traces.png) | 9.9–88.4% | 4.58% | 1.00127 | 3,379 |
| [Reduced traces](results/reduced_traces.png) | 7.5–92.9% | 1.44% | 1.00083 | 4,392 |

The [parameter summary](results/diagnostics.csv) includes equal-tailed
95% credible intervals, Monte Carlo standard errors, the larger of the
rank-normalized and folded split R-hat values, and coda's effective sample
size for the mean. The diagnostic script flags R-hat at or above 1.01 or
ESS below 400. All parameters passed these sampling checks.

## Convergence diagnostics

[04_diagnostics.R](R/04_diagnostics.R) also reports the coda diagnostics used in
class. Gelman–Rubin uses all retained draws (`autoburnin = FALSE`) because
burn-in was already discarded.

| Model | Max PSRF upper 97.5% | Multivariate PSRF | Geweke \|z\| > 1.96 | Lag-1 ACF | Max \|ACF\| at lag 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 1.0051 | 1.0029 | 7 of 68 | 0.32–0.55 | 0.036 |
| Reduced | 1.0032 | 1.0011 | 4 of 28 | 0.24–0.44 | 0.025 |

Every PSRF upper bound is below 1.01. Geweke compares the first 10% and
last 50% of each chain. Under stationarity, about 5% of z-scores exceed
1.96. Here 11 of 96 do, and the largest is 2.97 (ExerciseAnginaY, chain 3).
The exceedances fall on different chains and parameters, and R-hat and ESS
show no disagreement between chains. We therefore read them as noise
rather than drift. The [full](results/full_autocorrelation.png) and
[reduced](results/reduced_autocorrelation.png) autocorrelation plots show
that the chain-averaged ACF reaches zero within about 5 to 10 lags.

## Posterior predictive check

[06_ppc.R](R/06_ppc.R) draws one replicated label vector from each of the
12,000 posterior draws. It then compares the observed positive fraction with
the replicated fractions overall, within each binary column of the full
design, and within deciles of the posterior mean probability. `ppp` is the
mid-p posterior predictive p-value, $P(T_{rep} > T_{obs}) + \tfrac12 P(T_{rep} = T_{obs})$.

![Posterior predictive check](results/ppc.png)

For the full model, all 22 observed fractions fall inside the replicated
95% intervals ([table](results/ppc.csv)), with ppp between 0.16 and 0.89.
The decile rows test calibration. Predictions range from about 2% in the
lowest decile to 98% in the highest, and each observed fraction agrees with
its replicate. The group rows are a weak test for columns that enter the model,
because logistic regression with an intercept closely reproduces those margins.
They are informative for the reduced model, which omits chest pain, angina and
ST slope. It misses four groups. For example, it predicts 46% positive among
ST_SlopeUp patients, but 19% are positive. It predicts 64% among patients with
exercise angina, but 86% are positive.

## Model fit and comparison

[07_compare.R](R/07_compare.R) computes the pointwise Bernoulli log-likelihood
on the training data. The loo package gives PSIS-LOO and WAIC. DIC uses
$\bar D + p_D$ with $p_D = \bar D - D(\bar\theta)$. The 184 held-out rows
give an additional out-of-sample check using the posterior predictive
probability $\bar p_i$.

| Model | elpd_loo (SE) | p_loo | LOOIC | WAIC | DIC (p_D) | Test log score | Brier | Accuracy | AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | −238.7 (15.7) | 15.2 | 477.4 | 477.3 | 477.0 (15.5) | −68.1 | 0.111 | 86.4% | 0.910 |
| Reduced | −405.3 (12.5) | 6.7 | 810.5 | 810.5 | 810.3 (6.7) | −102.4 | 0.186 | 71.2% | 0.787 |

All three criteria favor the full model by about 333 deviance units. The
`loo_compare` difference is −166.6 elpd with SE 15.0 for the reduced model,
about 11 standard errors ([table](results/loo_compare.csv)). The effective
parameter counts (15.2 and 6.7) are slightly below the 17 and 7 coefficients
because the priors shrink the estimates. All Pareto k values are below 0.27, so
PSIS-LOO is reliable. WAIC flags one full-model observation with
p_waic of 0.44, which is above the 0.4 guideline. LOO is the preferred criterion
for that reason, although both give nearly the same value. On the test rows, the
full model also has a higher log score, a lower Brier score and a higher AUC.

## Posterior distributions and odds ratios

[08_posterior.R](R/08_posterior.R) writes density plots with the 95% credible
region shaded ([full](results/full_densities.png),
[reduced](results/reduced_densities.png)). It also writes an
[odds ratio table](results/odds_ratios.csv) with posterior medians, 50% and 95%
equal-tailed intervals and $P(\mathrm{OR} > 1)$. The `unit_change` column gives
one training SD for continuous predictors and 1 for binary contrasts.

![Odds ratios](results/odds_ratios.png)

Each odds ratio is conditional on the other predictors in the model.
Full-model posterior medians with 95% credible intervals:

| Predictor | Comparison | OR | 95% CI | P(OR > 1) |
| --- | --- | ---: | ---: | ---: |
| ST_SlopeUp | Up vs Flat | 0.10 | 0.06–0.16 | 0.000 |
| ChestPainTypeATA | ATA vs ASY | 0.22 | 0.11–0.42 | 0.000 |
| ST_SlopeDown | Down vs Flat | 0.27 | 0.12–0.66 | 0.002 |
| ChestPainTypeNAP | NAP vs ASY | 0.30 | 0.17–0.53 | 0.000 |
| ChestPainTypeTA | TA vs ASY | 0.39 | 0.17–0.89 | 0.013 |
| Oldpeak | +1.06 | 1.64 | 1.26–2.16 | 1.000 |
| FastingBS | > 120 mg/dL vs not | 2.64 | 1.49–4.79 | 0.999 |
| ExerciseAnginaY | Yes vs No | 2.85 | 1.71–4.78 | 1.000 |
| SexM | Male vs Female | 4.54 | 2.53–8.32 | 1.000 |
| CholesterolMissing | Missing vs recorded | 4.87 | 2.53–9.87 | 1.000 |
| Age | +9.3 years | 1.20 | 0.93–1.56 | 0.914 |
| Cholesterol | +52.8 mg/dL | 1.10 | 0.89–1.37 | 0.806 |
| RestingECGLVH | LVH vs Normal | 1.28 | 0.73–2.26 | 0.804 |
| RestingBP | +18.3 mm Hg | 1.03 | 0.80–1.33 | 0.583 |
| RestingECGST | ST vs Normal | 0.91 | 0.49–1.66 | 0.373 |
| MaxHR | +25.5 bpm | 0.92 | 0.70–1.21 | 0.271 |

An upsloping ST segment multiplies the odds of heart disease by about
0.10 relative to a flat slope. Every chest pain type has lower odds than
asymptomatic chest pain. Exercise angina, male sex, fasting blood sugar and ST
depression each raise the odds with at least 99.9% posterior probability.
The intervals for resting blood pressure, cholesterol, resting ECG and maximum
heart rate include 1 after adjustment.

Age shows how adjustment changes an estimate. In the reduced model the odds
ratio per 9.3 years is 1.71 (1.44–2.05). In the full model it falls to 1.20
(0.93–1.56), because the added ECG, angina and ST variables explain much of the
association with age. Cholesterol behaves similarly (1.23 reduced, 1.10 full).
The sex and missing-cholesterol effects barely change.

## Conclusions

- The MCMC chains converged for both models, according to R-hat, Gelman–Rubin,
  ESS, autocorrelation and Geweke.
- The full model reproduces the observed group rates and is well calibrated.
  The reduced model misses the groups defined by the variables it omits.
- PSIS-LOO, WAIC and DIC all prefer the full model by a wide margin. On the
  held-out rows it reaches 86.4% accuracy and an AUC of 0.910.
- ST slope, chest pain type, exercise angina, sex, fasting blood sugar and
  Oldpeak are the clearest predictors.
- The missing-cholesterol indicator has one of the largest odds ratios (4.87).
  It most likely reflects how the source cohorts recorded data rather than a
  biological effect, so it may not transfer to new data.
- The estimates are associations from observational data under a linear,
  additive log-odds model with single imputation. They are not causal effects.

## Load the fitted coefficients

```r
library(coda)
d = readRDS("artifacts/prepared.rds")
model = "full"  # or "reduced"
chains = readRDS(paste0("results/", model, "_draws.rds"))
theta = as.matrix(chains)
X = cbind(intercept = 1, d$train$x[, d$features[[model]], drop = FALSE])
stopifnot(identical(colnames(theta), colnames(X)))
```

Each row of `theta` is one posterior draw. The `chains` object retains chain
identity. The `train` and `test` lists store row indices from the original
CSV, transformed matrices and labels under `id`, `x` and `y`.
