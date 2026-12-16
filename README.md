# Bayesian Logistic Regression for Heart Disease Prediction

DTSC6010001 · Bayesian Data Analysis

Estimate the probability of the binary `HeartDisease` label using the
[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
compiled by fedesoriano.

## Reproduce the training run

The reference run used R 4.6.1, JAGS 5.0.2 with the glm module, rjags 5.6
and coda 0.19-4.1. Install JAGS first, then run
`install.packages(c("rjags", "coda"))` in R. Extract the original Kaggle
`heart.csv` to `data/heart.csv`.

In RStudio, open [HeartDisease.Rproj](HeartDisease.Rproj) and run the following
in the R console with the repository root as the working directory.

```r
source("R/prepare.R")
source("R/train.R")
source("R/diagnostics.R")
```

For a terminal run, use these commands from the repository root.

```sh
Rscript --vanilla R/prepare.R
Rscript --vanilla R/train.R
Rscript --vanilla R/diagnostics.R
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

## Load the fitted coefficients

```r
library(coda)
d <- readRDS("artifacts/prepared.rds")
model <- "full"  # or "reduced"
chains <- readRDS(paste0("results/", model, "_draws.rds"))
theta <- as.matrix(chains)
X <- cbind(intercept = 1, d$train$x[, d$features[[model]], drop = FALSE])
stopifnot(identical(colnames(theta), colnames(X)))
```

Each row of `theta` is one posterior draw. The `chains` object retains chain
identity. The `train` and `test` lists store row indices from the original
CSV, transformed matrices and labels under `id`, `x` and `y`.
