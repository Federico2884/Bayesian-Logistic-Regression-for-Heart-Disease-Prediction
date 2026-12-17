# 03 - Regresi logistik Bayesian
library(rjags)
load.module("glm")

prepared = readRDS("artifacts/prepared.rds")

fit_model = function(name, seed){
  set.seed(seed)
  features = prepared$features[[name]]
  X = cbind(intercept = 1, prepared$train$x[, features])
  y = prepared$train$y
  N = nrow(X)
  K = ncol(X)

  # Prior Normal untuk intercept, prediktor kontinu, dan indikator.
  prior_sd = c(1.5, ifelse(features %in% prepared$continuous, 0.5, 1))
  data_jags = list(X = X, y = y, N = N, K = K, precision = 1 / prior_sd^2)

  # Prior predictive check
  theta = matrix(rnorm(K * 2000, sd = prior_sd), nrow = K)
  p = plogis(X %*% theta)
  y_rep = matrix(rbinom(length(p), 1, p), nrow = N)
  q = quantile(colMeans(y_rep), c(.025, .5, .975), names = FALSE)
  check = data.frame(model = name, observed = mean(y), q025 = q[1], median = q[2],
                      q975 = q[3], extreme_probability_share = mean(p < .01 | p > .99))
  print(check)
  if(mean(y) < q[1] || mean(y) > q[3]){
    warning("Check the prior for ", name)
  }

  # Nilai awal untuk 4 chain
  inisial = lapply(1:4, function(i){
    list(theta = rnorm(K, sd = prior_sd), .RNG.name = "base::Mersenne-Twister",
         .RNG.seed = seed + i)
  })

  # Likelihood Bernoulli dan prior Normal
  modellogistik = jags.model("models/logistic.bug", data = data_jags,
                             inits = inisial, n.chains = 4, n.adapt = 1000)

  # Burn-in
  update(modellogistik, n.iter = 2000)

  # Sampel posterior
  params = "theta"
  hasil = coda.samples(modellogistik, variable.names = params, n.iter = 3000)
  varnames(hasil) = colnames(X)
  saveRDS(hasil, paste0("results/", name, "_draws.rds"))
  check
}

# Model full dan reduced
full_check = fit_model("full", 28840)
reduced_check = fit_model("reduced", 28850)
write.csv(rbind(full_check, reduced_check), "results/prior_predictive.csv", row.names = FALSE)
