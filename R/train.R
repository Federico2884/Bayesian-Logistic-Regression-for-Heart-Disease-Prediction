library(rjags)
load.module("glm")
prepared <- readRDS("artifacts/prepared.rds")

fit_model <- function(name, seed) {
  set.seed(seed)
  features <- prepared$features[[name]]
  X <- cbind(intercept = 1, prepared$train$x[, features])
  y <- prepared$train$y
  K <- ncol(X)

  # Prior Normal untuk intercept, prediktor kontinu, dan indikator.
  prior_sd <- c(1.5, ifelse(features %in% prepared$continuous, 0.5, 1))
  data_jags <- list(X = X, y = y, N = nrow(X), K = K, precision = 1 / prior_sd^2)

  # Prior predictive check
  theta <- matrix(rnorm(K * 2000, sd = prior_sd), nrow = K)
  p <- plogis(X %*% theta)
  y_rep <- matrix(rbinom(length(p), 1, p), nrow = nrow(X))
  q <- quantile(colMeans(y_rep), c(.025, .5, .975), names = FALSE)
  check <- data.frame(model = name, observed = mean(y), q025 = q[1], median = q[2],
                      q975 = q[3], extreme_probability_share = mean(p < .01 | p > .99))
  print(check)
  if (mean(y) < q[1] || mean(y) > q[3]) warning("Check the prior for ", name)

  # MCMC per chain: 1.000 adaptasi, 2.000 burn-in, 3.000 sampel posterior.
  initial <- lapply(1:4, function(i) {
    list(theta = rnorm(K, sd = prior_sd), .RNG.name = "base::Mersenne-Twister",
         .RNG.seed = seed + i)
  })
  model <- jags.model("models/logistic.bug", data = data_jags, inits = initial,
                      n.chains = 4, n.adapt = 1000)
  update(model, n.iter = 2000)
  draws <- coda.samples(model, "theta", n.iter = 3000)
  varnames(draws) <- colnames(X)
  saveRDS(draws, paste0("results/", name, "_draws.rds"))
  check
}

full_check <- fit_model("full", 28840)
reduced_check <- fit_model("reduced", 28850)
write.csv(rbind(full_check, reduced_check), "results/prior_predictive.csv", row.names = FALSE)
