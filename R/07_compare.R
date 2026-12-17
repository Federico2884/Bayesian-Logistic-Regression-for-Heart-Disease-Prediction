# 07 - Perbandingan model full dan reduced
source("R/05_fit.R")

suppressPackageStartupMessages(library(loo))

evaluate = function(name){
  y = prepared$train$y
  eta = linear_predictor(name)

  # Log-likelihood pointwise Bernoulli-logit: log plogis((2y - 1) * eta), ukuran S x N.
  ll = t(plogis((2 * y - 1) * eta, log.p = TRUE))
  fit_loo = loo(ll, r_eff = relative_eff(exp(ll), chain_id = attr(eta, "chain")))
  fit_waic = waic(ll)

  # DIC Spiegelhalter menggunakan deviance rata-rata dan deviance pada rerata posterior.
  deviance = -2 * rowSums(ll)
  d_hat = -2 * sum(plogis((2 * y - 1) * rowMeans(eta), log.p = TRUE))
  p_dic = mean(deviance) - d_hat

  # Data uji: peluang prediktif posterior P(y = 1) = rata-rata p atas draw.
  y_test = prepared$test$y
  p_test = rowMeans(plogis(linear_predictor(name, "test")))
  n1 = sum(y_test)
  n0 = length(y_test) - n1
  est = function(fit, row) fit$estimates[row, ]
  list(loo = fit_loo, summary = data.frame(
    model = name,
    elpd_loo = est(fit_loo, "elpd_loo")[1], elpd_loo_se = est(fit_loo, "elpd_loo")[2],
    p_loo = est(fit_loo, "p_loo")[1], looic = est(fit_loo, "looic")[1],
    max_pareto_k = max(pareto_k_values(fit_loo)),
    elpd_waic = est(fit_waic, "elpd_waic")[1], p_waic = est(fit_waic, "p_waic")[1],
    waic = est(fit_waic, "waic")[1],
    dic = mean(deviance) + p_dic, p_dic = p_dic,
    test_log_score = sum(dbinom(y_test, 1, p_test, log = TRUE)),
    test_brier = mean((p_test - y_test)^2),
    test_accuracy = mean((p_test > 0.5) == y_test),
    test_auc = (sum(rank(p_test)[y_test == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
  ))
}

# Evaluasi kedua model
fits = list(full = evaluate("full"), reduced = evaluate("reduced"))
report = do.call(rbind, lapply(fits, `[[`, "summary"))
print(report, row.names = FALSE, digits = 4)
write.csv(report, "results/model_comparison.csv", row.names = FALSE)

# Perbandingan LOO
comparison = as.data.frame(loo_compare(lapply(fits, `[[`, "loo")))

# loo < 2.10 menyimpan nama model sebagai rownames.
if(!"model" %in% names(comparison)){
  comparison$model = rownames(comparison)
}
print(comparison)
write.csv(comparison[, c("model", "elpd_diff", "se_diff")], "results/loo_compare.csv", row.names = FALSE)
