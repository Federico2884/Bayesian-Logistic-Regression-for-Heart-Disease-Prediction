# 04 - Diagnostik MCMC
library(coda)

# Split R-hat berdasarkan peringkat dan jarak dari median.
rank_split_rhat = function(draws){
  half = nrow(draws) %/% 2
  parts = cbind(head(draws, half), tail(draws, half))
  rhat = function(values){
    scores = qnorm((rank(values) - 3/8) / (length(values) + 1/4))
    z = matrix(scores, nrow = half)
    within = mean(apply(z, 2, var))
    sqrt((half - 1) / half + var(colMeans(z)) / within)
  }
  max(rhat(parts), rhat(abs(parts - median(parts))))
}

diagnose = function(name){
  chains = readRDS(paste0("results/", name, "_draws.rds"))
  draws = as.matrix(chains)
  rhat = apply(as.array(chains), 2, rank_split_rhat)
  ess = effectiveSize(chains)
  sd_draws = apply(draws, 2, sd)
  ci = apply(draws, 2, quantile, c(.025, .975))

  # Trace plot
  png(paste0("results/", name, "_traces.png"), width = 1500,
      height = 330 * ceiling(ncol(draws) / 2), res = 130)
  par(mfrow = c(ceiling(ncol(draws) / 2), 2), mar = c(3, 4, 3, 1), las = 1)
  colors = c("#15627A99", "#B34C2899", "#47763A99", "#71489D99")
  traceplot(chains, col = colors, lty = 1, xlab = "")
  plot.new()
  legend("center", legend = paste("Chain", 1:4), col = colors, lwd = 3, bty = "n", ncol = 2)
  dev.off()

  # Gelman-Rubin tanpa membuang setengah awal karena burn-in sudah dilakukan.
  gelman = gelman.diag(chains, autoburnin = FALSE)

  # Geweke per chain: z-score rata-rata 10% awal vs 50% akhir.
  geweke = sapply(chains, function(chain) geweke.diag(chain)$z)

  # Autokorelasi rata-rata keempat chain.
  acf = autocorr.diag(chains, lags = 0:30)
  png(paste0("results/", name, "_autocorrelation.png"), width = 1500,
      height = 300 * ceiling(ncol(draws) / 3), res = 130)
  par(mfrow = c(ceiling(ncol(draws) / 3), 3), mar = c(3, 4, 3, 1), las = 1)
  for(j in colnames(draws)){
    plot(0:30, acf[, j], type = "h", lwd = 3, ylim = c(-0.1, 1), main = j, xlab = "", ylab = "ACF")
    abline(h = 0)
  }
  dev.off()

  data.frame(model = name, parameter = colnames(draws), mean = colMeans(draws),
             sd = sd_draws, lower95 = ci[1, ], upper95 = ci[2, ],
             rhat = rhat, ess_mean = ess, mcse_mean = sd_draws / sqrt(ess),
             gelman_psrf = gelman$psrf[, 1], gelman_upper = gelman$psrf[, 2],
             gelman_mpsrf = gelman$mpsrf, geweke_max_abs_z = apply(abs(geweke), 1, max),
             acf_lag1 = acf["Lag 1", ], acf_lag10 = acf["Lag 10", ])
}

# Ringkasan diagnostik kedua model
report = rbind(diagnose("full"), diagnose("reduced"))
print(report[, c("model", "parameter", "rhat", "ess_mean", "gelman_upper",
                 "geweke_max_abs_z", "acf_lag1")], row.names = FALSE)
write.csv(report, "results/diagnostics.csv", row.names = FALSE)
stopifnot(all(report$rhat < 1.01), all(report$ess_mean >= 400), all(report$gelman_upper < 1.1))
