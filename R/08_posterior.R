# 08 - Distribusi posterior dan odds ratio
library(coda)

prepared = readRDS("artifacts/prepared.rds")
colors = c(full = "#15627A", reduced = "#B34C28")

summarize = function(name){
  draws = as.matrix(readRDS(paste0("results/", name, "_draws.rds")))

  # Density posterior (skala log-odds) dengan area CI 95% yang diarsir.
  png(paste0("results/", name, "_densities.png"), width = 1500,
      height = 300 * ceiling(ncol(draws) / 3), res = 130)
  par(mfrow = c(ceiling(ncol(draws) / 3), 3), mar = c(3, 3, 3, 1), las = 1)
  for(j in colnames(draws)){
    d = density(draws[, j])
    ci = quantile(draws[, j], c(.025, .975))
    inside = d$x >= ci[1] & d$x <= ci[2]
    plot(d, main = j, xlab = "", ylab = "", zero.line = FALSE)
    polygon(c(ci[1], d$x[inside], ci[2]), c(0, d$y[inside], 0), col = paste0(colors[name], "55"), border = NA)
    abline(v = 0, lty = 2)
  }
  dev.off()

  # Odds ratio per perubahan 1 SD (kontinu) atau terhadap kategori referensi (biner).
  theta = draws[, -1]
  q = apply(exp(theta), 2, quantile, c(.025, .25, .5, .75, .975))
  data.frame(model = name, parameter = colnames(theta),
             unit_change = prepared$preprocessing$scale[colnames(theta)],
             or_median = q[3, ], lower95 = q[1, ], lower50 = q[2, ], upper50 = q[4, ],
             upper95 = q[5, ], prob_or_above_1 = colMeans(theta > 0))
}

# Ringkasan odds ratio
report = rbind(summarize("full"), summarize("reduced"))
print(report, row.names = FALSE, digits = 3)
write.csv(report, "results/odds_ratios.csv", row.names = FALSE)

# Interval plot: 50% (tebal) dan 95% (tipis) untuk kedua model.
params = rev(prepared$features$full)
png("results/odds_ratios.png", width = 1300, height = 1000, res = 130)
par(mar = c(4, 10, 2, 1), las = 1)
plot(NA, xlim = range(report$lower95, report$upper95), ylim = c(0.5, length(params) + 0.5),
     log = "x", yaxt = "n", xlab = "Odds ratio (log scale)", ylab = "")
abline(v = 1, lty = 2)
axis(2, seq_along(params), params, cex.axis = 0.8)
for(name in names(colors)){
  r = report[report$model == name, ]
  k = match(r$parameter, params) + ifelse(name == "full", 0.15, -0.15)
  segments(r$lower95, k, r$upper95, k, col = colors[name], lwd = 1.5)
  segments(r$lower50, k, r$upper50, k, col = colors[name], lwd = 5)
  points(r$or_median, k, pch = 19, col = colors[name])
}

legend("topleft", names(colors), col = colors, pch = 19, lwd = 3, bty = "n")
dev.off()
