# 06 - Posterior predictive check
source("R/05_fit.R")

set.seed(28860)
y = prepared$train$y

# Kelompok seluruh pasien dan kelompok dengan nilai dummy 1 sebelum pemusatan.
binary = setdiff(prepared$features$full, prepared$continuous)
groups = cbind(All = 1, (prepared$train$x[, binary] > 0) * 1)

# Simulasi data dari posterior
ppc = function(name){
  p = plogis(linear_predictor(name))
  y_rep = matrix(rbinom(length(p), 1, p), nrow(p))

  # Tambahkan desil probabilitas prediksi untuk cek kalibrasi.
  decile = cut(rowMeans(p), quantile(rowMeans(p), 0:10 / 10), labels = FALSE, include.lowest = TRUE)
  G = cbind(groups, sapply(1:10, function(k) (decile == k) * 1))
  colnames(G)[-seq_len(ncol(groups))] = paste0("Decile", 1:10)
  n = colSums(G)
  observed = drop(crossprod(G, y)) / n
  replicated = crossprod(G, y_rep) / n
  q = apply(replicated, 1, quantile, c(.025, .975))
  data.frame(model = name, statistic = colnames(G), n = n, observed = observed,
             replicated_mean = rowMeans(replicated), lower95 = q[1, ], upper95 = q[2, ],
             # Mid-p memberi bobot setengah pada nilai yang sama.
             ppp = rowMeans(replicated > observed) + rowMeans(replicated == observed) / 2)
}

report = rbind(ppc("full"), ppc("reduced"))
print(report, row.names = FALSE, digits = 3)
write.csv(report, "results/ppc.csv", row.names = FALSE)

# Proporsi aktual dan interval prediktif
png("results/ppc.png", width = 1500, height = 1000, res = 130)
par(mfrow = c(1, 2), mar = c(4, 10, 3, 1), las = 1)
for(name in c("full", "reduced")){
  r = report[report$model == name, ]
  k = rev(seq_len(nrow(r)))
  plot(NA, xlim = c(0, 1), ylim = range(k), yaxt = "n", main = name,
       xlab = "Proportion with heart disease", ylab = "")
  segments(r$lower95, k, r$upper95, k, lwd = 4, col = "#15627A99")
  points(r$observed, k, pch = 19, col = "#B34C28")
  axis(2, k, r$statistic, cex.axis = 0.8)
}

legend(0.62, max(k) - 1.4, cex = 0.85, c("Observed", "Replicated 95%"), pch = c(19, NA), lwd = c(NA, 4),
       col = c("#B34C28", "#15627A99"), bty = "n")
dev.off()
