library(coda)
prepared <- readRDS("artifacts/prepared.rds")
# Prediktor linear untuk setiap baris (baris) dan draw posterior (kolom).
linear_predictor <- function(name, split = "train") {
  chains <- readRDS(paste0("results/", name, "_draws.rds"))
  theta <- as.matrix(chains)
  X <- cbind(intercept = 1, prepared[[split]]$x[, prepared$features[[name]], drop = FALSE])
  stopifnot(identical(colnames(theta), colnames(X)))
  eta <- X %*% t(theta)
  attr(eta, "chain") <- rep(seq_along(chains), each = niter(chains))
  eta
}
