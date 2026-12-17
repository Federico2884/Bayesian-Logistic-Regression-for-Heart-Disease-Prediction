# 02 - Imputasi, dummy encoding, dan standardisasi
source("R/01_eda.R")

# Imputasi dengan median data latih
medians = sapply(train[c("Cholesterol", "RestingBP")], median, na.rm = TRUE)
for(field in names(medians)){
  heart[[field]][is.na(heart[[field]])] = medians[field]
}

# Dummy encoding
stopifnot(!anyNA(heart), all(heart$HeartDisease %in% 0:1))
X = model.matrix(HeartDisease ~ ., heart, contrasts.arg = lapply(levels_by_field, contr.treatment))
X = X[, -1]  # Intercept ditambahkan saat training.

# Pusatkan semua prediktor, standardisasi hanya prediktor kontinu.
center = colMeans(X[train_id, ])
scale_by = setNames(rep(1, ncol(X)), colnames(X))
scale_by[continuous] = apply(X[train_id, continuous], 2, sd)
x_train = scale(X[train_id, ], center, scale_by)
x_test = scale(X[test_id, ], center, scale_by)

# Prediktor model full dan reduced
features = list(
  full = colnames(X),
  reduced = c("Age", "SexM", "RestingBP", "Cholesterol", "FastingBS", "CholesterolMissing")
)

# Data untuk training dan evaluasi
prepared = list(
  train = list(id = train_id, x = x_train, y = heart$HeartDisease[train_id]),
  test = list(id = test_id, x = x_test, y = heart$HeartDisease[test_id]),
  features = features, continuous = continuous,
  preprocessing = list(medians = medians, center = center, scale = scale_by, levels = levels_by_field)
)
dir.create("artifacts", showWarnings = FALSE)
saveRDS(prepared, "artifacts/prepared.rds")
