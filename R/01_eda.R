# 01 - Data pasien dan eksplorasi data latih
heart = read.csv("data/heart.csv", sep = ",", header = TRUE)
dir.create("results", showWarnings = FALSE)

# Nol pada dua pengukuran ini dianggap sebagai data hilang.
heart$Cholesterol[heart$Cholesterol == 0] = NA
heart$RestingBP[heart$RestingBP == 0] = NA
heart$CholesterolMissing = as.integer(is.na(heart$Cholesterol))

# Kategori pertama menjadi referensi.
levels_by_field = list(
  Sex = c("F", "M"), ChestPainType = c("ASY", "ATA", "NAP", "TA"),
  RestingECG = c("Normal", "LVH", "ST"), ExerciseAngina = c("N", "Y"),
  ST_Slope = c("Flat", "Down", "Up")
)
for(field in names(levels_by_field)){
  heart[[field]] = factor(heart[[field]], levels = levels_by_field[[field]])
}

# Ambil 20% dari setiap kelas untuk data uji.
set.seed(2884)
by_class = split(seq_len(nrow(heart)), heart$HeartDisease)
test_id = sort(unlist(lapply(by_class, function(ids){
  sample(ids, round(0.2 * length(ids)))
}), use.names = FALSE))
train_id = setdiff(seq_len(nrow(heart)), test_id)
train = heart[train_id, ]

# Jumlah pasien per kelas
split_counts = table(split = ifelse(seq_len(nrow(heart)) %in% test_id, "test", "train"),
                      label = heart$HeartDisease)
print(split_counts)
write.csv(as.data.frame(split_counts), "results/split_counts.csv", row.names = FALSE)

# Distribusi data latih sebelum imputasi
continuous = c("Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak")
stats = t(sapply(train[continuous], function(x){
  c(missing = sum(is.na(x)), quantile(x, na.rm = TRUE),
    mean = mean(x, na.rm = TRUE), sd = sd(x, na.rm = TRUE))
}))
colnames(stats) = c("missing", "min", "q25", "median", "q75", "max", "mean", "sd")
print(round(stats, 2))
write.csv(data.frame(feature = continuous, stats), "results/continuous.csv", row.names = FALSE)

# Variabel kategorik per kelas
categorical = c(names(levels_by_field), "FastingBS", "CholesterolMissing")
counts = lapply(categorical, function(field){
  tab = table(train[[field]], train$HeartDisease)
  data.frame(feature = field, category = rownames(tab), negative = tab[, "0"],
             positive = tab[, "1"], proportion_positive = tab[, "1"] / rowSums(tab))
})
counts = do.call(rbind, counts)
print(counts, row.names = FALSE)
write.csv(counts, "results/categories.csv", row.names = FALSE)

# Boxplot dan frekuensi kelas
png("results/training_distributions.png", width = 1350, height = 850, res = 140)
par(mfrow = c(2, 3), mar = c(3, 4, 3, 1), las = 1)
colors = c("#89C7BB", "#F5AB78")
for(field in continuous){
  boxplot(train[[field]] ~ train$HeartDisease, main = field, col = colors,
          names = c("Absent", "Present"), xlab = "", ylab = "")
}

barplot(table(train$HeartDisease), main = "Heart disease", col = colors,
        names.arg = c("Absent", "Present"))
dev.off()
