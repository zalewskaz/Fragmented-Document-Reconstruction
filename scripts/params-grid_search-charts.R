library(dplyr)
library(ggplot2)

results_df <- read.csv(
  "./results/pairwise_grid_2026-12-15_00-25-17/results.csv",
  header = TRUE,
  sep = ","
)

# 1) Calculate score = 1 - ocr_cer
# 2) Group by doc_id and strips_n, calculate max score per group
# 3) Normalize each score by the group's max score
results_mod1 <- results_df %>%
  mutate(score = 1 - ocr_cer) %>%
  group_by(doc_id, strips_n) %>%
  mutate(
    max_score = max(score, na.rm = TRUE),
    normalized_score = score / max_score
  ) %>%
  ungroup()

# 4) Side-by-side boxplots for all 9 (matching_algorithm x scoring_function) combinations
p <- ggplot(
  results_mod1,
  aes(
    x = factor(matching_algorithm),
    y = normalized_score,
    fill = factor(scoring_function)
  )
) +
  geom_boxplot(position = position_dodge(width = 0.85), na.rm = TRUE) +
  ylim(0,1) +
  labs(
    title = "Normalized Score by Scoring Function and Matching Algorithm",
    x = "Matching Algorithm",
    y = "Normalized Score",
    fill = "Scoring Function"
  ) +
  theme_minimal()

print(p)




# check: table -- for each 