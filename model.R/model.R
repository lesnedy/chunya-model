# R Code: Predict Default Rate using Economic Indicators

# Load libraries
install.packages(c("randomForest", "ggplot2", "caret"))
library(randomForest)
library(ggplot2)
library(caret)

# Load data
data <- read.csv("/home/lesnedy/Downloads/economic_default_rate_data.csvc")

# Define features and target
features <- c("inflation", "gdp", "capital_rate", "lending_rate", "export_rate", "import_rate")
target <- "default_rate"

# Split data into train and test (80% train, 20% test)
set.seed(42)
train_index <- createDataPartition(data[[target]], p = 0.8, list = FALSE)
train_data <- data[train_index, ]
test_data <- data[-train_index, ]

# Train Random Forest model
rf_model <- randomForest(default_rate ~ inflation + gdp + capital_rate + lending_rate + export_rate + import_rate,
                         data = train_data, ntree = 100, importance = TRUE)

# Predict on test set
predictions <- predict(rf_model, newdata = test_data)

# Model evaluation
r2 <- cor(test_data$default_rate, predictions)^2
mae <- mean(abs(test_data$default_rate - predictions))
rmse <- sqrt(mean((test_data$default_rate - predictions)^2))

cat("R-squared:", round(r2, 3), "\n")
cat("MAE:", round(mae, 3), "\n")
cat("RMSE:", round(rmse, 3), "\n")

# Plot feature importance
importance_df <- as.data.frame(importance(rf_model))
importance_df$Feature <- rownames(importance_df)
ggplot(importance_df, aes(x = reorder(Feature, `%IncMSE`), y = `%IncMSE`)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Feature Importance (%IncMSE)", x = "Feature", y = "% Increase in MSE") +
  theme_minimal()

# Plot Actual vs Predicted
plot(test_data$default_rate, predictions,
     xlab = "Actual Default Rate", ylab = "Predicted Default Rate",
     main = "Actual vs Predicted Default Rate")
abline(a = 0, b = 1, col = "red", lwd = 2)
