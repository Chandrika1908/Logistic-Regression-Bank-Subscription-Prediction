import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.utils import resample, shuffle

# -----------------------------
# 1. Load Dataset
# -----------------------------
bank_df = pd.read_csv("bank.csv", sep=";")

# Rename target column
bank_df.rename(columns={"y":"subscribed"}, inplace=True)

print(bank_df.info())
print(bank_df.subscribed.value_counts())


# -----------------------------
# 2. Handle Class Imbalance
# -----------------------------
bank_no = bank_df[bank_df.subscribed == "no"]
bank_yes = bank_df[bank_df.subscribed == "yes"]

# Upsample minority class
bank_yes_upsampled = resample(bank_yes,
                              replace=True,
                              n_samples=len(bank_no),
                              random_state=42)

# Combine both classes
new_bank_df = pd.concat([bank_no, bank_yes_upsampled])

# Shuffle dataset
new_bank_df = shuffle(new_bank_df).reset_index(drop=True)


# -----------------------------
# 3. Feature Selection
# -----------------------------
X_features = list(new_bank_df.columns)
X_features.remove("subscribed")


# -----------------------------
# 4. Encode Categorical Variables
# -----------------------------
X = pd.get_dummies(new_bank_df[X_features], drop_first=True)

# Convert target variable to numeric
Y = new_bank_df.subscribed.map(lambda x: 1 if x=="yes" else 0)


# -----------------------------
# 5. Train Test Split
# -----------------------------
train_X, test_X, train_y, test_y = train_test_split(
    X, Y, test_size=0.3, random_state=42
)


# -----------------------------
# 6. Train Logistic Regression Model
# -----------------------------
model = LogisticRegression(max_iter=1000)

model.fit(train_X, train_y)


# -----------------------------
# 7. Predictions
# -----------------------------
pred_y = model.predict(test_X)


# -----------------------------
# 8. Compare Actual vs Predicted
# -----------------------------
results_df = pd.DataFrame({
    "Actual": test_y,
    "Predicted": pred_y
})

results_df = results_df.reset_index(drop=True)

print("\nActual vs Predicted values:")
print(results_df.head(10))


# -----------------------------
# 9. Confusion Matrix
# -----------------------------
cm = confusion_matrix(test_y, pred_y)

sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=["Not Subscribed","Subscribed"],
            yticklabels=["Not Subscribed","Subscribed"])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")
plt.show()


# -----------------------------
# 10. Classification Report
# -----------------------------
print("\nClassification Report")
print(classification_report(test_y, pred_y))


# -----------------------------
# 11. ROC AUC Score
# -----------------------------
probs = model.predict_proba(test_X)[:,1]

auc = roc_auc_score(test_y, probs)

print("AUC Score:", round(auc,2))


# -----------------------------
# 12. ROC Curve
# -----------------------------
fpr, tpr, thresholds = roc_curve(test_y, probs)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label="ROC Curve (AUC = %.2f)" % auc)

plt.plot([0,1],[0,1],'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()
plt.show()