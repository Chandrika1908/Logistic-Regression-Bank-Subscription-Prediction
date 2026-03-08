📊 Logistic Regression: Bank Subscription Prediction
🔍 Overview

This project analyzes the probability of a customer subscribing to a bank term deposit using Logistic Regression.

The goal is to model classification probabilities and understand how customer attributes influence subscription outcomes.

This is an academic machine learning project focusing on model evaluation and diagnostics, not a production deployment.

📁 Dataset

The dataset contains customer information collected during a bank marketing campaign.

Features include:

age – Customer age

job – Type of job

marital – Marital status

education – Education level

balance – Account balance

housing – Housing loan status

loan – Personal loan status

contact – Communication type

campaign – Number of marketing contacts

Target Variable
subscribed

Values:

yes → Customer subscribed to the term deposit
no → Customer did not subscribe

The dataset originally contains class imbalance, where the number of non-subscribers is significantly larger than subscribers.

🧠 Methodology
Logistic Regression Classification

Logistic regression was used to estimate the probability of customer subscription.

Train–Test Split

The dataset was divided into:

70% Training Data

30% Testing Data

Class Imbalance Handling

Since the dataset contained more "no" responses, upsampling of the minority class was applied to balance the dataset before training.

Logistic Regression Equation
𝑃
(
𝑌
=
1
)
=
1
1
+
𝑒
−
(
𝛽
0
+
𝛽
1
𝑋
1
+
𝛽
2
𝑋
2
+
.
.
.
+
𝛽
𝑛
𝑋
𝑛
)
P(Y=1)=
1+e
−(β
0
	​

+β
1
	​

X
1
	​

+β
2
	​

X
2
	​

+...+β
n
	​

X
n
	​

)
1
	​


Where:

𝑌
Y = subscription outcome

𝑋
X = predictor variables

𝛽
β = model coefficients

The sigmoid function converts the linear combination of predictors into probabilities between 0 and 1.

🔍 Model Diagnostics

The following evaluation techniques were used to assess the model performance.

📊 Confusion Matrix

A confusion matrix compares actual vs predicted classifications.

	Predicted Yes	Predicted No
Actual Yes	True Positive	False Negative
Actual No	False Positive	True Negative

This helps evaluate the model’s classification accuracy and error types.

📈 Classification Metrics

The model performance was evaluated using:

Accuracy

Precision

Recall

F1 Score

These metrics help understand how well the model identifies customers who actually subscribe.

📉 ROC Curve

The Receiver Operating Characteristic (ROC) curve plots:

True Positive Rate

False Positive Rate

It shows how the classifier performs at different probability thresholds.

📊 AUC Score

The Area Under the ROC Curve (AUC) measures the model’s ability to distinguish between subscribers and non-subscribers.

AUC close to 1 → strong classification model

AUC near 0.5 → random classifier

📌 Results

✅ Logistic Regression successfully classified customer subscription outcomes
📊 Balanced dataset improved detection of minority class
📈 ROC curve demonstrated good classification performance
📉 AUC score indicated strong separability between subscriber and non-subscriber classes

⚠️ Limitations

Logistic regression assumes a linear relationship between predictors and log-odds

Model performance depends heavily on feature quality

Some categorical features may require better encoding or grouping

Upsampling duplicates observations, which may introduce slight bias

🔮 Future Work

Apply regularization techniques (L1/L2) to improve generalization

Perform feature selection and importance analysis

Compare performance with other classification models:

Random Forest

Gradient Boosting

Support Vector Machines

Deploy the model using Streamlit or Flask

🛠️ Tools Used

Python

Pandas

NumPy

Matplotlib

Seaborn

Scikit-learn

🧾 Final Note

This project demonstrates the complete machine learning workflow for a classification problem, including preprocessing, handling class imbalance, model training, and evaluation using ROC–AUC and classification metrics.

It emphasizes understanding model behavior and evaluation rather than simply fitting a classifier.