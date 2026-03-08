📊 **Logistic Regression: Bank Subscription Prediction**

🔍 **Overview**  
This project analyzes the probability of a customer subscribing to a bank term deposit using Logistic Regression.  
The goal is to model classification probabilities and understand how customer attributes influence subscription outcomes.

This is an academic machine learning project focusing on model evaluation and diagnostics, not a production deployment.

📁 **Dataset**  
The dataset contains customer information collected during a bank marketing campaign.

The dataset includes variables such as:

age – Customer age  
job – Type of job  
marital – Marital status  
education – Education level  
balance – Account balance  
housing – Housing loan status  
loan – Personal loan status  
contact – Communication type  
campaign – Number of marketing contacts  

**Target Variable**

subscribed

Values:

yes → Customer subscribed to the term deposit  
no → Customer did not subscribe  

The dataset originally contains class imbalance, where the number of non-subscribers is significantly larger than subscribers.

🧠 **Methodology**

Logistic Regression Classification  
Train–test split for validation  
Handling class imbalance using upsampling  
Model evaluation using classification metrics, ROC curve, and AUC score  

**Logistic Regression Equation**

P(Y=1) = 1 / (1 + e^-(β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ))

🔍 **Model Diagnostics**

The following evaluation techniques were used to assess model performance.

📊 **Confusion Matrix**  
Actual vs predicted classifications were compared to identify True Positives, True Negatives, False Positives, and False Negatives.

📈 **Classification Metrics**  
Accuracy, Precision, Recall, and F1 Score were calculated to evaluate model performance.

📉 **ROC Curve**  
The Receiver Operating Characteristic (ROC) curve was plotted to analyze the trade-off between True Positive Rate and False Positive Rate at different thresholds.

📊 **AUC Score**  
Area Under the Curve (AUC) was used to measure the model’s ability to distinguish between subscribers and non-subscribers.

📌 **Results**

✅ Logistic Regression successfully classified customer subscription outcomes  
📊 Balanced dataset improved detection of the minority class  
📈 ROC curve indicated strong classification capability  
📉 AUC score demonstrated good separability between subscriber and non-subscriber classes

⚠️ **Limitations**

Logistic regression assumes a linear relationship between predictors and log-odds  
Model performance depends heavily on feature quality  
Categorical encoding choices may influence results  
Upsampling duplicates observations, which may introduce slight bias  

🔮 **Future Work**

Apply regularization techniques (L1/L2) to improve generalization  
Perform feature selection and feature importance analysis  
Compare performance with other classification algorithms such as Random Forest and Gradient Boosting  
Deploy the model using Streamlit or Flask  

🛠️ **Tools Used**

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

🧾 **Final Note**

This project demonstrates a complete machine learning workflow for a classification problem, including preprocessing, handling class imbalance, model training, and evaluation using ROC–AUC and classification metrics.

It emphasizes understanding model behavior and evaluation rather than simply fitting a classifier.
