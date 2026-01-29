# CREDIT-CARD-FRAUD-DETECTION-USING-MACHINE-LEARNING
The Credit Card Fraud Detection System uses machine learning to identify fraudulent transactions by analyzing large volumes of transaction data. Data is preprocessed to handle missing values, normalize features, and prepare it for accurate fraud classification.
# Core logic for Credit Card Fraud Detection

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = pd.read_csv("creditcard.csv")  # dataset should have 'Class' column

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]   # 0 = Legit, 1 = Fraud

# 3. Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 5. Train ML model
model = LogisticRegression()
model.fit(X_train, y_train)

# 6. Prediction
y_pred = model.predict(X_test)

# 7. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
