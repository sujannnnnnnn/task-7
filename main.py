# ===============================================
# SVM Classification using breast-cancer.csv
# ===============================================

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 2. Load CSV dataset
df = pd.read_csv("breast-cancer.csv")   # <-- Make sure the file is in the same folder or give full path
print("Dataset shape:", df.shape)
print(df.head())

# 3. Handle missing values if any
print("\nMissing values per column:\n", df.isnull().sum())
df = df.dropna()   # Drop missing rows (or use imputation if needed)

# 4. Encode categorical columns (if diagnosis is text like 'M' or 'B')
if df['diagnosis'].dtype == 'object':
    le = LabelEncoder()
    df['diagnosis'] = le.fit_transform(df['diagnosis'])  # M→1, B→0

# 5. Separate features and labels
X = df.drop(columns=['diagnosis'])   # Features
y = df['diagnosis']                  # Target

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

# 6. Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7. Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 8. Train Linear SVM
svm_linear = SVC(kernel='linear', C=1.0, random_state=42)
svm_linear.fit(X_train, y_train)

y_pred_linear = svm_linear.predict(X_test)
print("\n=== Linear SVM Performance ===")
print("Accuracy:", accuracy_score(y_test, y_pred_linear))
print(confusion_matrix(y_test, y_pred_linear))
print(classification_report(y_test, y_pred_linear))

# 9. Train Non-linear SVM (RBF Kernel)
svm_rbf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_rbf.fit(X_train, y_train)

y_pred_rbf = svm_rbf.predict(X_test)
print("\n=== RBF SVM Performance ===")
print("Accuracy:", accuracy_score(y_test, y_pred_rbf))
print(confusion_matrix(y_test, y_pred_rbf))
print(classification_report(y_test, y_pred_rbf))

# 10. Hyperparameter Tuning
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 0.01, 0.1, 1]
}
grid_search = GridSearchCV(
    SVC(kernel='rbf'),
    param_grid,
    cv=5,
    scoring='accuracy'
)
grid_search.fit(X_train, y_train)

print("\n=== Best Parameters from GridSearch ===")
print("Best Parameters:", grid_search.best_params_)
print("Best CV Score:", grid_search.best_score_)

# 11. Cross-validation using best model
best_model = grid_search.best_estimator_
cv_scores = cross_val_score(best_model, X, y, cv=5)
print("\nCross-validation scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())
