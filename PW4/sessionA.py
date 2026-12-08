import pandas as pd
import matplotlib.pyplot as plt
import os

# Load dataset
df = pd.read_csv("data/concrete.csv")

print("Original dataset shape:", df.shape)

# Count duplicates and missing values
print("\nDuplicate rows:", df.duplicated().sum())
print("\nMissing values:")
print(df.isna().sum())

# Remove duplicates
df = df.drop_duplicates().reset_index(drop=True)

print("\nCleaned dataset shape:", df.shape)

# Rebuild X and y
X = df.drop(columns="strength")
y = df["strength"]

# Descriptive statistics
print("\nDescriptive statistics:")
print(df.describe())

# Create results directory
os.makedirs("results", exist_ok=True)

# Strength vs cement
plt.figure(figsize=(8, 5))
plt.scatter(df["cement"], y, alpha=0.5)
plt.xlabel("Cement (kg/m3)")
plt.ylabel("Strength (MPa)")
plt.title("Concrete Strength vs Cement")
plt.savefig("results/strength_vs_cement.png", dpi=150)
plt.close()

# Strength vs age
plt.figure(figsize=(8, 5))
plt.scatter(df["age"], y, alpha=0.5)
plt.xlabel("Age (days)")
plt.ylabel("Strength (MPa)")
plt.title("Concrete Strength vs Age")
plt.savefig("results/strength_vs_age.png", dpi=150)
plt.close()

print("\nA2 completed. Plots saved in results/")

# ==========================================
# A3 - Train/Test Split
# ==========================================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n========== A3: DATA SPLIT ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# A4 - Linear Regression
# ==========================================
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Metrics
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

n = len(X_train)
p = X_train.shape[1]

adjusted_r2 = 1 - (1 - train_r2) * (n - 1) / (n - p - 1)

print("\n========== A4: LINEAR REGRESSION ==========")
print("Intercept:", model.intercept_)

print("\nCoefficients:")
for name, coef in zip(X.columns, model.coef_):
    print(f"{name}: {coef:.6f}")

print("\nRegression equation:")
equation = f"strength = {model.intercept_:.4f}"
for name, coef in zip(X.columns, model.coef_):
    equation += f" + ({coef:.4f} * {name})"
print(equation)

print("\nMetrics:")
print(f"Train RMSE: {train_rmse:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")
print(f"Test MAE: {test_mae:.4f}")
print(f"Train R2: {train_r2:.4f}")
print(f"Train adjusted R2: {adjusted_r2:.4f}")
print(f"Test R2: {test_r2:.4f}")

# Save metrics
pd.DataFrame([{
    "train_RMSE": train_rmse,
    "test_RMSE": test_rmse,
    "test_MAE": test_mae,
    "train_R2": train_r2,
    "train_adjusted_R2": adjusted_r2,
    "test_R2": test_r2
}]).to_csv("results/linear_regression.csv", index=False)

# Residual plot against age
residuals = y_test - y_test_pred

plt.figure(figsize=(8, 5))
plt.scatter(X_test["age"], residuals, alpha=0.6)
plt.axhline(0, color="red", linestyle="--")
plt.xscale("log")
plt.xlabel("Age (days, logarithmic scale)")
plt.ylabel("Residuals (MPa)")
plt.title("Linear Regression: Test Residuals vs Age")
plt.savefig("results/residuals.png", dpi=150)
plt.close()

print("\nA3 and A4 completed!")

# ==========================================
# A5 - Polynomial Regression
# ==========================================
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

poly_results = []

for degree in [1, 2, 3, 4]:

    poly = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )

    poly.fit(X_train, y_train)

    train_pred = poly.predict(X_train)
    test_pred = poly.predict(X_test)

    p = poly[0].n_output_features_
    n = len(X_train)

    tr_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    te_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

    tr_r2 = r2_score(y_train, train_pred)
    te_r2 = r2_score(y_test, test_pred)

    adj_r2 = 1 - (1 - tr_r2) * (n - 1) / (n - p - 1)

    poly_results.append({
        "degree": degree,
        "features": p,
        "train_RMSE": tr_rmse,
        "test_RMSE": te_rmse,
        "train_R2": tr_r2,
        "train_adjusted_R2": adj_r2,
        "test_R2": te_r2
    })

poly_df = pd.DataFrame(poly_results)

print("\n========== A5: POLYNOMIAL REGRESSION ==========")
print(poly_df.to_string(index=False))

poly_df.to_csv("results/polynomial_regression.csv", index=False)

print("\nA5 completed!")


# ========== A6: KNN AND DECISION TREE ==========

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Convert concrete strength into 3 classes
def classify_strength(value):
    if value < 25:
        return "Low"
    elif value < 50:
        return "Medium"
    else:
        return "High"

y_class = y.apply(classify_strength)

# Use the same train/test split
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

# KNN: scaling is important because features have different units/ranges
knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

knn.fit(X_train_c, y_train_c)
knn_pred = knn.predict(X_test_c)

# Decision Tree
tree = DecisionTreeClassifier(max_depth=5, random_state=42)
tree.fit(X_train_c, y_train_c)
tree_pred = tree.predict(X_test_c)

print("\n========== A6: CLASSIFICATION ==========")

# A6: BINARY CLASSIFICATION

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

# 1. Create binary target
y_class = (df["strength"] >= 40).astype(int)

print("\nClass proportions:")
print(y_class.value_counts(normalize=True))

# 2. Split the data
Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)


# KNN
K_values = [1, 3, 5, 7, 15, 25, 51, 101]

knn_results = []

for K in K_values:

    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=K)
    )

    knn.fit(Xc_train, c_train)

    train_acc = knn.score(Xc_train, c_train)
    test_acc = knn.score(Xc_test, c_test)

    knn_results.append({
        "K": K,
        "Train accuracy": train_acc,
        "Test accuracy": test_acc
    })

knn_df = pd.DataFrame(knn_results)

print("\nKNN RESULTS:")
print(knn_df.to_string(index=False))



import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.plot(knn_df["K"], knn_df["Train accuracy"],
         marker="o", label="Training accuracy")

plt.plot(knn_df["K"], knn_df["Test accuracy"],
         marker="s", label="Testing accuracy")

plt.xscale("log")
plt.xlabel("Number of neighbors (K)")
plt.ylabel("Accuracy")
plt.title("KNN: Training and Testing Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("results/A6_knn_accuracy.png")
plt.close()


# KNN with scaling
knn_scaled = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=7)
)

knn_scaled.fit(Xc_train, c_train)

scaled_accuracy = knn_scaled.score(Xc_test, c_test)

# KNN without scaling
knn_unscaled = KNeighborsClassifier(n_neighbors=7)

knn_unscaled.fit(Xc_train, c_train)

unscaled_accuracy = knn_unscaled.score(Xc_test, c_test)

print("\nKNN SCALING COMPARISON")
print("With scaling:", scaled_accuracy)
print("Without scaling:", unscaled_accuracy)


# Test stability across five random splits

print("\nKNN: FIVE RANDOM SPLITS")

accuracies = []

for seed in range(5):

    Xtr, Xte, ytr, yte = train_test_split(
        X, y_class,
        test_size=0.2,
        random_state=seed,
        stratify=y_class
    )

    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=7)
    )

    model.fit(Xtr, ytr)

    acc = model.score(Xte, yte)

    accuracies.append(acc)

    print(f"Random state {seed}: {acc:.4f}")

print("Mean accuracy:", sum(accuracies) / len(accuracies))
print("Spread:", max(accuracies) - min(accuracies))


# DECISION TREE

from sklearn.tree import DecisionTreeClassifier, export_text

depths = [1, 2, 3, 4, 5, 6, 8, None]

tree_results = []

for depth in depths:

    tree = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=depth,
        min_samples_leaf=1,
        random_state=0
    )

    tree.fit(Xc_train, c_train)

    train_acc = tree.score(Xc_train, c_train)
    test_acc = tree.score(Xc_test, c_test)

    tree_results.append({
        "Max depth": str(depth),
        "Leaves": tree.get_n_leaves(),
        "Train accuracy": train_acc,
        "Test accuracy": test_acc
    })

tree_df = pd.DataFrame(tree_results)

print("\nDECISION TREE RESULTS:")
print(tree_df.to_string(index=False))


plt.figure(figsize=(8, 5))

plt.plot(tree_df["Max depth"],
         tree_df["Train accuracy"],
         marker="o",
         label="Training accuracy")

plt.plot(tree_df["Max depth"],
         tree_df["Test accuracy"],
         marker="s",
         label="Testing accuracy")

plt.xlabel("Maximum tree depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Training vs Testing Accuracy")

plt.legend()
plt.grid(True)

plt.savefig("results/A6_tree_accuracy.png")
plt.close()


# Selected Decision Tree: depth 5

best_tree = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    min_samples_leaf=1,
    random_state=0
)

best_tree.fit(Xc_train, c_train)

print("\nSELECTED DECISION TREE")
print("Depth:", best_tree.get_depth())
print("Number of leaves:", best_tree.get_n_leaves())

print("\nTOP TWO LEVELS:")
print(export_text(
    best_tree,
    feature_names=list(X.columns),
    max_depth=2
))


# ==========================================
# A7: THE METRICS THAT MATTER
# ==========================================

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Create selected models

knn_final = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=7)
)

tree_final = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    min_samples_leaf=1,
    random_state=0
)

# 2. Train both models

knn_final.fit(Xc_train, c_train)
tree_final.fit(Xc_train, c_train)

# 3. Evaluate both models

models = {
    "KNN": knn_final,
    "Decision Tree": tree_final
}

metrics_results = []

for name, model in models.items():

    predictions = model.predict(Xc_test)

    tn, fp, fn, tp = confusion_matrix(
        c_test, predictions, labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(c_test, predictions)
    precision = precision_score(c_test, predictions, zero_division=0)
    recall = recall_score(c_test, predictions, zero_division=0)
    f1 = f1_score(c_test, predictions, zero_division=0)

    metrics_results.append({
        "Model": name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

metrics_df = pd.DataFrame(metrics_results)

print("\nA7: CLASSIFICATION METRICS")
print(metrics_df.to_string(index=False))

# Save metrics
os.makedirs("results", exist_ok=True)

metrics_df.to_csv(
    "results/A metrics.csv",
    index=False
)


# 4. Threshold comparison using KNN

probabilities = knn_final.predict_proba(Xc_test)[:, 1]

thresholds = [0.3, 0.5, 0.7, 0.9]

threshold_results = []

print("\nA7: KNN THRESHOLD COMPARISON")

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        c_test, predictions, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        c_test, predictions, zero_division=0
    )

    recall = recall_score(
        c_test, predictions, zero_division=0
    )

    threshold_results.append({
        "Threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": precision,
        "Recall": recall
    })

threshold_df = pd.DataFrame(threshold_results)

print(threshold_df.to_string(index=False))


from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance

print("\n========== A8: FEATURE IMPORTANCE ==========")

# Regression train/test split
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 1. Raw linear regression coefficients
linear_model = LinearRegression()
linear_model.fit(X_train_reg, y_train_reg)

raw_coefficients = linear_model.coef_

# 2. Standardized regression coefficients
standardized_model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

standardized_model.fit(X_train_reg, y_train_reg)

standardized_coefficients = (
    standardized_model.named_steps["linearregression"].coef_
)

# Classification data
y_class = (df["strength"] >= 40).astype(int)

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)

# 3. Decision Tree feature importance
tree_model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=6,
    min_samples_leaf=1,
    random_state=0
)

tree_model.fit(Xc_train, c_train)

tree_importance = tree_model.feature_importances_

# 4. KNN permutation importance
knn_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=7)
)

knn_model.fit(Xc_train, c_train)

knn_permutation = permutation_importance(
    knn_model,
    Xc_test,
    c_test,
    scoring="f1",
    n_repeats=20,
    random_state=0
)

# 5. Decision Tree permutation importance
tree_permutation = permutation_importance(
    tree_model,
    Xc_test,
    c_test,
    scoring="f1",
    n_repeats=20,
    random_state=0
)

# Create comparison table
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Raw coefficient": raw_coefficients,
    "Standardized coefficient": standardized_coefficients,
    "Tree importance": tree_importance,
    "KNN permutation": knn_permutation.importances_mean,
    "Tree permutation": tree_permutation.importances_mean
})

print("\nFEATURE IMPORTANCE TABLE:")
print(importance_df.round(4).to_string(index=False))

# Save table
os.makedirs("results", exist_ok=True)

importance_df.to_csv(
    "results/A8_feature_importance.csv",
    index=False
)

# Plot comparison
importance_columns = [
    "Standardized coefficient",
    "Tree importance",
    "KNN permutation",
    "Tree permutation"
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, column in zip(axes.flat, importance_columns):
    values = importance_df[column]

    if column == "Standardized coefficient":
        values = values.abs()

    ax.barh(importance_df["Feature"], values)
    ax.set_title(column)
    ax.set_xlabel("Importance")
    ax.invert_yaxis()

plt.tight_layout()
plt.savefig("results/A8_feature_importance.png", dpi=300)
plt.show()

print("\nA8 completed!")


print("\n========== PHYSICS BONUS ==========")

# Create physically informed features
X_physics = X.copy()

X_physics["age"] = np.log(X_physics["age"])

X_physics["water_binder_ratio"] = (
    X["water"] /
    (X["cement"] + X["slag"] + X["ash"])
)

# Split the transformed dataset
Xp_train, Xp_test, yp_train, yp_test = train_test_split(
    X_physics,
    y,
    test_size=0.2,
    random_state=42
)

# Train linear regression
physics_model = LinearRegression()
physics_model.fit(Xp_train, yp_train)

# Predictions
physics_predictions = physics_model.predict(Xp_test)

# Evaluation
physics_rmse = np.sqrt(
    mean_squared_error(yp_test, physics_predictions)
)

physics_r2 = r2_score(
    yp_test,
    physics_predictions
)

print("Number of features:", X_physics.shape[1])
print("Physics-informed Linear Regression:")
print("Test RMSE:", round(physics_rmse, 4))
print("Test R2:", round(physics_r2, 4))

# Compare with polynomial regression results from A5
comparison_df = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Polynomial Degree 2",
        "Polynomial Degree 3",
        "Polynomial Degree 4",
        "Physics-informed Linear Regression"
    ],
    "Number of features": [
        8, 44, 164, 494, X_physics.shape[1]
    ],
    "Test R2": [
        0.580170,
        0.768633,
        0.881268,
        -4.206130,
        physics_r2
    ]
})

print("\nMODEL COMPARISON:")
print(comparison_df.round(4).to_string(index=False))

comparison_df.to_csv(
    "results/physics_bonus_comparison.csv",
    index=False
)

print("\nPhysics bonus completed!")
