
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Load the heart disease dataset
df = pd.read_csv("Heart_disease_cleveland_new.csv")

# Print dataset shape
print("Dataset shape:")
print(df.shape)

# Display first five rows
print("\nFirst five rows:")
print(df.head())

# Select four continuous variables
variables = ["age", "chol", "trestbps", "thalach"]

# Display descriptive statistics
print("\nDescriptive statistics:")
print(df[variables].describe())



 
# TASK 2: Visualize distributions

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, column in zip(axes.flatten(), variables):
    ax.hist(df[column], bins=20, edgecolor="black")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("heart_distributions.png")
plt.show()







from scipy.stats import shapiro

print("\n--- NORMALITY TEST (Shapiro-Wilk) ---")

for col in ["age", "chol", "trestbps", "thalach"]:
    statistic, p_value = shapiro(df[col])

    print(f"\n{col}:")
    print(f"Shapiro statistic: {statistic:.4f}")
    print(f"P-value: {p_value:.6f}")

    if p_value > 0.05:
        print("Conclusion: Approximately normal")
    else:
        print("Conclusion: Not normally distributed")







import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, sem

# Separate the two groups
disease = df[df["target"] == 1]["thalach"].dropna()
healthy = df[df["target"] == 0]["thalach"].dropna()

# Mann-Whitney U test
statistic, p_value = mannwhitneyu(
    disease, healthy, alternative="two-sided"
)

print("\n--- HEART RATE COMPARISON ---")
print(f"Mann-Whitney U statistic: {statistic:.4f}")
print(f"P-value: {p_value:.6f}")

if p_value < 0.05:
    print("Conclusion: The two groups differ significantly.")
else:
    print("Conclusion: No statistically significant difference.")

# Calculate means and standard errors
means = [disease.mean(), healthy.mean()]
errors = [sem(disease), sem(healthy)]

print("\nDisease group:")
print(f"Mean: {means[0]:.2f}")
print(f"Standard error: {errors[0]:.2f}")

print("\nHealthy group:")
print(f"Mean: {means[1]:.2f}")
print(f"Standard error: {errors[1]:.2f}")

# Plot means with error bars
plt.figure(figsize=(7, 5))

plt.bar(
    ["Heart disease", "Healthy"],
    means,
    yerr=errors,
    capsize=8
)

plt.ylabel("Maximum heart rate (thalach)")
plt.title("Mean maximum heart rate by health group")
plt.savefig("heart_rate_comparison.png")
plt.show()








from scipy.stats import spearmanr

# Calculate Spearman correlation
correlation, p_value = spearmanr(df["age"], df["thalach"])

print("\n--- AGE AND MAXIMUM HEART RATE ---")
print(f"Spearman correlation: {correlation:.4f}")
print(f"P-value: {p_value:.6f}")

if p_value < 0.05:
    print("The relationship is statistically significant.")
else:
    print("The relationship is not statistically significant.")

# Scatter plot
plt.figure(figsize=(7, 5))

plt.scatter(df["age"], df["thalach"], alpha=0.6)

plt.xlabel("Age (years)")
plt.ylabel("Maximum heart rate")
plt.title("Age vs Maximum Heart Rate")

plt.savefig("age_thalach_correlation.png")
plt.show()




from scipy.stats import spearmanr

# Load the chemical dataset
chem_df = pd.read_csv("chemicals_cancer.csv")

print("\n--- CHEMICAL DATASET ---")
print("Shape:", chem_df.shape)
print("\nColumns:")
print(chem_df.columns.tolist())

print("\nFirst five rows:")
print(chem_df.head())



# Task 6: Naive chemical analysis

benzene_corr, benzene_p = spearmanr(
    chem_df["benzene"], chem_df["malignancy"]
)

cadmium_corr, cadmium_p = spearmanr(
    chem_df["cadmium"], chem_df["malignancy"]
)

print("\n--- TASK 6: NAIVE CHEMICAL ANALYSIS ---")

print(f"Benzene correlation: {benzene_corr:.4f}")
print(f"Benzene p-value: {benzene_p:.6f}")

print(f"Cadmium correlation: {cadmium_corr:.4f}")
print(f"Cadmium p-value: {cadmium_p:.6f}")

if abs(benzene_corr) > abs(cadmium_corr):
    print("Naive conclusion: Benzene has the stronger association with malignancy.")
else:
    print("Naive conclusion: Cadmium has the stronger association with malignancy.")

# Scatter plots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(chem_df["benzene"], chem_df["malignancy"], alpha=0.5)
axes[0].set_xlabel("Benzene")
axes[0].set_ylabel("Malignancy")
axes[0].set_title("Benzene vs Malignancy")

axes[1].scatter(chem_df["cadmium"], chem_df["malignancy"], alpha=0.5)
axes[1].set_xlabel("Cadmium")
axes[1].set_ylabel("Malignancy")
axes[1].set_title("Cadmium vs Malignancy")

plt.tight_layout()
plt.savefig("chemical_correlations.png")
plt.show()



# Task 7: Investigating possible confounding variables

print("\n--- TASK 7: CONFOUNDING ANALYSIS ---")

# Correlations with malignancy
for col in ["benzene", "cadmium", "pollution_index", "age"]:
    corr, p_value = spearmanr(chem_df[col], chem_df["malignancy"])
    print(f"{col} vs malignancy:")
    print(f"  Spearman correlation: {corr:.4f}")
    print(f"  P-value: {p_value:.6f}")

# Correlations between the possible confounder and other variables
print("\n--- CORRELATIONS WITH POLLUTION INDEX ---")

for col in ["benzene", "cadmium", "age", "malignancy"]:
    corr, p_value = spearmanr(chem_df[col], chem_df["pollution_index"])
    print(f"{col} vs pollution_index: {corr:.4f}")

# Divide observations into four pollution-index groups
chem_df["pollution_group"] = pd.qcut(
    chem_df["pollution_index"],
    q=4,
    labels=["Low", "Medium-low", "Medium-high", "High"]
)

print("\n--- CHEMICAL CORRELATIONS WITHIN POLLUTION GROUPS ---")

for group in ["Low", "Medium-low", "Medium-high", "High"]:
    subset = chem_df[chem_df["pollution_group"] == group]

    print(f"\n{group} pollution group (n={len(subset)}):")

    for col in ["benzene", "cadmium"]:
        corr, p_value = spearmanr(
            subset[col],
            subset["malignancy"]
        )

        print(f"{col}: correlation = {corr:.4f}, p-value = {p_value:.6f}")


# BONUS: Category predictability

print("\n--- BONUS: CATEGORY PREDICTABILITY ---")

proportions = df["target"].value_counts(normalize=True)

print("Category proportions:")
print(proportions)

entropy = -np.sum(proportions * np.log2(proportions))

print(f"Entropy: {entropy:.4f} bits")
print(f"Maximum entropy: {np.log2(len(proportions)):.4f} bits")

print(f"Accuracy of majority-class guessing: {proportions.max():.2%}")




