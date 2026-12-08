import os
from ucimlrepo import fetch_ucirepo

# Download concrete dataset
concrete = fetch_ucirepo(id=165)

X = concrete.data.features
y = concrete.data.targets

# Display dataset information
print("METADATA:")
print(concrete.metadata)

print("\nVARIABLES:")
print(concrete.variables)

# Rename columns
X = X.copy()
X.columns = [
    "cement", "slag", "ash", "water",
    "superplastic", "coarse_agg", "fine_agg", "age"
]

y = y.iloc[:, 0].rename("strength")

# Save dataset
os.makedirs("data", exist_ok=True)
X.assign(strength=y).to_csv("data/concrete.csv", index=False)

print("\nDataset saved successfully!")
print("Shape:", X.shape)
print("Target shape:", y.shape)
print("\nFirst five rows:")
print(X.assign(strength=y).head())
