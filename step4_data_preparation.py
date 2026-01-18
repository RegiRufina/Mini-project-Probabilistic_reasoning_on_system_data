import pandas as pd
from sklearn.impute import SimpleImputer
df = pd.read_csv("hard_queue_data.csv")
features = ["arrival_gap", "wait_time", "service_time", "queue_length"]
X = df[features]
y = df["label"]
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X)
print("Feature matrix shape:", X_imputed.shape)
print("Label vector shape:", y.shape)
print("\nFirst 5 labels:")
print(y.head())
