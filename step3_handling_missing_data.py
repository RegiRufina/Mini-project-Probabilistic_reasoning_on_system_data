import pandas as pd
from sklearn.impute import SimpleImputer
df = pd.read_csv("hard_queue_data.csv")
features = ["arrival_gap", "wait_time", "service_time", "queue_length"]
X = df[features]
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X)
X_imputed_df = pd.DataFrame(X_imputed, columns=features)
print("Missing values after imputation:")
print(X_imputed_df.isnull().sum())
