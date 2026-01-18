import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
df = pd.read_csv("hard_queue_data.csv")
features = ["arrival_gap", "wait_time", "service_time", "queue_length"]
X = df[features]
y = df["label"]
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X)
nb = GaussianNB()
nb.fit(X_imputed, y)
probabilities = nb.predict_proba(X_imputed)
df["P_problematic"] = probabilities[:, 1]
print(df[features + ["P_problematic"]].head())
print("\nHigh Risk Requests")
print(df.sort_values("P_problematic", ascending=False)
        [features + ["P_problematic", "label"]].head(3))
print("\n Low Risk Requests")
print(df.sort_values("P_problematic", ascending=True)
        [features + ["P_problematic", "label"]].head(3))

