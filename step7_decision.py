import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
import numpy as np
df = pd.read_csv("hard_queue_data.csv")
features = ["arrival_gap", "wait_time", "service_time", "queue_length"]
X = df[features]
y = df["label"]
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X)
nb = GaussianNB()
nb.fit(X_imputed, y)
df["P_problematic"] = nb.predict_proba(X_imputed)[:, 1]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)
kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)
cluster_means = df.groupby("cluster")["wait_time"].mean()
high_stress_cluster = cluster_means.idxmax()
df["high_risk"] = (df["P_problematic"] > 0.7) & (df["cluster"] == high_stress_cluster)
print("High stress cluster:", high_stress_cluster)
print("\nSample high-risk decisions:")
print(df[df["high_risk"] == True][features + ["P_problematic", "cluster", "label"]].head())
print("\n Confident but Wrong Case")
wrong_case = df[(df["P_problematic"] > 0.8) & (df["label"] == 0)].iloc[0]
print(wrong_case[features + ["P_problematic", "cluster", "label"]])
