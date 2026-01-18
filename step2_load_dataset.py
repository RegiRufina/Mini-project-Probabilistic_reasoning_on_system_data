import pandas as pd
df = pd.read_csv("hard_queue_data.csv")
print(df.head())
print("\n Dataset Information")
print(df.info())
print("\nMissing Values Count")
print(df.isnull().sum())
