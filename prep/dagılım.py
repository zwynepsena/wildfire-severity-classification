import pandas as pd

df = pd.read_csv('turkey_fires_combined.csv')
print(df['frp'].describe())
print(f"\nFRP > 100: {(df['frp'] > 100).sum()} satır")
print(f"FRP > 500: {(df['frp'] > 500).sum()} satır")
print(f"\nAy dağılımı:")
df['month'] = pd.to_datetime(df['acq_date']).dt.month
print(df['month'].value_counts().sort_index())