import pandas as pd
import glob

files = [
    'modis_2020_Turkey.csv',
    'modis_2021_Turkey.csv', 
    'modis_2022_Turkey.csv',
    'modis_2023_Turkey.csv',
    'modis_2024_Turkey.csv'
]

dfs = []
for f in files:
    df = pd.read_csv(f)
    df['year'] = f.split('_')[1]
    print(f"{f}: {len(df)} satır")
    dfs.append(df)

combined = pd.concat(dfs, ignore_index=True)
print(f"\nToplam: {len(combined)} satır")
print(f"Kolonlar: {combined.columns.tolist()}")
combined.to_csv('turkey_fires_combined.csv', index=False)
print("Kaydedildi!")