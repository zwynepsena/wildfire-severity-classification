# merge_weather.py
import pandas as pd

# Ana veri yükle
fire = pd.read_csv('turkey_fires_with_province.csv')
fire['lat_round'] = (fire['latitude'] * 4).round() / 4
fire['lon_round'] = (fire['longitude'] * 4).round() / 4
fire['acq_date'] = pd.to_datetime(fire['acq_date']).dt.strftime('%Y-%m-%d')

# Meteoroloji yükle
weather = pd.read_csv('weather_data_final.csv')
weather['acq_date'] = pd.to_datetime(weather['acq_date']).dt.strftime('%Y-%m-%d')

# Merge — lat_round, lon_round, acq_date üzerinden
merged = fire.merge(weather, on=['lat_round', 'lon_round', 'acq_date'], how='left')

# Sonuç
print(f"Toplam satır: {len(merged)}")
print(f"Meteoroloji dolu: {merged['temp_max'].notna().sum()}")
print(f"Meteoroloji boş: {merged['temp_max'].isna().sum()}")
print(f"Doluluk oranı: {merged['temp_max'].notna().sum()/len(merged)*100:.1f}%")
print(f"\nKolonlar: {list(merged.columns)}")

# Kaydet
merged.to_csv('turkey_fires_weather.csv', index=False)
print("\nKaydedildi: turkey_fires_weather.csv")