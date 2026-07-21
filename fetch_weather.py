import pandas as pd
import requests
import time

# Eksik koordinatları bul
weather = pd.read_csv('weather_data_final.csv')
all_coords = pd.read_csv('turkey_fires_with_province.csv')
all_coords['lat_round'] = (all_coords['latitude'] * 4).round() / 4
all_coords['lon_round'] = (all_coords['longitude'] * 4).round() / 4
unique_coords = all_coords[['lat_round', 'lon_round']].drop_duplicates()

fetched_coords = weather[['lat_round', 'lon_round']].drop_duplicates()
missing = unique_coords.merge(fetched_coords, on=['lat_round', 'lon_round'], how='left', indicator=True)
missing = missing[missing['_merge'] == 'left_only'].drop(columns=['_merge']).reset_index(drop=True)
print(f"Eksik koordinat: {len(missing)}")

all_results = []
error_log = []

for i, row in missing.iterrows():
    try:
        time.sleep(5)  # dakikalık limite takılmamak için 5 saniye
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": row['lat_round'],
                "longitude": row['lon_round'],
                "start_date": "2020-01-01",
                "end_date": "2024-12-31",
                "daily": "temperature_2m_max,windspeed_10m_max,relative_humidity_2m_max,precipitation_sum"
            },
            timeout=30
        )
        
        if r.status_code == 200:
            data = r.json()['daily']
            for j, date in enumerate(data['time']):
                all_results.append({
                    'lat_round': row['lat_round'],
                    'lon_round': row['lon_round'],
                    'acq_date': date,
                    'temp_max': data['temperature_2m_max'][j],
                    'wind_max': data['windspeed_10m_max'][j],
                    'humidity': data['relative_humidity_2m_max'][j],
                    'precipitation': data['precipitation_sum'][j]
                })
        else:
            error_log.append(f"HTTP {r.status_code} - {row['lat_round']},{row['lon_round']} - {r.text[:200]}")
            
    except Exception as e:
        error_log.append(f"Exception - {row['lat_round']},{row['lon_round']} - {str(e)}")
    
    if (i+1) % 50 == 0:
        # Her 50 koordinatta bir ara kaydet
        if all_results:
            new_df = pd.DataFrame(all_results)
            final = pd.concat([weather, new_df], ignore_index=True)
            final.to_csv('weather_data_final.csv', index=False)
            print(f"Progress: {i+1}/{len(missing)} | Kaydedildi!")

# Final kaydet
if all_results:
    new_df = pd.DataFrame(all_results)
    final = pd.concat([weather, new_df], ignore_index=True)
    final.to_csv('weather_data_final.csv', index=False)

if error_log:
    with open('weather_errors_retry.log', 'w') as f:
        f.write('\n'.join(error_log))
    print(f"Hata: {len(error_log)}")

print(f"Tamamlandı! Toplam: {len(final)} satır")