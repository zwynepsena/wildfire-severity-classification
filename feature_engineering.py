import pandas as pd
import numpy as np

def get_season(month):
    if month in [12, 1, 2]:
        return 1
    elif month in [3, 4, 5]:
        return 2
    elif month in [6, 7, 8]:
        return 3
    else:
        return 4

def main():
    df = pd.read_csv('turkey_fires_weather.csv')
    
    df['acq_date'] = pd.to_datetime(df['acq_date'])
    df['month'] = df['acq_date'].dt.month
    df['day_of_year'] = df['acq_date'].dt.dayofyear
    
    df['season'] = df['month'].apply(get_season)
    df['is_summer'] = df['month'].apply(lambda x: 1 if x in [6, 7, 8] else 0)
    df['year_trend'] = df['year'] - df['year'].min()
    df['is_night'] = (df['daynight'] == 'N').astype(int)
    
    conds = [
        df['frp'] < 10,
        (df['frp'] >= 10) & (df['frp'] <= 50),
        df['frp'] > 50
    ]
    choices = ['Low', 'Moderate', 'High']
    df['frp_category'] = np.select(conds, choices)
    
    leak_cols = ['brightness', 'bright_t31', 'scan', 'track']
    unused_cols = ['acq_date', 'acq_time', 'daynight', 'instrument', 'version', 'type', 'lat_round', 'lon_round', 'frp']
    df.drop(columns=leak_cols + unused_cols, inplace=True)
    
    weather_cols = ['temp_max', 'wind_max', 'humidity', 'precipitation']
    df.dropna(subset=weather_cols, how='all', inplace=True)
    
    train_raw = df[df['year'] < 2024].copy()
    test_raw = df[df['year'] == 2024].copy()
    
    train = pd.get_dummies(train_raw, columns=['satellite', 'shapeName'], dtype=int)
    test = pd.get_dummies(test_raw, columns=['satellite', 'shapeName'], dtype=int)
    
    test = test.reindex(columns=train.columns, fill_value=0)
    
    print("Train Class Distribution:")
    print(train['frp_category'].value_counts(normalize=True))
    
    print("\nTest Class Distribution:")
    print(test['frp_category'].value_counts(normalize=True))
    
    print(f"\nTrain Shape: {train.shape}")
    print(f"Test Shape: {test.shape}")
    
    print("\nFinal Feature List:")
    print(train.columns.tolist())
    
    train.to_csv('train_processed.csv', index=False)
    test.to_csv('test_processed.csv', index=False)

if __name__ == "__main__":
    main()
