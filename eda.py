import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def create_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Autumn'

def main():
    os.makedirs('results', exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    df = pd.read_csv('turkey_fires_weather.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Column names: {df.columns.tolist()}")
    
    missing = df.isnull().mean() * 100
    missing = missing[missing > 0]
    if not missing.empty:
        print("\nMissing value percentages:")
        print(missing)
    else:
        print("\nMissing value percentages: None")
    
    desc_cols = ['frp', 'temp_max', 'wind_max', 'humidity', 'precipitation']
    print("\nDescriptive statistics:")
    print(df[desc_cols].describe())
    
    print("\nTop 10 provinces by fire count:")
    print(df['shapeName'].value_counts().head(10))
    
    print("\nTop 10 provinces by average FRP:")
    print(df.groupby('shapeName')['frp'].mean().sort_values(ascending=False).head(10))
    
    print("\nFire count by year:")
    print(df['year'].value_counts().sort_index())
    
    conditions = [
        (df['frp'] < 10),
        (df['frp'] >= 10) & (df['frp'] <= 50),
        (df['frp'] > 50)
    ]
    choices = ['Low', 'Moderate', 'High']
    df['frp_class'] = np.select(conditions, choices, default='Unknown')
    
    print("\nFRP class distribution:")
    print(df['frp_class'].value_counts())
    
    # Preprocessing for plots
    df['log1p_frp'] = np.log1p(df['frp'])
    df['acq_date'] = pd.to_datetime(df['acq_date'])
    df['month'] = df['acq_date'].dt.month
    df['season'] = df['month'].apply(create_season)
    
    # 1. frp_distribution.png
    plt.figure(figsize=(10, 6))
    sns.histplot(df['log1p_frp'], bins=50, kde=True)
    plt.title('Distribution of log1p(FRP)')
    plt.tight_layout()
    plt.savefig('results/frp_distribution.png')
    plt.close()
    
    # 2. frp_by_month.png
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='month', y='frp', data=df)
    plt.yscale('log')
    plt.title('FRP by Month')
    plt.tight_layout()
    plt.savefig('results/frp_by_month.png')
    plt.close()
    
    # 3. frp_by_season.png
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='season', y='frp', data=df, order=['Winter', 'Spring', 'Summer', 'Autumn'])
    plt.yscale('log')
    plt.title('FRP by Season')
    plt.tight_layout()
    plt.savefig('results/frp_by_season.png')
    plt.close()
    
    # 4. frp_by_province_top15.png
    top15_prov = df.groupby('shapeName')['frp'].mean().sort_values(ascending=False).head(15).index
    plt.figure(figsize=(12, 6))
    sns.barplot(x='shapeName', y='frp', data=df[df['shapeName'].isin(top15_prov)], order=top15_prov, errorbar=None)
    plt.xticks(rotation=45, ha='right')
    plt.title('Top 15 Provinces by Mean FRP')
    plt.tight_layout()
    plt.savefig('results/frp_by_province_top15.png')
    plt.close()
    
    # 5. fires_by_year.png
    plt.figure(figsize=(10, 6))
    sns.countplot(x='year', data=df, color='steelblue')
    plt.title('Fire Count by Year')
    plt.tight_layout()
    plt.savefig('results/fires_by_year.png')
    plt.close()
    
    # 6. fire_map.png
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(df['longitude'], df['latitude'], c=df['log1p_frp'], cmap='hot', alpha=0.5, s=5)
    plt.colorbar(scatter, label='log1p(FRP)')
    plt.title('Fire Map')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.tight_layout()
    plt.savefig('results/fire_map.png')
    plt.close()
    
    # 7. correlation_heatmap.png
    num_cols = df.select_dtypes(include=[np.number]).columns
    plt.figure(figsize=(14, 10))
    sns.heatmap(df[num_cols].corr(), annot=False, cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('results/correlation_heatmap.png')
    plt.close()
    
    # 8. weather_distributions.png
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(df['temp_max'].dropna(), bins=30, ax=axes[0, 0], kde=True)
    axes[0, 0].set_title('Temperature Max Distribution')
    
    sns.histplot(df['wind_max'].dropna(), bins=30, ax=axes[0, 1], kde=True)
    axes[0, 1].set_title('Wind Max Distribution')
    
    sns.histplot(df['humidity'].dropna(), bins=30, ax=axes[1, 0], kde=True)
    axes[1, 0].set_title('Humidity Distribution')
    
    sns.histplot(df['precipitation'].dropna(), bins=30, ax=axes[1, 1], kde=True)
    axes[1, 1].set_title('Precipitation Distribution')
    
    plt.tight_layout()
    plt.savefig('results/weather_distributions.png')
    plt.close()

if __name__ == "__main__":
    main()
