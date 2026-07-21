import geopandas as gpd
import pandas as pd

df = pd.read_csv('turkey_fires_combined.csv')

gdf_fires = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df.longitude, df.latitude),
    crs="EPSG:4326"
)

gdf_provinces = gpd.read_file("turkey_provinces.geojson")
print(gdf_provinces.columns.tolist())

joined = gpd.sjoin(gdf_fires, gdf_provinces[['shapeName', 'geometry']], 
                   how="left", predicate="within")

joined = joined.drop(columns=['geometry', 'index_right'])
joined.to_csv('turkey_fires_with_province.csv', index=False)
print(f"Toplam: {len(joined)} satır")
print(joined['shapeName'].value_counts().head(10))