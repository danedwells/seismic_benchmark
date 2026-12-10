
#%%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import ConnectionPatch
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


#%%

df = pd.read_csv("output/California_Benchmark_station_masking.csv")
# get first version with ns > = 4
df = df[df['nS'] >= 4].sort_values('ver').drop_duplicates('anss_id')

# filter by error
df = df[df['epic_err_km']>40]
print(df['anss_id'])

ridgelat, ridgelon = 35.7695, -117.5993

extent = [-126, -110, 31, 42]

# Add the scatter of magnitude vs date

fig = plt.figure(figsize=(12, 12))

# --------------------------------------------------
# Map panel - left side, full height of both rows
# --------------------------------------------------
rect_map = [0.03, 0.03, 0.88, 0.88]
projection = ccrs.Mercator()
geodetic = ccrs.Geodetic(globe=ccrs.Globe(datum='WGS84'))
ax = plt.axes(rect_map, projection=projection)
ax.set_extent(extent)
ax.add_feature(cfeature.LAND,      facecolor='#f0f0f0', zorder=0)
ax.add_feature(cfeature.OCEAN,     facecolor='#d6eaf8', zorder=0)
ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=1)
ax.add_feature(cfeature.STATES,    linewidth=0.4, edgecolor='gray', zorder=1)
ax.scatter(df['lon'].values,df['lat'].values, transform=geodetic)
ax.scatter(ridgelon, ridgelat, marker ='*',s=500, c='yellow', edgecolor='k', transform = geodetic)
plt.show()

#%%