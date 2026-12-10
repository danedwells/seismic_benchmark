"""
Map one California benchmark event: USGS epicenter, triggered stations (EPIC sigma_and_prior log), stations available
for the event (CA_benchmark_<anss_id>.dat) and, optionally, every station in all_stations_available.dat.
"""
#%%
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import parsing_tools
from benchmark.usgs import get_usgs_event

EVENT_ID = 'us7000clvy'
# Suggestions, all with fewer than 10 available stations (count in brackets):
#   California-Nevada border   us7000clvy (9)
#   Off Washington / Canada    us60007f42 (7)   us70009dld (1)
#   Offshore Mendocino         nc73691661 (3)   nc73658540 (5)
#   Southern offshore islands  ci38216855 (4)   ci38624056 (4)   ci39013463 (4)   ci38624424 (5)
#   Baja California            ci39347679 (1)   us6000bfyt (1)   ci38385946 (2)   ci40238728 (2)
#                              ci39225768 (4)   ci39886887 (4)
# Also of interest: ci39126079 (101 available, near Anza), nc73133256 (offshore Petrolia)
SHOW_UNION = True        # also plot every station in all_stations_available.dat
HALF_WIDTH_KM = 150      # map half-width around the epicenter
RADIUS_KM = 100          # data collection radius of the EPIC replays

CH_DIR = ROOT / 'data' / 'channel_availability'
LOG = ROOT / 'log_files' / 'California_Benchmark-selected' / 'California_Benchmark_sigma_and_prior' / 'epic' / f'CA_benchmark_{EVENT_ID}.log'

def read_stations(name):
    """One row per net.sta.  The location code can be blank, so latitude / longitude are counted from the end."""
    rows = [l.split() for l in (CH_DIR / name).read_text().splitlines() if l and not l.startswith('#')]
    return pd.DataFrame([(f[0], f[1], float(f[-6]), float(f[-5])) for f in rows],
                        columns=['net', 'sta', 'lat', 'lon']).drop_duplicates(['net', 'sta'])

#%% Event, stations, triggers
g = get_usgs_event(EVENT_ID)
lon0, lat0 = g['geometry']['coordinates'][:2]
mag, t0 = g['properties']['mag'], pd.to_datetime(g['properties']['time'], unit='ms')

available = read_stations(f'CA_benchmark_{EVENT_ID}.dat')

# triggers of the EPIC event matching the USGS one; none if EPIC made no event
trig = pd.DataFrame(columns=['net', 'sta', 'lat', 'lon', 'ver'])
ei = parsing_tools.read_ei(LOG)
eventid = None if ei.empty else parsing_tools.match_event(ei, t0, lat0, lon0, max_dt_s=30)
if eventid is not None:
    trig = parsing_tools.read_eit(LOG)
    for c in ('eventid', 'ver', 'lat', 'lon'):
        trig[c] = pd.to_numeric(trig[c], errors='coerce')
    trig = trig[trig.eventid == eventid]
triggered = trig.sort_values('ver').drop_duplicates(['net', 'sta'])          # first version of each station

# alert version = first version with >= 4 distinct stations
n_sta = trig.drop_duplicates(['ver', 'net', 'sta']).groupby('ver').size()
alert_ver = n_sta[n_sta >= 4].index.min() if (n_sta >= 4).any() else -1
at_alert = triggered.ver <= alert_ver
print(f'{EVENT_ID}: {len(available)} stations available, {len(triggered)} triggered ({at_alert.sum()} by the alert version)')

#%% Map
dlat = HALF_WIDTH_KM / 111.19
dlon = dlat / np.cos(np.radians(lat0))
data = ccrs.PlateCarree()

fig = plt.figure(figsize=(11, 10))
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon0 - dlon, lon0 + dlon, lat0 - dlat, lat0 + dlat], crs=data)
ax.add_feature(cfeature.LAND, facecolor='#f0f0f0', zorder=0)
ax.add_feature(cfeature.OCEAN, facecolor='#d6eaf8', zorder=0)
ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=1)
ax.add_feature(cfeature.BORDERS, linewidth=0.8, zorder=1)
ax.add_feature(cfeature.STATES.with_scale('10m'), linewidth=0.4, edgecolor='gray', zorder=1)
ax.gridlines(draw_labels=['left', 'bottom'], linewidth=0.3, alpha=0.5)

if SHOW_UNION:
    union = read_stations('all_stations_available.dat')
    ax.scatter(union.lon, union.lat, marker='^', s=30, facecolor='none', edgecolor='gray', linewidth=0.7,
               transform=data, zorder=2, label='All Stations')
ax.scatter(available.lon, available.lat, marker='^', s=55, color='tab:blue', transform=data, zorder=3,
           label=f'Available for Event ({len(available)})')
for sel, color, label in ((at_alert, 'tab:red', 'Triggered by Alert'), (~at_alert, 'tab:orange', 'Triggered Later')):
    s = triggered[sel.astype(bool)]
    ax.scatter(s.lon, s.lat, marker='^', s=75, color=color, edgecolor='black', linewidth=0.5,
               transform=data, zorder=4, label=f'{label} ({len(s)})')
az = np.radians(np.linspace(0, 360, 361))
ax.plot(lon0 + RADIUS_KM / 111.19 * np.sin(az) / np.cos(np.radians(lat0)), lat0 + RADIUS_KM / 111.19 * np.cos(az),
        'k--', linewidth=1, transform=data, zorder=2, label=f'{RADIUS_KM} km Radius')
ax.scatter(lon0, lat0, marker='*', s=350, color='yellow', edgecolor='black', transform=data, zorder=5,
           label='USGS Epicenter')
ax.set_title(f'{EVENT_ID}   M{mag:.1f}   {t0:%Y-%m-%d %H:%M:%S} UTC\n{g["properties"]["place"]}')
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
fig.savefig(Path(__file__).resolve().parent / 'output' / f'station_map_{EVENT_ID}.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
