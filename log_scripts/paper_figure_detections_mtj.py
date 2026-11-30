"""
EPIC vs bEPIC detections for the MTJ 2024 M7 sequence (same layout as Fig. 2 of the Cascadia/EEW paper):
  (a) EPIC magnitude-time series of the ANSS catalog: detected = coloured (blue), not detected = gray
  (b) map of the EPIC locations at the version of minimum location error, over the ETAS prior
  (c), (d) the same for bEPIC (ETAS prior, station mask, calibrated sigma; yellow)
Bold rings = events detected by only one of the two.  Dashed line = M 3.5.

Detected = the log of that ANSS event holds an EPIC event that matches it (parsing_tools.match_event; any version, alerted or not).
EPIC  : log_files/MTJ-selected/MTJ_EPIC_50_25_grid
bEPIC : output/MTJ_station_masking_all_mags.csv (rerun_ETAS_from_logs_station_masking.py with MIN_USGS_MAG = None), every row is a detection
"""
#%%
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import parsing_tools
from benchmark.metrics import _haversine_km
from priors import SeismicPrior

HERE = Path(__file__).resolve().parent
CATALOG = ROOT / 'data/california/case_studies/MTJ_2024_M7/MTJ_M7_2024_catalog.parquet'
EPIC_LOGS = ROOT / 'log_files/MTJ-selected/MTJ_EPIC_50_25_grid'
BEPIC_CSV = HERE / 'output/MTJ_station_masking_all_mags.csv'
PRIOR_TT3 = ROOT.parent / 'bepic_etas_prior/etas_out/MTJ_2024_M7/per_event/etas_prior_20241205_184421.tt3'   # at the mainshock
MAX_DT_S = 30
M_LINE = 3.5
COLORS = {'EPIC': 'tab:blue', 'bEPIC': 'goldenrod'}

#%% ANSS catalog and detections
cat = pd.read_parquet(CATALOG).rename(columns={'id': 'anss_id', 'latitude': 'lat', 'longitude': 'lon'})
cat['time'] = pd.to_datetime(cat.time).dt.tz_convert('UTC').dt.tz_localize(None)
cat = cat.set_index('anss_id')

def epic_versions():
    """
    Every version of the matched EPIC event of each ANSS event: anss_id, lat, lon
    """
    rows = []
    d = EPIC_LOGS / 'epic' if (EPIC_LOGS / 'epic').is_dir() else EPIC_LOGS
    for p in sorted(d.glob('*.log')):
        if p.stem not in cat.index:
            # Skip log files not in our index
            continue

        # Read the EI lines
        ei = parsing_tools.read_ei(p)
        c = cat.loc[p.stem]
        eid = None if ei.empty else parsing_tools.match_event(ei, c.time, c.lat, c.lon, max_dt_s=MAX_DT_S)
        if eid is not None:
            rows.append(ei[ei.eventid == eid][['lat', 'lon']].assign(anss_id=p.stem))
        # Return a dataframe (per event)
    return pd.concat(rows, ignore_index=True)

# two runs: (1) EPIC and (2) bEPIC w/masking
runs = {'EPIC': epic_versions(), 'bEPIC': pd.read_csv(BEPIC_CSV)[['anss_id', 'lat', 'lon']]}
best = {}   # detected events with their location at the minimum-error version

# Iterate through the two runs
for name, v in runs.items():
    # Only keep vevents in our index
    v = v[v.anss_id.isin(cat.index)].copy()
    # Get teh error and filter the pd CSV file
    v['err'] = _haversine_km(cat.lat.loc[v.anss_id].values, cat.lon.loc[v.anss_id].values, v.lat.values, v.lon.values)

    # Group by earthquake, find the row label of smallest horizontal km error, get complete rows
    b = v.loc[v.groupby('anss_id').err.idxmin()].set_index('anss_id')

    # Left join and add time and mag
    best[name] = b.join(cat[['time', 'mag']])
    print(f'{name}: {len(b)} of {len(cat)} ANSS events detected; median min error {b.err.median():.1f} km')

#
only = {
    'EPIC': set(best['EPIC'].index) - set(best['bEPIC'].index), # Set in EPIC not in bEPIC
    'bEPIC': set(best['bEPIC'].index) - set(best['EPIC'].index) # Set in bEPIC not in EPIC
    }
print('only EPIC:', len(only['EPIC']), ' only bEPIC:', len(only['bEPIC']), ' both:', len(set(best['EPIC'].index) & set(best['bEPIC'].index)))

#%% Figure
plt.rcParams.update({'font.size': 10, 'font.family': 'sans-serif', 'figure.dpi': 150})
prior = SeismicPrior.from_tt3(str(PRIOR_TT3))
extent = [-126.8, -123.2, 39.6, 41.2]
proj = ccrs.PlateCarree()

# 4 panel figure - 
fig = plt.figure(figsize=(11, 6.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], hspace=0.28, wspace=0.12, left=0.07, right=0.97, top=0.94, bottom=0.08)
t0, t1 = cat.time.min() - pd.Timedelta(hours=12), cat.time.max() + pd.Timedelta(hours=12)

# get the run name, panel name for timeseries (tag_ts), and panel name for map (tag_map)
for row, (name, tag_ts, tag_map) in enumerate([('EPIC', '(a)', '(b)'), ('bEPIC', '(c)', '(d)')]):
    
    # Get the best location (closest to true)
    detected = best[name]

    ax = fig.add_subplot(gs[row, 0])

    # get the missed events
    miss = cat[~cat.index.isin(detected.index)]
    ax.scatter(miss.time, miss.mag, s=14, c='gray', alpha=0.5, edgecolors='none', label='Unmatched')
    ax.scatter(detected.time, detected.mag, s=30, c=COLORS[name], edgecolors='k', linewidths=0.3, alpha=0.9, label='Matched')
    
    # get the detected events
    o = detected[detected.index.isin(only[name])]
    ax.scatter(o.time, o.mag, s=45, facecolors='none', edgecolors='k', linewidths=1.8, zorder=5)

    # do panel formatting
    ax.axhline(M_LINE, color='k', ls='--', lw=0.8)
    ax.set_xlim(t0, t1)
    ax.set_ylabel('Magnitude')
    ax.set_title(f'{name} earthquake detections $n$: {len(detected)}', fontsize=10)
    ax.legend(loc='upper right', ncol=2, fontsize=9, framealpha=0.9)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y/%m/%d'))
    ax.text(-0.09, 1.02, tag_ts, transform=ax.transAxes, fontsize=12, fontweight='bold')
    if row == 1:
        ax.set_xlabel('Time')

    # Time for the map panel
    am = fig.add_subplot(gs[row, 1], projection=proj)
    am.set_extent(extent, crs=proj)
    am.add_feature(cfeature.LAND, facecolor='#f5f5f5', zorder=0)
    am.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=2)
    am.pcolormesh(prior.lons, prior.lats, prior.grid, cmap='YlOrRd', alpha=0.45, shading='auto', transform=proj, zorder=1,
                  vmax=np.percentile(prior.grid, 99.9))
    miss_m = miss  # undetected events in gray
    am.scatter(miss_m.lon, miss_m.lat, s=(miss_m.mag - 1).clip(0.5) ** 2 * 2.5, c='gray', alpha=0.5, edgecolors='none', transform=proj, zorder=3)
    am.scatter(detected.lon, detected.lat, s=(detected.mag - 1).clip(0.5) ** 2 * 2.5, c=COLORS[name], alpha=0.75, edgecolors='k', linewidths=0.3, transform=proj, zorder=4)
    
    # Map formatting
    am.set_xticks(np.linspace(-126.5, -123.5, 4), crs=proj)
    am.set_yticks(np.linspace(39.75, 41.0, 4), crs=proj)
    am.xaxis.set_major_formatter(LongitudeFormatter(number_format='.1f'))
    am.yaxis.set_major_formatter(LatitudeFormatter(number_format='.1f'))
    am.tick_params(labelsize=7)
    am.text(0.02, 0.97, tag_map, transform=am.transAxes, fontsize=12, fontweight='bold', va='top')

out = HERE / 'figures' / 'MTJ_detections_comp'
fig.savefig(out.with_suffix('.png'), dpi=300, bbox_inches='tight')
fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight')
print('Saved', out)
