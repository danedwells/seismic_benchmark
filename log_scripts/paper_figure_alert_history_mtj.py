"""
Performance and alerting contours for one event (default: the largest MTJ aftershock, nc75103356, M 5.3), EPIC vs bEPIC:
  (a) location error (km) vs seconds since origin time, one point per version
  (b) magnitude vs seconds since origin time, dashed line = ANSS magnitude
  (c) MMI IV alert area of EPIC and bEPIC: the UNION of the octagons (ShakeAlert BA08, paper_figures/shakealert_footprint.py) of every
      version with >= 4 stations and M >= 4.5 by T_MAX, since alerts cannot be rescinded (shaded; individual octagons not drawn)
      against the octagon of the ANSS location and magnitude

EPIC  : log_files/MTJ-selected/MTJ_EPIC_50_25_grid/<id>.log (E:I: lines)
bEPIC : output/MTJ_station_masking_all_mags.csv.  The CSV has no times, so each version takes the data time (alert_time field)
        of the same (eventid, version) in the MTJ_sigma_and_prior log it was re-run from.
Seconds since origin = version data time (alert_time) minus the ANSS origin time.
"""
#%%
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'paper_figures'))
from benchmark import parsing_tools
from benchmark.metrics import _haversine_km
from shakealert_footprint import footprint
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
EVENT = 'nc75103356'
MMI = 4                         # Modified Mercalli Intensity value
T_MIN, T_MAX = 10, 40           # x-range of (a), (b); the map uses the last version with t <= T_MAX
MAX_DT_S = 30
COLORS = {'EPIC': 'tab:blue', 'bEPIC': 'goldenrod'}
CATALOG = ROOT / 'data/california/case_studies/MTJ_2024_M7/MTJ_M7_2024_catalog.parquet'

cat = pd.read_parquet(CATALOG).set_index('id')
ev = cat.loc[EVENT]
t_origin = pd.Timestamp(ev.time).tz_convert('UTC').tz_localize(None)

#%% Versions of each run: t (s since origin), loc_err_km, mag, lat, lon
def from_log(run_folder):
    p = ROOT / 'log_files/MTJ-selected' / run_folder / 'epic' / f'{EVENT}.log'
    p = p if p.exists() else p.parents[1] / f'{EVENT}.log'
    ei = parsing_tools.read_ei(p)
    eid = parsing_tools.match_event(ei, t_origin, ev.latitude, ev.longitude, max_dt_s=MAX_DT_S)
    return ei[ei.eventid == eid].copy()

# Read in runs from logs (from_log is a function in parsing_tools.py)
epic = from_log('MTJ_EPIC_50_25_grid')
sp = from_log('MTJ_sigma_and_prior')
BEPIC_CSV = HERE / 'output' / os.environ.get('BEPIC_CSV', 'MTJ_station_masking_all_mags.csv')
b = pd.read_csv(BEPIC_CSV).query('anss_id == @EVENT')
b = b.merge(sp[['eventid', 'ver', 'alert_time']], on=['eventid', 'ver'], how='left')
runs = {'EPIC': epic, 'bEPIC': b}

# Get the map error and time per version
for name, v in runs.items():
    v['t'] = (pd.to_datetime(v.alert_time) - t_origin).dt.total_seconds()
    v['err'] = _haversine_km(ev.latitude, ev.longitude, v.lat.values, v.lon.values)
    runs[name] = v.sort_values('t')
    print(name, len(v), 'versions; t', v.t.min().round(1), '-', v.t.max().round(1))

#%% Figure
plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif', 'figure.dpi': 150})

fig = plt.figure(figsize=(12, 5.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], hspace=0.45, wspace=0.18, left=0.07, right=0.98, top=0.88, bottom=0.12)

# Get location and mag histories plotted 
ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
for name, v in runs.items():
    for ax, col in ((ax_a, 'err'), (ax_b, 'mag')):
        ax.plot(v.t, v[col], drawstyle='steps-post', marker='o', ms=4, mec='k', mew=0.4, color=COLORS[name], label=name)
ax_b.axhline(ev.mag, color='gray', ls='--', lw=1)
ax_a.set_ylabel('Loc. error (km)')
ax_b.set_ylabel('Magnitude')

# Set x lim and x label for both axes
for ax in (ax_a, ax_b):
    ax.set_xlim(T_MIN, T_MAX)
    ax.set_xlabel('Seconds since origin time')
ax_b.legend(loc='lower right', ncol=2, fontsize=10)
fig.text(0.28, 0.95, f'M {ev.mag:.2f} ({ev.longitude:.2f}, {ev.latitude:.2f}, {ev.depth:.1f} km)\n{EVENT}', ha='center', va='top', fontsize=11, fontweight='bold')
ax_a.text(-0.12, 1.05, '(a)', transform=ax_a.transAxes, fontsize=13, fontweight='bold')
ax_b.text(-0.12, 1.05, '(b)', transform=ax_b.transAxes, fontsize=13, fontweight='bold')

# Plot the map on the right column, both rows
proj = ccrs.PlateCarree()
am = fig.add_subplot(gs[:, 1], projection=proj)
am.add_feature(cfeature.LAND, facecolor='#e8e8e8', zorder=0)
am.add_feature(cfeature.OCEAN, facecolor='#f4f4f4', zorder=0)
am.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=2)
N_ALERT_STATIONS = 4           # a version can alert once it has this many stations (and M >= 4.5, enforced by footprint)
outlines = {}                  # run -> union of the octagons of every alerting version by T_MAX (alerts cannot be rescinded)

# Iterate through both runs (just (1) EPIC and (2) bEPIC w/masking for now)
for name, v in runs.items():

    # Less than max time and greater than min alert stations (4)
    alerting = v[(v.t <= T_MAX) & (v.nS >= N_ALERT_STATIONS)]
    octs = [(r, footprint(r.lon, r.lat, r.mag, MMI)) for r in alerting.itertuples()]
    octs = [(r, o) for r, o in octs if o is not None]

    # Use shapely union to get the combined unique area defined by all footprints
    union = unary_union([Polygon(o) for _, o in octs])
    outlines[name] = union
    print(f'{name}: {len(octs)} alerting versions (first at t={octs[0][0].t:.1f}s); union covers {union.area / Polygon(footprint(ev.longitude, ev.latitude, ev.mag, MMI)).area:.1f}x the correct octagon (degree^2)')

    # fill the octogons (union) on the map
    for i, g in enumerate(getattr(union, 'geoms', [union])):      # shaded union with its outer edge; no per-version lines
        am.fill(*g.exterior.xy, facecolor=to_rgba(COLORS[name], 0.3), edgecolor=COLORS[name], linewidth=1, transform=proj, zorder=3,
                label=f'{name} MMI {"IV" if MMI == 4 else MMI}' if i == 0 else None)

# Get the true footprint and plot it
true = footprint(ev.longitude, ev.latitude, ev.mag, MMI)
am.plot(true[:, 0], true[:, 1], color='k', lw=1.2, transform=proj, zorder=4, label='Correct MMI IV')
am.scatter(ev.longitude, ev.latitude, marker='*', c='k', s=120, transform=proj, zorder=5)

# Set extent based on the areas
pts = np.vstack([np.array(g.exterior.coords) for u in outlines.values() for g in getattr(u, 'geoms', [u])] + [true])
pad = 0.4
am.set_extent([pts[:, 0].min() - pad, pts[:, 0].max() + pad, pts[:, 1].min() - pad, pts[:, 1].max() + pad], crs=proj)

# Other map attributes
am.gridlines(draw_labels=False, linewidth=0.3, alpha=0.4)
am.set_xticks(np.arange(-128, -122, 1), crs=proj); am.set_yticks(np.arange(38, 42, 1), crs=proj)
am.xaxis.set_major_formatter(LongitudeFormatter(number_format='.0f'))
am.yaxis.set_major_formatter(LatitudeFormatter(number_format='.0f'))
am.legend(loc='lower left', fontsize=9, framealpha=0.9)
am.text(0.02, 0.97, '(c)', transform=am.transAxes, fontsize=13, fontweight='bold', va='top')

out = HERE / 'figures' / (f'MTJ_{EVENT}_alert_history' + os.environ.get('OUT_SUFFIX', ''))
fig.savefig(out.with_suffix('.png'), dpi=300, bbox_inches='tight')
fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight')
print('Saved', out)
