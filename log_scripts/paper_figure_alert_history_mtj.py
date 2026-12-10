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
#EVENT = 'nc75103356' # M 5.25 aftershock, largest one
# Other MTJ events with M >= 4 (catalog has 14; the largest aftershock is the M 5.25 above, no M 6):
EVENT = 'nc75095651'   # M 7.00  mainshock
# EVENT = 'nc75001903'   # M 4.67  2 min after the mainshock (may lack >= 4 stations)
# EVENT = 'nc75001648'   # M 4.43
# EVENT = 'nc75099566'   # M 4.26
# EVENT = 'nc75097711'   # M 4.22
# EVENT = 'nc75101006'   # M 4.17
# EVENT = 'nc75096691'   # M 4.17
# EVENT = 'nc75097271'   # M 4.15
# EVENT = 'nc75104216'   # M 4.05  (farthest east, 123.7 W)
# EVENT = 'nc75096156'   # M 4.04
# EVENT = 'nc75097986'   # M 4.04
# EVENT = 'nc75109266'   # M 4.00  (125.5 W)
# EVENT = 'ew1733440590' # M 4.00  (126.2 W, far offshore)
MMI = 4                         # Modified Mercalli Intensity value
T_MIN, T_MAX = 10, 40           # x-range of (a), (b); the map uses the last version with t <= T_MAX
MAX_DT_S = 30
COLORS = {'EPIC': 'gray', 'Control': 'blue', 'bEPIC': 'red'}          # same scheme as the other figures (EPIC gray, Control blue, ETAS red)
LABELS = {'EPIC': 'EPIC', 'Control': 'Control', 'bEPIC': 'ETAS'}         # bEPIC with the ETAS prior is called ETAS elsewhere
TRAJ_CMAP = 'viridis'                              # trajectory colour = seconds since origin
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
# MTJ_station_masking_all_mags.csv holds ONE location for every version of this event (stale run); the per-event all-triggers re-run varies
DEFAULT_CSV = f'MTJ_{EVENT}_station_masking_alltrigs.csv' if (HERE / 'output' / f'MTJ_{EVENT}_station_masking_alltrigs.csv').exists() else 'MTJ_station_masking_all_mags.csv'
BEPIC_CSV = HERE / 'output' / os.environ.get('BEPIC_CSV', DEFAULT_CSV)
print('bEPIC CSV:', BEPIC_CSV.name)
b = pd.read_csv(BEPIC_CSV).query('anss_id == @EVENT')
b = b.merge(sp[['eventid', 'ver', 'alert_time']], on=['eventid', 'ver'], how='left')
runs = {
    'EPIC': epic,
    'Control': from_log('MTJ_control'),      # comment out this line to leave Control out of all three panels
    'bEPIC': b,
}
for name in [n for n, v in runs.items() if v.empty]:     # e.g. the bEPIC re-run has no rows for this event
    print(f'{name}: no versions for {EVENT}, skipped')
    del runs[name]

# Get the map error and time per version
for name, v in runs.items():
    v['t'] = (pd.to_datetime(v.alert_time) - t_origin).dt.total_seconds()
    v['err'] = _haversine_km(ev.latitude, ev.longitude, v.lat.values, v.lon.values)
    runs[name] = v.sort_values('t')
    print(name, len(v), 'versions; t', v.t.min().round(1), '-', v.t.max().round(1))

#%% Figure
plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif', 'figure.dpi': 150})

fig = plt.figure(figsize=(12, 5.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], hspace=0.2, wspace=0.18, left=0.07, right=0.98, top=0.97, bottom=0.12)

# Get location and mag histories plotted 
ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
for name, v in runs.items():
    for ax, col in ((ax_a, 'err'), (ax_b, 'mag')):
        ax.plot(v.t, v[col], drawstyle='steps-post', marker='o', ms=4, mec='k', mew=0.4, color=COLORS[name], label=LABELS[name])
ax_b.axhline(ev.mag, color='gray', ls='--', lw=1)
ax_a.set_ylabel('Loc. error (km)')
ax_b.set_ylabel('Magnitude')

# Set x lim and x label for both axes
for ax in (ax_a, ax_b):
    ax.set_xlim(T_MIN, T_MAX)
ax_b.set_xlabel('Seconds since origin time')      # (a) shares it
ax_b.legend(loc='lower right', ncol=2, fontsize=10)
ax_a.text(0.02, 0.95, '(a)', transform=ax_a.transAxes, fontsize=13, fontweight='bold', va='top')
ax_b.text(0.02, 0.95, '(b)', transform=ax_b.transAxes, fontsize=13, fontweight='bold', va='top')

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

    if not octs:       # no version with >= N_ALERT_STATIONS stations and a footprint (M >= 4.5) by T_MAX
        print(f'{name}: no alerting versions by T_MAX')
        continue

    # Use shapely union to get the combined unique area defined by all footprints
    union = unary_union([Polygon(o) for _, o in octs])
    outlines[name] = union
    print(f'{name}: {len(octs)} alerting versions (first at t={octs[0][0].t:.1f}s); union covers {union.area / Polygon(footprint(ev.longitude, ev.latitude, ev.mag, MMI)).area:.1f}x the correct octagon (degree^2)')

    # fill the octogons (union) on the map
    for i, g in enumerate(getattr(union, 'geoms', [union])):      # shaded union with its outer edge; no per-version lines
        am.fill(*g.exterior.xy, facecolor=to_rgba(COLORS[name], 0.3), edgecolor=COLORS[name], linewidth=1, transform=proj, zorder=3,
                label=f'{LABELS[name]} MMI {"IV" if MMI == 4 else MMI}' if i == 0 else None)

# Location trajectory of each run: thin line in the run's colour, points coloured by time since origin, start (triangle) and end (square) marked
tnorm = plt.Normalize(T_MIN, T_MAX)
for name, v in runs.items():
    am.plot(v.lon, v.lat, '-', color=COLORS[name], lw=0.8, alpha=0.7, transform=proj, zorder=6)
    sc = am.scatter(v.lon, v.lat, c=v.t, cmap=TRAJ_CMAP, norm=tnorm, s=14, edgecolors=COLORS[name], linewidths=0.6, transform=proj, zorder=7)
    for i, mk in ((0, '^'), (-1, 's')):
        am.scatter(v.lon.iloc[i], v.lat.iloc[i], c=[v.t.iloc[i]], cmap=TRAJ_CMAP, norm=tnorm, marker=mk, s=90, edgecolors=COLORS[name],
                   linewidths=1.8, transform=proj, zorder=8)
    am.plot([], [], '-', color=COLORS[name], lw=1.5, label=f'{LABELS[name]} location')
am.scatter([], [], marker='^', s=60, facecolor='w', edgecolor='k', label='Start')
am.scatter([], [], marker='s', s=60, facecolor='w', edgecolor='k', label='End')
cax = am.inset_axes([0.55, 0.11, 0.40, 0.025], zorder=20)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=tnorm, cmap=TRAJ_CMAP), cax=cax, orientation='horizontal')
cb.set_label('Seconds since origin time', fontsize=9)
cb.ax.tick_params(labelsize=8)

# Get the true footprint and plot it
true = footprint(ev.longitude, ev.latitude, ev.mag, MMI)      # None for M < 4.5
if true is not None:
    am.plot(true[:, 0], true[:, 1], color='k', lw=1.2, transform=proj, zorder=4, label='Correct MMI IV')
am.scatter(ev.longitude, ev.latitude, marker='*', c='yellow', edgecolors='k', linewidths=1, s=450, transform=proj, zorder=9)
am.plot([], [], '*', color='yellow', mec='k', mew=0.8, ms=13, ls='', label='USGS location (true)')      # small legend handle

# Set extent based on the areas
pts = np.vstack([np.array(g.exterior.coords) for u in outlines.values() for g in getattr(u, 'geoms', [u])]
                + ([true] if true is not None else []) + [[[ev.longitude, ev.latitude]]]
                + [v[['lon', 'lat']].values for v in runs.values()])
pad = 0.4
x0, x1, y0, y1 = pts[:, 0].min() - pad, pts[:, 0].max() + pad, pts[:, 1].min() - pad, pts[:, 1].max() + pad
# grow the extent to the axes' shape, so the map fills its full cell (same height as (a) + (b)) instead of leaving gaps
bb = gs[:, 1].get_position(fig)      # the full grid cell, not the aspect-shrunk axes
want = (bb.width * fig.get_figwidth()) / (bb.height * fig.get_figheight())      # width / height of the axes
if (x1 - x0) / (y1 - y0) < want:
    c, w = (x0 + x1) / 2, (y1 - y0) * want; x0, x1 = c - w / 2, c + w / 2
else:
    c, h = (y0 + y1) / 2, (x1 - x0) / want; y0, y1 = c - h / 2, c + h / 2
am.set_extent([x0, x1, y0, y1], crs=proj)

# Other map attributes
am.gridlines(draw_labels=False, linewidth=0.3, alpha=0.4)
am.set_xticks(np.arange(-128, -122, 1), crs=proj); am.set_yticks(np.arange(38, 42, 1), crs=proj)
am.xaxis.set_major_formatter(LongitudeFormatter(number_format='.0f'))
am.yaxis.set_major_formatter(LatitudeFormatter(number_format='.0f'))
am.set_extent([x0, x1, y0, y1], crs=proj)      # set_xticks/set_yticks above can widen the limits
am.legend(loc='lower left', fontsize=8, framealpha=0.9, labelspacing=0.3)
am.text(0.98, 0.97, f'M{ev.mag:.2f} aftershock', transform=am.transAxes, fontsize=12, fontweight='bold', va='top', ha='right', zorder=10,
        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
am.text(0.02, 0.97, '(c)', transform=am.transAxes, fontsize=13, fontweight='bold', va='top')

out = HERE / 'figures' / (f'MTJ_{EVENT}_alert_history' + os.environ.get('OUT_SUFFIX', ''))
fig.savefig(out.with_suffix('.png'), dpi=300, bbox_inches='tight')
fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight')
print('Saved', out)
