#%%
# =============================================================================
# improvement_map_logs.py — copy of paper_figures/improvement_map.py using the EPIC log results
# =============================================================================
# Union of the California benchmark, MTJ 2024 M7 and Ridgecrest events (SEQUENCES; an event in more than one, e.g. 104
# Ridgecrest events also in the benchmark, is counted once, from the first). Same sources as the paper_figure_*_log_error_histogram_map.py figures:
#   baseline   = Control: control replay logs, from output/log_results_<SEQUENCE>_nS<N>.csv
#                (written by paper_figure_bm_log_error_histogram_map.py: run that first)
#   calibrated = ETAS: bEPIC re-run with ETAS prior and station mask, output/<SEQUENCE>_station_masking.csv
#                (written by rerun_ETAS_from_logs_station_masking.py)
# One row per event: first alerted version with >= N stations, USGS M >= 3.5. Events missing from either run are dropped.
# Each pixel shows the median change in location error, so negative (blue) = improvement.
# Control is the logged replay, NOT re-run with the station mask.
#
# STATUS (2026-12-08): PROBABLY DROPPING THIS FIGURE. The gridded map is too sensitive to where the cells fall to
# support a regional claim. With MIN_EVENTS = 3, per-event station mask (MASK_FILE = None):
#   cell size   cells   better/worse   share of better (blue) cells over 16 grid origins
#     0.125       41       20/21          42-61 %
#     0.25        34       16/18          39-56 %
#     0.5         29       14/15          43-59 %
#     1.0         23       11/12          40-69 %
# ("cells" and "better/worse" are for the origin at EXTENT's corner.)  Shifting only the origin turns the map from
# mostly red to mostly blue.  The overall result (median 2.5 -> 2.3 km, 52 % of events improved) does not depend on
# the grid.
# Union of all three datasets (619 events in the map extent): median 3.3 -> 2.7 km (19 %), 55 % of events improved
# (sign test p = 0.016; bootstrap 95 % CI of the median gain 0.25-0.9 km), but the map is still grid-sensitive
# (46-62 % blue cells over 16 origins). By dataset: benchmark 2.55 -> 2.29 km, MTJ 29.7 -> 18.9, Ridgecrest 4.95 -> 3.21.
# Events inside a sequence are not independent, so the p-value is optimistic.
# =============================================================================
import os

import numpy as np
from benchmark import parsing_tools
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import SymLogNorm


OUTPUT_DIR   = os.path.dirname(os.path.abspath(__file__))
SEQUENCES      = ['California_Benchmark', 'MTJ', 'Ridgecrest']   # union of all events; an event in several is counted once, from the first
N_TRIGS        = 4                                    # stations; matches the log_results_*_nS<N>.csv file
PIXEL_DEG      = 0.25
EXTENT         = [-125.5, -114, 32, 42.5]     # California (lon0, lon1, lat0, lat1)
MIN_EVENTS     = 3
STAT           = 'median'      # 'median' | 'mean'
RELATIVE       = False         # True: percent change instead of km


plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif', 'axes.titlesize': 13,
                     'axes.titleweight': 'bold', 'axes.labelsize': 11, 'figure.dpi': 150,
                     'savefig.transparent': True})
proj = ccrs.PlateCarree()

#%%
# ── Per-event error difference ───────────────────────────────────────────────

# Control from the parsed logs, ETAS from the re-run, one sequence at a time
parts = []
for seq in SEQUENCES:
    logs = pd.read_csv(os.path.join(OUTPUT_DIR, 'output', f'log_results_{seq}_nS{N_TRIGS}.csv'))
    rerun = pd.read_csv(os.path.join(OUTPUT_DIR, 'output', f'{seq}_station_masking.csv')).assign(run='rerun')
    parts.append(pd.concat([logs[logs.run == 'control'], rerun]).assign(sequence=seq))
ev = pd.concat(parts)

# Filter
ev = parsing_tools.pick_version(ev.query('usgs_mag >= 3.5'), N_TRIGS)   # first alerted version with nS >= N_TRIGS, per event and run and sequence
ev = ev.drop_duplicates(['anss_id', 'run'])                              # events in two sequences: keep the first sequence's run
usgs_loc = ev.drop_duplicates('anss_id').set_index('anss_id')[['usgs_lat', 'usgs_lon']]

# Pivot so control and ETAS are new columns (dataframe: long -> wide)
ev = ev.pivot(index='anss_id', columns='run', values='loc_err_km').dropna(subset=['control', 'rerun'])
ev = ev.rename(columns={'control': 'base', 'rerun': 'calib'}).join(usgs_loc)

# Time difference between the two runs
ev['delta'] = (100 * (ev.calib - ev.base) / ev.base) if RELATIVE else (ev.calib - ev.base)

# Filter by extent
ev = ev[ev.usgs_lon.between(*EXTENT[:2]) & ev.usgs_lat.between(*EXTENT[2:])].copy()
print(f'{len(ev)} events; median error {ev.base.median():.1f} -> {ev.calib.median():.1f} km; '
      f'{(ev.calib < ev.base).mean():.0%} improved')

#%%
# ── Pixelate and plot ────────────────────────────────────────────────────────

extent = EXTENT
pixel_deg = PIXEL_DEG 
min_events = MIN_EVENTS
figsize = (10, 11.5)
out_name = 'improvement_map_logs'
annotate=True
inset=True


lon_edges = np.arange(extent[0], extent[1] + pixel_deg, pixel_deg)
lat_edges = np.arange(extent[2], extent[3] + pixel_deg, pixel_deg)

# assign each event lat/lon to a pixel bin
ev['ix'] = np.digitize(ev.usgs_lon, lon_edges) - 1
ev['iy'] = np.digitize(ev.usgs_lat, lat_edges) - 1

# construct the pixel grid
grid = np.full((len(lat_edges) - 1, len(lon_edges) - 1), np.nan)
for (iy, ix), g in ev.groupby(['iy', 'ix']):
    if len(g) >= min_events:
        grid[iy, ix] = g.delta.median() if STAT == 'median' else g.delta.mean()


lim  = 30                     # color limit (km or %); larger changes saturate (8 events worse and 10 better by > 30 km; the worst is +131 km)
ticks = [-30, -10, -3, -1, -0.5, 0, 0.5, 1, 3, 10, 30]    # histogram bins: two per decade, linear between -1 and 1
label_ticks = [-30, -10, -3, -1, 0, 1, 3, 10, 30]         # colorbar labels
unit = '%' if RELATIVE else 'km'

# make the figure
fig  = plt.figure(figsize=figsize)
ax   = fig.add_subplot(projection=proj)


ax.set_extent(extent, crs=proj)
ax.add_feature(cfeature.LAND,      facecolor='lightgray', zorder=0)
ax.add_feature(cfeature.OCEAN,     facecolor='lightcyan', zorder=0)
cmap, norm = plt.get_cmap('RdBu_r'), SymLogNorm(linthresh=1, vmin=-lim, vmax=lim, base=10)

# plot the grid
mesh = ax.pcolormesh(lon_edges, lat_edges, np.ma.masked_invalid(grid), cmap=cmap,
                        norm=norm, transform=proj, zorder=2)

# add other cartopy features
ax.add_feature(cfeature.COASTLINE, linewidth=0.7, zorder=3)
ax.add_feature(cfeature.STATES,    linewidth=0.4, edgecolor='gray', zorder=3)


ax.scatter(ev.usgs_lon, ev.usgs_lat, s=3, color='k', alpha=0.3, transform=proj, zorder=4)
gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.5, linestyle='--')
gl.top_labels = gl.right_labels = False

# Add in colorbar - this is a claude snippet
if inset:   # small colorbar + histogram of the per-event changes, inside the map over the ocean (lower left)
    cax = ax.inset_axes([0.04, 0.14, 0.41, 0.022], zorder=10)
    hax = ax.inset_axes([0.04, 0.20, 0.41, 0.12],  zorder=10)
    cb  = fig.colorbar(mesh, cax=cax, orientation='horizontal', extend='both')
    cb.set_ticks(label_ticks, labels=[f'{t:g}'.replace('-', '−') for t in label_ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=8)
    cb.set_label(f'{STAT.capitalize()} change in location error ({unit})', fontsize=10)
    vals = np.clip(ev.delta.values, -lim, lim)    # one value per event; beyond +-lim saturates, like the colorbar
    counts, _ = np.histogram(vals, bins=ticks)    # two bars per decade, equal width on this scale
    hax.bar(ticks[:-1], counts, width=np.diff(ticks), align='edge', edgecolor='k', linewidth=0.3,
            color=cmap((norm(ticks[:-1]) + norm(ticks[1:])) / 2))
    hax.axvline(0, color='k', linewidth=1.2)
    hax.axvline(np.median(vals), color='k', linestyle='--', linewidth=1.2)
    hax.set_xscale('symlog', linthresh=1)
    hax.set_xlim(-lim, lim)
    hax.set_xticks([])
    hax.set_yticks([])
    hax.set_ylabel('Events', fontsize=10)
    hax.patch.set_alpha(0.85)
    hax.spines[['top', 'right']].set_visible(False)
else:
    cb = fig.colorbar(mesh, ax=ax, orientation='horizontal', shrink=0.7, pad=0.08, extend='both')
    cb.set_label(f'{STAT.capitalize()} change in location error ({unit})')
# "better / worse" read-out under the colorbar, each end in its own color (blue = error reduced)
for txt, x, ha, v in (('\u2190 better', 0.0, 'left', -10), ('worse \u2192', 1.0, 'right', 10)):
    cb.ax.annotate(txt, xy=(x, 0), xycoords='axes fraction', xytext=(0, -56 if inset else -48), textcoords='offset points',
                    ha=ha, va='top', fontsize=13 if inset else 16, fontweight='bold', color=cmap(norm(v)))
if annotate:   # reduction in the median error over all events plotted (positive = error reduced)
    # (not the median of per-event changes: ~25% of benchmark events are unchanged, which pins that at 0)
    km  = ev.base.median() - ev.calib.median()
    pct = 100 * km / ev.base.median()
    # colored by where this change falls on the colorscale (an improvement of pct is a change of -pct)
    ax.text(0.98, 0.97, f'Median improvement:\n{pct:.0f}%  ({km:.1f} km)', transform=ax.transAxes,
            ha='right', va='top', fontsize=14, fontweight='bold', color=cmap(norm(-(pct if RELATIVE else km))),
            bbox=dict(boxstyle='round', facecolor='#222222', alpha=0.92, edgecolor='none'), zorder=10)   # dark box so pale blues stay readable
fig.savefig(os.path.join(OUTPUT_DIR, 'figures', f'{out_name}.png'), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(OUTPUT_DIR, 'figures', f'{out_name}.pdf'), bbox_inches='tight')
plt.show()


