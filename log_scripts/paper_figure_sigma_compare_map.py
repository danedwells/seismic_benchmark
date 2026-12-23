"""
Where do the ETAS replays with sigma_s = 0.35 and sigma_s = 0.22 locate an event differently?  (analysis figure, 2026-12-21)

Both replays: California benchmark, Amy's new 25/50 logs, per-event ETAS priors (bepic_etas_prior/etas_out/California_Benchmark/per_event), station mask on
(rerun_ALL.py RUN=rerun PER_EVENT=1 SIGMA_S=<x>, output tags _newlogs_perevent_mask_fresh_sig<x>).  sigma_s 0.35 is the intended California value,
0.22 is what Amy's ETAS logs actually ran with.

Same population and version rule as paper_figure_bm_log_error_histogram_map.py (first version with nS >= 4 that EPIC alerted on, ALERTS_ONLY).
Map: every event whose two solutions are more than THRESH_KM apart; marker size scales with the USGS magnitude (all three markers of an event);
arrow from each solution to the ANSS location, thin black segment between the two solutions.  (b) MTJ zoom.  (c), (d): one histogram per sigma of the location
error against the ANSS location of the mapped events only (the ones more than THRESH_KM apart), stacked with a shared axis and the same y-scale (counts, n is small).
Style from the map panels of paper_figure_bm_log_error_histogram_map.py and paper_figures/skills.md.
"""
#%%
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import ConnectionPatch
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from benchmark import parsing_tools
from benchmark.metrics import location_error_km

N_TRIGS = 4
ALERTS_ONLY = True                        # as the paper figure: first version with nS >= N_TRIGS that EPIC alerted on (False: first version with nS >= N_TRIGS)
THRESH_KM = 5.0                           # plot the events whose two solutions are further apart than this
CSV = str(HERE / 'output' / 'rerun_ALL_California_Benchmark_rerun_g25_50_newlogs_perevent_mask_fresh_sig{}.csv')
RUNS = {'0.22': 'teal', '0.35': 'red'}                     # draw order: the intended 0.35 on top
LABELS = {'0.22': 'ETAS σ = 0.22', '0.35': 'ETAS σ = 0.35'}
SIZE_SCALE = {'0.22': 1.4, '0.35': 1.0}                    # concentric dots where the two overlap

#%% One row per event: first version of each run, merged
picked = {s: parsing_tools.pick_version(pd.read_csv(CSV.format(s)), N_TRIGS, ALERTS_ONLY).set_index('anss_id') for s in RUNS}
a, b = picked['0.22'], picked['0.35']
ev = a[['usgs_lat', 'usgs_lon', 'usgs_mag']].join(a[['lat', 'lon', 'loc_err_km']].add_suffix('_0.22')).join(b[['lat', 'lon', 'loc_err_km']].add_suffix('_0.35'), how='inner')
ev['sep_km'] = [location_error_km(r['lat_0.22'], r['lon_0.22'], r['lat_0.35'], r['lon_0.35']) for _, r in ev.iterrows()]   # scalar helper
diff = ev[ev.sep_km > THRESH_KM].copy()
diff['change_km'] = diff['loc_err_km_0.35'] - diff['loc_err_km_0.22']
print(f'{len(ev)} events, {len(diff)} differ by more than {THRESH_KM:g} km ({len(diff) / len(ev):.0%}); separation median {diff.sep_km.median():.2f} km, '
      f'max {diff.sep_km.max():.1f} km; 0.35 closer to ANSS in {(diff.change_km < 0).sum()}, farther in {(diff.change_km > 0).sum()}')
print(diff.sort_values('sep_km', ascending=False).head(10)[['usgs_mag', 'usgs_lat', 'usgs_lon', 'sep_km', 'loc_err_km_0.22', 'loc_err_km_0.35']].round(2).to_string())

#%% Figure
CA_EXTENT = [-126.0, -113.5, 32.0, 42.5]                   # lon_min, lon_max, lat_min, lat_max
INSET_BOUNDS = (-125.4, -123.1, 39.90, 41.00)              # MTJ zoom, as the paper figure
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif', 'axes.labelsize': 11, 'figure.dpi': 150, 'savefig.transparent': True})
proj = ccrs.PlateCarree()
MAP_W, MAP_H_MIN, MAP_H_MAX = 9.0, 5.0, 9.0
COL_W, GAP = 5.19, 0.1875                                  # right column: MTJ inset above the two histograms
MARGIN_L, MARGIN_R, MARGIN_B, MARGIN_T = 0.9, 0.1, 0.95, 0.15
IN_H, HIST_GAP = 3.4, 0.35                                 # inset height; gap between the inset and the histograms

def size(m): return 18 * 1.8 ** (np.asarray(m, float) - 3.5)   # marker area (pt^2) vs magnitude

def fit_extent(ext, w, h):                                 # widen one side of ext so that its shape equals w x h
    ext = list(ext)
    if (ext[1] - ext[0]) / (ext[3] - ext[2]) < w / h:
        c, half = 0.5 * (ext[0] + ext[1]), 0.5 * (ext[3] - ext[2]) * w / h
        ext[0], ext[1] = c - half, c + half
    else:
        c, half = 0.5 * (ext[2] + ext[3]), 0.5 * (ext[1] - ext[0]) * h / w
        ext[2], ext[3] = c - half, c + half
    return ext

aspect = (CA_EXTENT[1] - CA_EXTENT[0]) / (CA_EXTENT[3] - CA_EXTENT[2])
map_h = float(np.clip(MAP_W / aspect, MAP_H_MIN, MAP_H_MAX))
map_w = MAP_W if MAP_W / aspect <= MAP_H_MAX else map_h * aspect
extent = fit_extent(CA_EXTENT, map_w, map_h)
in_ext = fit_extent(INSET_BOUNDS, COL_W, IN_H)
fig_w = MARGIN_L + map_w + GAP + COL_W + MARGIN_R
fig_h = MARGIN_B + map_h + MARGIN_T
x_col = MARGIN_L + map_w + GAP

fig = plt.figure(figsize=(fig_w, fig_h))
ax_map = fig.add_axes([MARGIN_L / fig_w, MARGIN_B / fig_h, map_w / fig_w, map_h / fig_h], projection=proj)
ax_in = fig.add_axes([x_col / fig_w, (MARGIN_B + map_h - IN_H) / fig_h, COL_W / fig_w, IN_H / fig_h], projection=proj)
ax_map.set_extent(extent, crs=proj)
ax_in.set_extent(in_ext, crs=proj)
for sp in ax_in.spines.values():
    sp.set_linewidth(1.5)
for (cx, cy), (fx, fy) in (((in_ext[1], in_ext[3]), (0, 1)), ((in_ext[1], in_ext[2]), (0, 0))):   # box corners -> inset corners
    fig.add_artist(ConnectionPatch(xyA=(cx, cy), coordsA='data', axesA=ax_map, xyB=(fx, fy), coordsB='axes fraction', axesB=ax_in,
                                   color='k', lw=0.8, alpha=0.35, zorder=1))
ax_map.plot([in_ext[0], in_ext[1], in_ext[1], in_ext[0], in_ext[0]], [in_ext[2], in_ext[2], in_ext[3], in_ext[3], in_ext[2]],
            color='k', lw=1.0, transform=proj, zorder=7)

for ax in (ax_map, ax_in):
    ax.add_feature(cfeature.LAND,      facecolor='#f0f0f0', zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor='#d6eaf8', zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=1)
    ax.add_feature(cfeature.STATES,    linewidth=0.4, edgecolor='gray', zorder=1)
    ax.plot([diff['lon_0.22'], diff['lon_0.35']], [diff['lat_0.22'], diff['lat_0.35']], color='k', lw=0.8, alpha=0.6, transform=proj, zorder=4)   # the pair
    for s, color in RUNS.items():
        ax.quiver(diff[f'lon_{s}'].values, diff[f'lat_{s}'].values, (diff.usgs_lon - diff[f'lon_{s}']).values, (diff.usgs_lat - diff[f'lat_{s}']).values,
                  angles='xy', scale_units='xy', scale=1, color=color, alpha=0.3, width=0.0025,
                  headwidth=3, headlength=3, headaxislength=4., transform=proj, zorder=4)
    for s, color in RUNS.items():
        ax.scatter(diff[f'lon_{s}'], diff[f'lat_{s}'], color=color, s=size(diff.usgs_mag) * SIZE_SCALE[s], alpha=0.5,
                   edgecolors='white', linewidths=0.4, transform=proj, zorder=5)
    ax.scatter(diff.usgs_lon, diff.usgs_lat, marker='x', c='black', s=size(diff.usgs_mag) * 0.9, linewidths=1.1, transform=proj, zorder=6, alpha=0.5)

for set_ticks, lo_, hi_ in ((ax_map.set_xticks, *extent[:2]), (ax_map.set_yticks, *extent[2:])):   # round 0.1 deg values
    set_ticks(np.round(np.linspace(np.ceil(lo_ * 10) / 10, np.floor(hi_ * 10) / 10, 5), 1), crs=proj)
ax_map.set_xticks(ax_map.get_xticks()[:-1], crs=proj)           # easternmost label would run into the right column
ax_map.xaxis.set_major_formatter(LongitudeFormatter(number_format='.1f'))
ax_map.yaxis.set_major_formatter(LatitudeFormatter(number_format='.1f'))
for ax, tag, pos in ((ax_map, '(a)', (0.01, 0.98)), (ax_in, '(b)', (0.015, 0.97))):
    ax.text(*pos, tag, transform=ax.transAxes, ha='left', va='top', fontsize=13, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='none'), zorder=10)

# legend: every marker type, then marker size = magnitude
handles = [mlines.Line2D([], [], marker='o', ls='', color=c, alpha=0.6, markersize=7, markeredgecolor='white', label=LABELS[s]) for s, c in RUNS.items()]
handles += [mlines.Line2D([], [], marker='x', ls='', color='k', alpha=0.6, markersize=6, label='ANSS location'),
            mlines.Line2D([], [], color='k', lw=0.8, alpha=0.6, label='Same event')]
leg = ax_map.legend(handles=handles, loc='lower left', fontsize=9, framealpha=0.9, title=f'{len(diff)} of {len(ev)} events differ by > {THRESH_KM:g} km', title_fontsize=9)
ax_map.add_artist(leg)
size_handles = [mlines.Line2D([], [], marker='o', ls='', color='gray', alpha=0.6, markeredgecolor='white', markersize=np.sqrt(size(m)), label=f'M {m}') for m in (4, 5, 6)]
ax_map.legend(handles=size_handles, loc='lower left', bbox_to_anchor=(0.3, 0.0), fontsize=9, framealpha=0.9, labelspacing=1.0, borderpad=0.8)

# (c), (d): location error against ANSS of the mapped events, one histogram per sigma, stacked: run name, then its median (number only) directly below
LOC_BINS = np.logspace(-0.5, 2.5, 13)
hist_h = map_h - IN_H - HIST_GAP
each = hist_h / len(RUNS)
axes_h = []
for i, (s_, color) in enumerate(RUNS.items()):
    ax = fig.add_axes([x_col / fig_w, (MARGIN_B + hist_h - (i + 1) * each) / fig_h, COL_W / fig_w, each / fig_h], sharex=axes_h[0] if axes_h else None)
    axes_h.append(ax)
    err = diff[f'loc_err_km_{s_}'].values
    ax.hist(err, bins=LOC_BINS, rwidth=0.9, color=color, alpha=0.7)
    med = np.median(err)
    ax.axvline(med, ymax=0.75, color=color, ls='--', lw=1.5)                       # stops above the bars, below the labels
    ax.annotate(f'{med:.1f} km', xy=(0.1, 0.95), xytext=(0, -17), xycoords='axes fraction', textcoords='offset points',
                ha='left', va='top', fontsize=11, color=color, fontweight='bold')
    ax.annotate(LABELS[s_], xy=(0.1, 0.95), xycoords='axes fraction', ha='left', va='top', fontsize=13, color=color, fontweight='bold')
    ax.text(0.015, 0.95, '(c)' if i == 0 else '(d)', transform=ax.transAxes, ha='left', va='top', fontsize=13, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylabel('Events')
    if i < len(RUNS) - 1:
        ax.tick_params(labelbottom=False, bottom=False)
ymax = max(a.get_ylim()[1] for a in axes_h)
for a in axes_h:
    a.set_ylim(0, 1.4 * ymax)                                                       # same scale; tallest bar reaches ~70 % of the panel
    a.set_yticks(range(0, int(ymax) + 1, 2))
axes_h[-1].set_xscale('log')
axes_h[-1].set_xlim(0.3, 300)
axes_h[-1].set_xticks([1, 10, 100])
axes_h[-1].minorticks_off()
axes_h[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
axes_h[-1].set_xlabel('Location error (km)')
print('mapped events outside the histogram bins:', {s_: int(((diff[f'loc_err_km_{s_}'] < LOC_BINS[0]) | (diff[f'loc_err_km_{s_}'] > LOC_BINS[-1])).sum()) for s_ in RUNS})
print({s_: (round(diff[f'loc_err_km_{s_}'].median(), 1), round(diff[f'loc_err_km_{s_}'].mean(), 1)) for s_ in RUNS}, '(median, mean) of the mapped events')

out_stem = HERE / 'figures' / 'California_Benchmark_sigma_022_vs_035_map'
fig.savefig(out_stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
print('Saved', out_stem, f'(figure {fig_w:.1f} x {fig_h:.1f} in)')
