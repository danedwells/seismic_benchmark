"""
PLACEHOLDER paper figures (map + stacked location- and magnitude-error histograms) for MTJ, Ridgecrest and California_Benchmark, made from the bEPIC replays of
rerun_ALL.py (output/rerun_ALL_<SEQUENCE>_<run>_g25_50.csv) while the corrected EPIC logs (grid 25/50) are not available.  All three runs are bEPIC replays:
  EPIC     no prior, sigma_s 1.0            Control  smooth-seismicity prior, sigma_s 1.0            ETAS  dynamic ETAS prior + station mask, calibrated sigma_s
Same figures as the real ones, so they can be swapped in later: the case studies (MTJ, Ridgecrest) use the layout of paper_figure_CS_log_error_histogram_map.py, California
uses paper_figure_bm_log_error_histogram_map.py (map with an MTJ inset, MTJ-subset outlines in the histograms).  Figure conventions as in CLAUDE.md ("Figure conventions").
The plotted version of each event is the first with nS >= N_TRIGS (4) stations at which EPIC alerted in that run's own log (parsing_tools.pick_version).
Every figure carries a PLACEHOLDER banner (PLACEHOLDER = False removes it) and is saved as figures/<SEQUENCE>_location_hist_4_comp_rerun_ALL.png/.pdf, so the real
figures (figures/<SEQUENCE>_location_hist_4_comp.*) are not overwritten.

    python paper_figure_rerun_ALL.py                      # all three
    SEQUENCE=MTJ python paper_figure_rerun_ALL.py          # one (or a comma list); GRID=25,50 picks the replay files; MAP_PCT=96 trims far outliers off a case-study map
"""
#%%
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import ConnectionPatch
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import benchmark.config_california as config
from benchmark import parsing_tools

SEQUENCES = os.environ.get('SEQUENCE', 'MTJ,Ridgecrest,California_Benchmark').split(',')
GRID = os.environ.get('GRID', '25,50').replace(',', '_')
OUT = Path(__file__).resolve().parent / 'output'
FIG = Path(__file__).resolve().parent / 'figures'
CASE_KEY = {'Ridgecrest': 'Ridgecrest', 'MTJ': 'MTJ_2024_M7'}                       # case-study key in config.FOCUS_EVENTS_MAINSHOCK (mainshock starred on the map)
RUNS = {'epic': 'gray', 'control': 'blue', 'rerun': 'red'}                          # plotted, in draw order; 'rerun' = ETAS
LABELS = {'epic': 'EPIC', 'control': 'Control', 'rerun': 'ETAS'}                    # names shown on the paper figure
N_TRIGS = 4
ALERTS_ONLY = True                                                                  # first version with nS >= N_TRIGS that EPIC alerted on
PLACEHOLDER = True
BANNER = f'PLACEHOLDER: bEPIC replays on the {GRID.replace("_", "/")} grid for EPIC, Control and ETAS (corrected EPIC logs pending)'

plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif', 'axes.titlesize': 13, 'axes.titleweight': 'bold',
                     'axes.labelsize': 11, 'figure.dpi': 150})
proj = ccrs.PlateCarree()
SIZE_SCALE = dict(zip(RUNS, (1.6, 1.3, 1.1)))   # decreasing with draw order so overlapping dots read as concentric
BUF = 0.1                                        # degrees added around the plotted locations


def load_results(seq):
    """{run: one row per event} from the replay files: the first version with nS >= N_TRIGS (alerted in the log if ALERTS_ONLY)."""
    results = {}
    for run in RUNS:
        f = OUT / f'rerun_ALL_{seq}_{run}_g{GRID}.csv'
        results[run] = parsing_tools.pick_version(pd.read_csv(f), N_TRIGS, ALERTS_ONLY) if f.exists() else pd.DataFrame(columns=['anss_id', 'lat', 'lon', 'usgs_lat', 'usgs_lon', 'loc_err_km', 'mag_err'])
        print(f'{seq} {run}: {len(results[run])} events plotted' + ('' if f.exists() else '  (file missing)'))
    return results


def save(fig, seq, fig_w, fig_h, map_w, map_h):
    if PLACEHOLDER:
        fig.text(0.5, 1.0, BANNER, ha='center', va='bottom', fontsize=10, color='crimson', style='italic')
    out_stem = FIG / f'{seq}_location_hist_{N_TRIGS}_comp_rerun_ALL'
    fig.savefig(out_stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
    fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_stem, f'(figure {fig_w:.1f} x {fig_h:.1f} in, map {map_w:.1f} x {map_h:.1f} in)')


#%% Case studies (MTJ, Ridgecrest): layout of paper_figure_CS_log_error_histogram_map.py
# (a) map of locations per run with arrows to the USGS location, (b) stacked location-error histograms, (c) magnitude errors.
# Sizes are in inches and follow the map extent: the map is MAP_W wide and as tall as its extent needs (within MAP_H_MIN..MAP_H_MAX),
# the histogram columns sit to its right, and the figure is as wide/tall as that takes.
def case_study_figure(seq, results):
    usgs = pd.read_csv(OUT / f'usgs_cache_{seq}.csv').set_index('anss_id')
    MAINSHOCK_ID = config.FOCUS_EVENTS_MAINSHOCK[CASE_KEY[seq]]
    MAP_PCT = float(os.environ.get('MAP_PCT', {'Ridgecrest': 96}.get(seq, 100)))   # middle percentile range of the plotted points that sets the map extent: 100 = every point,
                                                 # e.g. 96 lets the farthest 2% on each side run off the map edge (histograms still include them)
    MAP_W, MAP_H_MIN, MAP_H_MAX = 9.0, 4.5, 7.5  # map panel (inches): width, and the limits of its height
    HIST_W, GAP = 2.5, 0.2625                    # width of each histogram column; gap before (b)
    GAP_BC = 0.2625                              # gap between (b) and (c)
    MARGIN_L, MARGIN_R, MARGIN_B, MARGIN_T = 0.9, 0.2, 1.0, 0.4

    mag_all = pd.concat([r.mag_err for r in results.values()])
    mag_bins = np.linspace(mag_all.min(), mag_all.max(), 41)

    # -- Map extent from every plotted point (locations and USGS locations), then padded to the map box's aspect --
    lats = pd.concat([r[c] for r in results.values() for c in ('lat', 'usgs_lat')])
    lons = pd.concat([r[c] for r in results.values() for c in ('lon', 'usgs_lon')])
    lo, hi = (100 - MAP_PCT) / 2, 100 - (100 - MAP_PCT) / 2
    extent = [np.percentile(lons, lo) - BUF, np.percentile(lons, hi) + BUF, np.percentile(lats, lo) - BUF, np.percentile(lats, hi) + BUF]
    aspect = (extent[1] - extent[0]) / (extent[3] - extent[2])                 # axes are equal-aspect in degrees
    map_h = float(np.clip(MAP_W / aspect, MAP_H_MIN, MAP_H_MAX))
    map_w = MAP_W if MAP_W / aspect <= MAP_H_MAX else map_h * aspect           # tall regions: narrower map instead of a huge one
    box = map_w / map_h
    if aspect < box:                                                           # pad whichever side is short so the extent fills the box
        half = 0.5 * box * (extent[3] - extent[2])
        c = 0.5 * (extent[0] + extent[1]); extent[0], extent[1] = c - half, c + half
    else:
        half = 0.5 * (extent[1] - extent[0]) / box
        c = 0.5 * (extent[2] + extent[3]); extent[2], extent[3] = c - half, c + half

    fig_w = MARGIN_L + map_w + GAP + 2 * HIST_W + GAP_BC + MARGIN_R
    fig_h = MARGIN_B + map_h + MARGIN_T

    def rect(x, w):                              # inches -> figure fractions, spanning the map's vertical range
        return [x / fig_w, MARGIN_B / fig_h, w / fig_w, map_h / fig_h]

    def stacked_hists(x, values, bins, fmt, xlabel, tag):
        """One histogram per run, stacked, shared x-axis: run name, then its median (number only) directly below."""
        left, bottom, width, height = rect(x, HIST_W)
        each = height / len(RUNS)
        axes = []
        for i, (which, color) in enumerate(RUNS.items()):
            ax = fig.add_axes([left, bottom + height - (i + 1) * each, width, each], sharex=axes[0] if axes else None)
            axes.append(ax)
            stats = values[which]
            if len(stats):
                ax.hist(stats, bins=bins, rwidth=0.9, color=color, alpha=0.7)
                med = np.median(stats)
                ax.axvline(med, ymax=0.75, color=color, ls='--', lw=1.5)      # stops above the bars, below the labels
                ax.annotate(fmt(med), xy=(0.03, 0.82), xytext=(0, -17), xycoords='axes fraction', textcoords='offset points',
                            ha='left', va='top', fontsize=11, color=color, fontweight='bold')
            ax.annotate(LABELS[which], xy=(0.03, 0.82), xycoords='axes fraction', ha='left', va='top',
                        fontsize=13, color=color, fontweight='bold')
            ax.set_yticks([])
            ax.spines[['top', 'right', 'left']].set_visible(False)
            if i < len(RUNS) - 1:
                ax.tick_params(labelbottom=False, bottom=False)
        axes[-1].set_xlabel(xlabel)
        ymax = max(a.get_ylim()[1] for a in axes)
        for a in axes:
            a.set_ylim(0, 1.4 * ymax)   # headroom: tallest bar reaches ~70% of the panel
        axes[0].text(0, 0.87, tag, transform=axes[0].transAxes, ha='left', va='bottom', fontsize=13, fontweight='bold')
        return axes

    fig = plt.figure(figsize=(fig_w, fig_h))

    # -- (b) location error --
    x_b = MARGIN_L + map_w + GAP
    axes_b = stacked_hists(x_b, {w: r.loc_err_km.values for w, r in results.items()}, np.logspace(-1, 3, 20),
                           lambda m: f'{m:.1f} km', 'Location error (km)', '(b)')
    LARGE_ERR_KM = 100                               # vertical line in (b), as in the California figure
    for ax in axes_b:
        ax.axvline(LARGE_ERR_KM, color='k', ls='-', lw=0.9, alpha=0.6)
    axes_b[0].annotate('large error', xy=(LARGE_ERR_KM, 0.96), xycoords=('data', 'axes fraction'), xytext=(3, 0),
                       textcoords='offset points', ha='left', va='top', fontsize=9, alpha=0.8, rotation=90)
    axes_b[-1].set_xscale('log')
    axes_b[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))

    # -- (c) magnitude error (shared bins) --
    axes_c = stacked_hists(x_b + HIST_W + GAP_BC, {w: r.mag_err.dropna().values for w, r in results.items()}, mag_bins,
                           lambda m: f'{m:+.2f}'.replace('-', '−'), 'Magnitude − USGS mag', '(c)')
    for ax in axes_c:
        ax.axvline(0, color='k', lw=0.8, alpha=0.5)

    # -- (a) combined map of locations, colored by run --
    ax_map = fig.add_axes(rect(MARGIN_L, map_w), projection=proj)
    ax_map.set_extent(extent, crs=proj)
    ax_map.add_feature(cfeature.LAND,      facecolor='#f0f0f0', zorder=0)
    ax_map.add_feature(cfeature.OCEAN,     facecolor='#d6eaf8', zorder=0)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=1)
    ax_map.add_feature(cfeature.STATES,    linewidth=0.4, edgecolor='gray', zorder=1)

    for which, color in RUNS.items():            # arrows from each run's location to the USGS location, colored to match that run's points
        m = results[which]
        ax_map.quiver(m.lon.values, m.lat.values, (m.usgs_lon - m.lon).values, (m.usgs_lat - m.lat).values,
                      angles='xy', scale_units='xy', scale=1, color=color, alpha=0.3, width=0.0025,
                      headwidth=3, headlength=3, headaxislength=4., transform=proj, zorder=4)
    for which, color in RUNS.items():
        m = results[which]
        ax_map.scatter(m.lon, m.lat, color=color, s=30 * SIZE_SCALE[which], alpha=0.5,
                       edgecolors='white', linewidths=0.4, transform=proj, zorder=5, label=LABELS[which])

    # Mainshock: each run's location as a large star in the run's color, drawn above everything else.
    # Runs often land on the same spot, so the stars shrink in draw order and nest instead of hiding each other.
    for i, (which, color) in enumerate(RUNS.items()):
        ms = results[which][results[which].anss_id == MAINSHOCK_ID]
        ax_map.scatter(ms.lon, ms.lat, color=color, s=300 + 150 * (len(RUNS) - 1 - i), edgecolors='black', linewidths=1.0,
                       marker='*', transform=proj, zorder=8 + i)

    # USGS locations of the events that were located (not every run locates every event)
    usgs_pts = pd.concat([r[['anss_id', 'usgs_lat', 'usgs_lon']] for r in results.values()]).drop_duplicates('anss_id')
    ax_map.scatter(usgs_pts.usgs_lon, usgs_pts.usgs_lat, marker='x', c='black', s=35, linewidths=1.1,
                   transform=proj, zorder=6, alpha=0.5, label='ANSS locations')
    # True (USGS) mainshock location: yellow star on top of the run stars, with a legend entry
    ax_map.scatter(usgs.loc[MAINSHOCK_ID, 'lon'], usgs.loc[MAINSHOCK_ID, 'lat'], marker='*', c='yellow', s=400,
                   edgecolors='black', linewidths=0.8, transform=proj, zorder=20, label='ANSS mainshock')

    for set_ticks, lo_, hi_ in ((ax_map.set_xticks, *extent[:2]), (ax_map.set_yticks, *extent[2:])):   # on round 0.1 deg values
        set_ticks(np.round(np.linspace(np.ceil(lo_ * 10) / 10, np.floor(hi_ * 10) / 10, 5), 1), crs=proj)
    ax_map.xaxis.set_major_formatter(LongitudeFormatter(number_format='.1f'))
    ax_map.yaxis.set_major_formatter(LatitudeFormatter(number_format='.1f'))
    ax_map.text(0.98, 0.02, f'Locations at {N_TRIGS} stations', transform=ax_map.transAxes,
                ha='right', va='bottom', fontsize=13, fontweight='bold', color='black',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='none'))
    ax_map.text(0.01, 0.98, '(a)', transform=ax_map.transAxes, ha='left', va='top', fontsize=13, fontweight='bold')
    ax_map.legend(loc='lower left', fontsize=9, framealpha=0.9)
    save(fig, seq, fig_w, fig_h, map_w, map_h)


#%% California benchmark: layout of paper_figure_bm_log_error_histogram_map.py
# (a) map of all of California, (b) inset zoom on the MTJ region, (c) stacked location-error histograms, (d) magnitude errors.  Filled bars: all events; outline + dotted
# median + second number: the events inside the MTJ box (each a fraction of its own total).
def california_figure(seq, results):
    CA_EXTENT = [-126.0, -113.5, 32.0, 42.5]     # lon_min, lon_max, lat_min, lat_max
    MAP_W, MAP_H_MIN, MAP_H_MAX = 9.0, 5.0, 9.0  # map panel (inches): width, and the limits of its height
    HIST_W, GAP = 2.5, 0.1875                    # width of each histogram column; gap before the first column
    GAP_BC = 0.1875                              # gap between the (c) and (d) histogram columns
    MARGIN_L, MARGIN_R, MARGIN_B, MARGIN_T = 0.9, 0.1, 0.95, 0.15

    # -- Map extent: fixed to all of California (CA_EXTENT), not the plotted points, so the MTJ inset sits inside it --
    extent = list(CA_EXTENT)
    aspect = (extent[1] - extent[0]) / (extent[3] - extent[2])
    map_h = float(np.clip(MAP_W / aspect, MAP_H_MIN, MAP_H_MAX))
    map_w = MAP_W if MAP_W / aspect <= MAP_H_MAX else map_h * aspect
    box = map_w / map_h
    if aspect < box:
        half = 0.5 * box * (extent[3] - extent[2])
        c = 0.5 * (extent[0] + extent[1]); extent[0], extent[1] = c - half, c + half
    else:
        half = 0.5 * (extent[1] - extent[0]) / box
        c = 0.5 * (extent[2] + extent[3]); extent[2], extent[3] = c - half, c + half

    IN_H, IN_GAP = 2.6, 0.3                      # inset map height above (c)+(d), and the gap between it and the histograms
    HIST_H = map_h - IN_H - IN_GAP               # histogram columns are compressed to leave room for the inset
    fig_w = MARGIN_L + map_w + GAP + 2 * HIST_W + GAP_BC + MARGIN_R
    fig_h = MARGIN_B + map_h + MARGIN_T

    def rect(x, w):                              # inches -> figure fractions, spanning the map's vertical range
        return [x / fig_w, MARGIN_B / fig_h, w / fig_w, map_h / fig_h]

    def stacked_hists(x, values, mtj_values, bins, fmt, xlabel):
        """One histogram per run, stacked, shared x-axis: run name, then its median (number only) directly below.
        Filled bars: all events.  Outline + dotted median + second number: the MTJ subset.  Both are fractions of their own total."""
        left, bottom, width, height = x / fig_w, MARGIN_B / fig_h, HIST_W / fig_w, HIST_H / fig_h
        each = height / len(RUNS)
        axes = []
        for i, (which, color) in enumerate(RUNS.items()):
            ax = fig.add_axes([left, bottom + height - (i + 1) * each, width, each], sharex=axes[0] if axes else None)
            axes.append(ax)
            stats = values[which]
            if len(stats):
                ax.hist(stats, bins=bins, rwidth=0.9, color=color, alpha=0.7, weights=np.full(len(stats), 1 / len(stats)))
                med = np.median(stats)
                ax.axvline(med, ymax=0.75, color=color, ls='--', lw=1.5)      # stops above the bars, below the labels
                ax.annotate(fmt(med), xy=(0.03, 0.82), xytext=(0, -17), xycoords='axes fraction', textcoords='offset points',
                            ha='left', va='top', fontsize=11, color=color, fontweight='bold')
                sub = mtj_values[which]
                if len(sub):
                    ax.hist(sub, bins=bins, histtype='step', color=color, lw=1.6, weights=np.full(len(sub), 1 / len(sub)))
                    msub = np.median(sub)
                    ax.axvline(msub, ymax=0.75, color=color, ls=':', lw=1.8)
                    ax.annotate('MTJ ' + fmt(msub), xy=(0.03, 0.82), xytext=(0, -31), xycoords='axes fraction',
                                textcoords='offset points', ha='left', va='top', fontsize=9, color=color, fontweight='bold')
            else:
                ax.text(0.5, 0.25, 'results pending', transform=ax.transAxes, ha='center', va='center',
                        fontsize=11, color=color, alpha=0.6, style='italic')
            ax.annotate(LABELS[which], xy=(0.03, 0.82), xycoords='axes fraction', ha='left', va='top',
                        fontsize=13, color=color, fontweight='bold')
            ax.set_yticks([])
            ax.spines[['top', 'right', 'left']].set_visible(False)
            if i < len(RUNS) - 1:
                ax.tick_params(labelbottom=False, bottom=False)
        axes[-1].set_xlabel(xlabel)
        ymax = max(a.get_ylim()[1] for a in axes)
        for a in axes:
            a.set_ylim(0, 1.4 * ymax)   # headroom: tallest bar reaches ~70% of the panel
        return axes

    fig = plt.figure(figsize=(fig_w, fig_h))

    INSET_BOUNDS = (-125.4, -123.1, 39.90, 41.00)      # lon_min, lon_max, lat_min, lat_max of the MTJ zoom (before aspect fit)
    LARGE_ERR_KM = 100                                 # vertical line in (c)
    def in_mtj(r):                                     # events whose ANSS location is inside the MTJ zoom box
        return ((r.usgs_lon.astype(float).between(*INSET_BOUNDS[:2])) & (r.usgs_lat.astype(float).between(*INSET_BOUNDS[2:])))
    mtj = {w: r[in_mtj(r)] for w, r in results.items()}

    # -- (c) location error --
    LOC_BINS = np.logspace(-1, 3, 20)
    x_b = MARGIN_L + map_w + GAP
    axes_b = stacked_hists(x_b, {w: r.loc_err_km.astype(float).values for w, r in results.items()},
                           {w: r.loc_err_km.astype(float).values for w, r in mtj.items()}, LOC_BINS,
                           lambda m: f'{m:.1f} km', 'Location error (km)')
    axes_b[0].text(0, 0.87, '(c)', transform=axes_b[0].transAxes, ha='left', va='bottom', fontsize=13, fontweight='bold')
    for ax in axes_b:
        ax.axvline(LARGE_ERR_KM, color='k', ls='-', lw=0.9, alpha=0.6)
    axes_b[0].annotate('large error', xy=(LARGE_ERR_KM, 0.96), xycoords=('data', 'axes fraction'), xytext=(3, 0),
                       textcoords='offset points', ha='left', va='top', fontsize=9, alpha=0.8, rotation=90)
    axes_b[-1].set_xscale('log')
    axes_b[-1].set_xlim(0.015, 300)                  # empty room on the left for the labels
    axes_b[-1].set_xticks([0.1, 1, 10, 100])
    axes_b[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))

    # -- (d) magnitude error (shared bins) --
    mag_vals = {w: r.mag_err.astype(float).dropna().values for w, r in results.items()}
    mag_mtj = {w: r.mag_err.astype(float).dropna().values for w, r in mtj.items()}
    mag_all = np.concatenate(list(mag_vals.values()))
    mag_bins = np.linspace(mag_all.min(), mag_all.max(), len(LOC_BINS)) if len(mag_all) else np.linspace(-2, 2, len(LOC_BINS))   # same number of bins as (c)
    axes_c = stacked_hists(x_b + HIST_W + GAP_BC, mag_vals, mag_mtj, mag_bins,
                           lambda m: f'{m:+.2f}'.replace('-', '−'), 'Magnitude − USGS mag')
    axes_c[0].text(0, 0.87, '(d)', transform=axes_c[0].transAxes, ha='left', va='bottom', fontsize=13, fontweight='bold')
    for ax in axes_c:
        ax.axvline(0, color='k', lw=0.8, alpha=0.5)

    # -- (a) map of locations, colored by run --
    ax_map = fig.add_axes(rect(MARGIN_L, map_w), projection=proj)
    ax_map.set_extent(extent, crs=proj)

    # Inset (b): zoom on the MTJ region, above the histograms and spanning both columns
    in_w = 2 * HIST_W + GAP_BC
    ax_in = fig.add_axes([x_b / fig_w, (MARGIN_B + map_h - IN_H) / fig_h, in_w / fig_w, IN_H / fig_h], projection=proj)
    in_h = IN_H
    in_ext = list(INSET_BOUNDS)                      # widen one side so the extent matches the inset's shape (no shrinking)
    if (in_ext[1] - in_ext[0]) / (in_ext[3] - in_ext[2]) < in_w / in_h:
        c, half = 0.5 * (in_ext[0] + in_ext[1]), 0.5 * (in_ext[3] - in_ext[2]) * in_w / in_h
        in_ext[0], in_ext[1] = c - half, c + half
    else:
        c, half = 0.5 * (in_ext[2] + in_ext[3]), 0.5 * (in_ext[1] - in_ext[0]) * in_h / in_w
        in_ext[2], in_ext[3] = c - half, c + half
    ax_in.set_extent(in_ext, crs=proj)
    for sp in ax_in.spines.values():
        sp.set_linewidth(1.5)
    ax_in.text(0.015, 0.97, '(b)', transform=ax_in.transAxes, ha='left', va='top', fontsize=13, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='none'), zorder=10)
    for (cx, cy), (fx, fy) in (((in_ext[1], in_ext[3]), (0, 1)), ((in_ext[1], in_ext[2]), (0, 0))):   # box corners -> inset corners
        fig.add_artist(ConnectionPatch(xyA=(cx, cy), coordsA='data', axesA=ax_map, xyB=(fx, fy), coordsB='axes fraction', axesB=ax_in,
                                       color='k', lw=0.8, alpha=0.35, zorder=1))
    ax_map.plot([in_ext[0], in_ext[1], in_ext[1], in_ext[0], in_ext[0]], [in_ext[2], in_ext[2], in_ext[3], in_ext[3], in_ext[2]],
                color='k', lw=1.0, transform=proj, zorder=7)    # where the inset is looking

    usgs_pts = pd.concat([r[['anss_id', 'usgs_lat', 'usgs_lon']] for r in results.values()]).drop_duplicates('anss_id').astype(
        {'usgs_lat': float, 'usgs_lon': float})
    for ax in (ax_map, ax_in):
        ax.add_feature(cfeature.LAND,      facecolor='#f0f0f0', zorder=0)
        ax.add_feature(cfeature.OCEAN,     facecolor='#d6eaf8', zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=1)
        ax.add_feature(cfeature.STATES,    linewidth=0.4, edgecolor='gray', zorder=1)
        for which, color in RUNS.items():            # arrows from each run's location to the USGS location
            m = results[which].astype({'lat': float, 'lon': float, 'usgs_lat': float, 'usgs_lon': float})
            ax.quiver(m.lon.values, m.lat.values, (m.usgs_lon - m.lon).values, (m.usgs_lat - m.lat).values,
                      angles='xy', scale_units='xy', scale=1, color=color, alpha=0.3, width=0.0025,
                      headwidth=3, headlength=3, headaxislength=4., transform=proj, zorder=4)
        for which, color in RUNS.items():            # empty runs still get their legend entry
            m = results[which].astype({'lat': float, 'lon': float})
            ax.scatter(m.lon, m.lat, color=color, s=30 * SIZE_SCALE[which], alpha=0.5,
                       edgecolors='white', linewidths=0.4, transform=proj, zorder=5, label=LABELS[which])
        ax.scatter(usgs_pts.usgs_lon, usgs_pts.usgs_lat, marker='x', c='black', s=35, linewidths=1.1,
                   transform=proj, zorder=6, alpha=0.5, label='ANSS locations')

    for set_ticks, lo_, hi_ in ((ax_map.set_xticks, *extent[:2]), (ax_map.set_yticks, *extent[2:])):   # on round 0.1 deg values
        set_ticks(np.round(np.linspace(np.ceil(lo_ * 10) / 10, np.floor(hi_ * 10) / 10, 5), 1), crs=proj)
    ax_map.set_xticks(ax_map.get_xticks()[:-1], crs=proj)   # easternmost label would run into panel (c)
    ax_map.xaxis.set_major_formatter(LongitudeFormatter(number_format='.1f'))
    ax_map.yaxis.set_major_formatter(LatitudeFormatter(number_format='.1f'))
    ax_map.text(0.01, 0.98, '(a)', transform=ax_map.transAxes, ha='left', va='top', fontsize=13, fontweight='bold')
    ax_map.legend(loc='lower left', fontsize=9, framealpha=0.9)
    save(fig, seq, fig_w, fig_h, map_w, map_h)


#%% Make the figures
for seq in SEQUENCES:
    results = load_results(seq)
    (california_figure if seq == 'California_Benchmark' else case_study_figure)(seq, results)
