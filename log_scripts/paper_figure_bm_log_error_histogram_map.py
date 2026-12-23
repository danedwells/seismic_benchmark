"""
Comparison of location and magnitude error histograms for one sequence, overlaid (see
run_error_histograms.py for the single-run version):
  EPIC     pure EPIC replay logs   (log_files/<SEQUENCE>-selected/<SEQUENCE>_EPIC_50_25_grid)
  Control  Control EPIC replay logs
  ETAS     bEPIC re-run (ETAS prior, station mask, calibrated sigma): output/<SEQUENCE>_station_masking.csv, alert rows
           (run_station_masking.py); missing file -> empty placeholder
The sigma_only / sigma_and_prior logs are still parsed into log_results_*.csv (used by make_log_table.py and
improvement_map_logs.py) but are not plotted.

For the log runs, reads every <anss_id>.log in a run folder (parsing_tools.py), finds the EPIC event that matches the
USGS/ANSS event (within MAX_ORIGIN_DIFF_S and 100 km), saves every version of that event whose station count (nS, the E:I: column) reaches N_TRIGS (epic_alerted = 1 if EPIC alerted
at that version), and plots the first of them that alerted (ALERTS_ONLY; parsing_tools.pick_version).  Events without one are skipped.
USGS solutions are cached to a CSV so re-runs don't re-query ComCat.

NEW_LOGS=1 python paper_figure_bm_log_error_histogram_map.py   (2026-12-18)  Amy's California benchmark runs on the intended 25/50 grid (log_files/California_Benchmark-selected/
  California_Benchmark_{control,sigma_and_prior}/epic; the old 50/25 runs are in old_50_25/).  Control and ETAS are then both the real EPIC logs (ETAS = sigma_and_prior, not the bEPIC re-run
  csv); EPIC has no 25/50 run yet and is drawn as 'results pending'.  Files get the suffix _logs_25_50 (log_results_..., figure) so the old ones are not overwritten.  Without NEW_LOGS the
  script reads the same folders, i.e. NOW the new control / sigma_and_prior logs together with the old 50/25 EPIC logs: do not mix them.
"""
#%%
import os
import sys
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from obspy.geodetics import gps2dist_azimuth

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark.usgs import get_usgs_event
import benchmark.config_california as config
from benchmark import parsing_tools

# Sequence -> case-study key in config.FOCUS_EVENTS_MAINSHOCK.  The figure size follows the map extent (see the paper-style cell).
SEQUENCE = os.environ.get('SEQUENCE', 'California_Benchmark')     # 'California_Benchmark' | 'Testsuite' (placeholder, no logs yet)
LOG_PREFIX = {'California_Benchmark': 'CA_benchmark_', 'Testsuite': ''}[SEQUENCE]   # log files are <prefix><anss_id>.log
RUNS = {'epic': 'gray', 'control': 'blue', 'rerun': 'red'}          # plotted, in draw order
LABELS = {'epic': 'EPIC', 'control': 'Control', 'rerun': 'ETAS'}   # names shown on the paper figure
LOG_RUNS = {'epic': {'California_Benchmark': 'EPIC', 'Testsuite': 'EPIC'}[SEQUENCE], 'control': 'control', 'sigma_only': 'sigma_only', 'sigma_and_prior': 'sigma_and_prior'}   # run -> log folder suffix

NEW_LOGS = os.environ.get('NEW_LOGS') == '1'      # Amy's 25/50 logs: Control and ETAS from the logs, EPIC pending
LOG_TAG = '_logs_25_50' if NEW_LOGS else ''
# NEW_LOGS only: what fills the EPIC panel while there is no 25/50 EPIC log.  'pending' = empty panel; 'replay' = bEPIC replay of the old EPIC logs at 25/50 (no prior, sigma 1, no mask:
# rerun_ALL.py RUN=epic OUT_TAG=_epic_sched_epicold); 'old_logs' = the old 50/25 EPIC logs themselves.  The figure file gets the suffix _epic_<source>.
EPIC_SOURCE = os.environ.get('EPIC_SOURCE', 'pending')
EPIC_REPLAY_CSV = Path(__file__).resolve().parent / 'output' / 'rerun_ALL_California_Benchmark_epic_g25_50_epic_sched_epicold.csv'
# NEW_LOGS only: ETAS panel from 'log' (Amy's sigma_and_prior log; she ran sigma 0.22 by mistake, 0.35 is the calibrated value) or 'replay' (bEPIC replay with her per-event priors and the station
# mask at ETAS_SIGMA, default 0.35: rerun_ALL.py RUN=rerun PER_EVENT=1 SIGMA_S=0.35 OUT_TAG=_newlogs_perevent_mask_fresh_sig0.35)
ETAS_SOURCE = os.environ.get('ETAS_SOURCE', 'log')
ETAS_SIGMA = os.environ.get('ETAS_SIGMA', '0.35')
# ETAS_TRIGGERS: 'etas' = triggers / schedule of Amy's ETAS log (default); 'control' = those of the CONTROL log (rerun_ALL.py LOGS_FROM=control OUT_TAG=_newlogs_perevent_sig<x>_ctltrig, mask on)
ETAS_TRIGGERS = os.environ.get('ETAS_TRIGGERS', 'etas')
ETAS_REPLAY_CSV = Path(__file__).resolve().parent / 'output' / ('rerun_ALL_California_Benchmark_rerun_g25_50_newlogs_perevent_' + (
    f'mask_fresh_sig{ETAS_SIGMA}.csv' if ETAS_TRIGGERS == 'etas' else f'sig{ETAS_SIGMA}_ctltrig.csv'))
FIG_TAG = (LOG_TAG + (f'_epic_{EPIC_SOURCE}' if NEW_LOGS and EPIC_SOURCE != 'pending' else '')
           + (f'_etas_replay_sig{ETAS_SIGMA.replace(".", "")}' + ('_ctltrig' if ETAS_TRIGGERS == 'control' else '') if NEW_LOGS and ETAS_SOURCE == 'replay' else ''))
if NEW_LOGS:
    LOG_RUNS.pop('sigma_only')                        # no 25/50 run of this
    if EPIC_SOURCE != 'old_logs':
        LOG_RUNS.pop('epic')
    LABELS['epic'] = {'pending': 'EPIC', 'replay': 'EPIC (replay)', 'old_logs': 'EPIC (50/25 logs)'}[EPIC_SOURCE]
    if ETAS_SOURCE == 'replay':
        LABELS['rerun'] = f'ETAS σ = {ETAS_SIGMA} (replay)' if ETAS_TRIGGERS == 'etas' else f'ETAS σ = {ETAS_SIGMA}, Control triggers'

N_TRIGS = 4
MAX_ORIGIN_DIFF_S = 30          # match log event to USGS origin time within this
MIN_USGS_MAG = 3.5            # only compare events with USGS magnitude >= this (None = all)
ALERTS_ONLY = True              # plot the first version with nS >= N_TRIGS that EPIC alerted on (False: first version, alerted or not)
USGS_CACHE = Path(__file__).resolve().parent / 'output' / f'usgs_cache_{SEQUENCE}.csv'

#%% Parse logs: one row (event, version) per E:I: line with eventid > 0
all_logs = {}
for which, folder in LOG_RUNS.items():
    run_dir = ROOT / 'log_files' / f'{SEQUENCE}-selected' / f'{SEQUENCE}_{folder}'
    run_dir = run_dir / 'epic' if (run_dir / 'epic').is_dir() else run_dir    # some runs still have the nested folder
    
    # If not found
    if not run_dir.is_dir():
        raise FileNotFoundError(f'No logs for {SEQUENCE}: {run_dir} does not exist')

    # Read the log
    all_logs[which] = {p.stem.removeprefix(LOG_PREFIX): parsing_tools.read_ei(p) for p in sorted(run_dir.glob('*.log'))}
    logs = all_logs[which]
    print(f'{which}: {len(logs)} logs; {sum((d.nS >= N_TRIGS).any() for d in logs.values())} reach nS >= {N_TRIGS}; {sum((d.Ast == 1).any() for d in logs.values())} contain an alerted event')

# ----------------------------------------------------------------------
#%% USGS solutions (cached)
# ----------------------------------------------------------------------
# We need the USGS events. This downloads and saves, and/or reads from disk.

def fetch_usgs(anss_id):
    # Get usgs events
    try:
        g = get_usgs_event(anss_id)
        lon, lat, dep = g['geometry']['coordinates']
        return dict(anss_id=anss_id, lat=lat, lon=lon, mag=g['properties']['mag'],
                    time=pd.to_datetime(g['properties']['time'], unit='ms'))
    except Exception as e:
        print(f'USGS lookup failed for {anss_id}: {e}')

usgs = pd.read_csv(USGS_CACHE, parse_dates=['time']) if USGS_CACHE.exists() else pd.DataFrame(
    columns=['anss_id', 'lat', 'lon', 'mag', 'time'])

# Check for missing events
todo = sorted({i for logs in all_logs.values() for i, d in logs.items() if (d.nS >= N_TRIGS).any()} - set(usgs.anss_id))

# If events are missing, download them and save.
if todo:
    with ThreadPoolExecutor(8) as ex:
        new = [r for r in ex.map(fetch_usgs, todo) if r]
    usgs = pd.concat([usgs, pd.DataFrame(new)], ignore_index=True)
    usgs.to_csv(USGS_CACHE, index=False)
usgs = usgs.set_index('anss_id')

# ----------------------------------------------------------------------
#%% Errors of every version with nS >= N_TRIGS (one row per event and version, like run_station_masking.py)
# ----------------------------------------------------------------------
all_versions = {}

# TODO - cadn this be done without a double nested loop?
# Iterate over the runs (EPIC, bEPIC, bEPIC with masking)
for which, logs in all_logs.items():

    rows = []
    # iterate over events
    for anss_id, log in logs.items():
        if log.empty or anss_id not in usgs.index:
            continue

        # locate the USGS event
        usgs_event = usgs.loc[anss_id]

        # Magnitude check
        if MIN_USGS_MAG is not None and not usgs_event.mag >= MIN_USGS_MAG:
            continue

        # Several events can be in one log; 
        # take the EPIC event that matches USGS, 
        # then all its versions with enough stations
        eventid = parsing_tools.match_event(log, usgs_event.time, usgs_event.lat, usgs_event.lon, max_dt_s=MAX_ORIGIN_DIFF_S)
        if eventid is None:
            continue
        event_versions = log[(log.eventid == eventid) & (log.nS >= N_TRIGS)]
        for _, v in event_versions.iterrows():
            # Get these attributes
            rows.append(dict(anss_id=anss_id, 
                             ver=v.ver, 
                             nS=v.nS, 
                             epic_alerted=int(v.Ast == 1), 
                             usgs_mag=usgs_event.mag,
                             loc_err_km=gps2dist_azimuth(usgs_event.lat, usgs_event.lon, v.lat, v.lon)[0] / 1e3,
                             mag=v.mag, 
                             mag_err=v.mag - usgs_event.mag, 
                             lat=v.lat, 
                             lon=v.lon,
                             usgs_lat=usgs_event.lat, 
                             usgs_lon=usgs_event.lon))
            
    all_versions[which] = pd.DataFrame(rows)
    print(f'{which}: {all_versions[which].anss_id.nunique()} events, {len(all_versions[which])} versions with nS >= {N_TRIGS}'
          + (f' and USGS M >= {MIN_USGS_MAG}' if MIN_USGS_MAG is not None else ''))

# Every version of every log run, for tables and other scripts (they pick the version with parsing_tools.pick_version)
pd.concat([v.assign(run=w) for w, v in all_versions.items()]).to_csv(
    Path(__file__).resolve().parent / 'output' / f'log_results_{SEQUENCE}_nS{N_TRIGS}{LOG_TAG}.csv', index=False)

# GEt the RERUN of station masking from bEPIC w/sigma and ETAS prior
# bEPIC re-run: every version too (run_station_masking.py)
rerun_csv = Path(__file__).resolve().parent / 'output' / f'{SEQUENCE}_station_masking.csv'
if NEW_LOGS:
    all_versions['rerun'] = pd.read_csv(ETAS_REPLAY_CSV) if ETAS_SOURCE == 'replay' else all_versions['sigma_and_prior']   # replay (mask, sigma 0.22) or the real EPIC ETAS logs
    if EPIC_SOURCE == 'replay':
        all_versions['epic'] = pd.read_csv(EPIC_REPLAY_CSV)                                        # bEPIC replay, 25/50, no prior, sigma 1, no mask
    elif EPIC_SOURCE == 'pending':
        all_versions['epic'] = pd.DataFrame(columns=all_versions['control'].columns)               # placeholder: 'results pending'
elif rerun_csv.exists():
    all_versions['rerun'] = pd.read_csv(rerun_csv)
else:
    warnings.warn(f'ETAS: {rerun_csv.name} not found; plotting a placeholder')
    all_versions['rerun'] = pd.DataFrame(columns=all_versions['control'].columns)

# The version plotted for each event: the first with nS >= N_TRIGS, alerted only if ALERTS_ONLY
results = {which: parsing_tools.pick_version(all_versions[which], N_TRIGS, ALERTS_ONLY) for which in RUNS}
for which, r in results.items():
    print(f'{which}: {len(r)} events plotted')
    print(r[['loc_err_km', 'mag_err']].describe())

#%% Paper-style figure (layout/style from plot_paper_benchmark_comp.py)
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import ConnectionPatch
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

CA_EXTENT = [-126.0, -113.5, 32.0, 42.5]         # lon_min, lon_max, lat_min, lat_max; used until there are results
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif', 'axes.titlesize': 13, 'axes.titleweight': 'bold',
                     'axes.labelsize': 11, 'figure.dpi': 150})
proj = ccrs.PlateCarree()
SIZE_SCALE = dict(zip(RUNS, (1.6, 1.3, 1.1)))   # decreasing with draw order so overlapping dots read as concentric
BUF = 0.1                                        # degrees added around the plotted locations
MAP_W, MAP_H_MIN, MAP_H_MAX = 9.0, 5.0, 9.0      # map panel (inches): width, and the limits of its height
HIST_W, GAP = 2.5, 0.1875                           # width of each histogram column; gap before the first column
GAP_BC = 0.1875                                  # gap between the (c) and (d) histogram columns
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

IN_H, IN_GAP = 2.6, 0.3                          # inset map height above (b)+(c), and the gap between it and the histograms
HIST_H = map_h - IN_H - IN_GAP                   # histogram columns are compressed to leave room for the inset
fig_w = MARGIN_L + map_w + GAP + 2 * HIST_W + GAP_BC + MARGIN_R
fig_h = MARGIN_B + map_h + MARGIN_T

# rectangle function
def rect(x, w):                                  # inches -> figure fractions, spanning the map's vertical range
    return [x / fig_w, MARGIN_B / fig_h, w / fig_w, map_h / fig_h]

# Make histograms stacked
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
            ax.axvline(med, ymax=0.68, color=color, ls='--', lw=1.5)      # stops below the labels
            ax.annotate(fmt(med), xy=(0.03, 0.82), xytext=(0, -17), xycoords='axes fraction', textcoords='offset points',
                        ha='left', va='top', fontsize=11, color=color, fontweight='bold')
            sub = mtj_values[which]
            if len(sub):
                ax.hist(sub, bins=bins, histtype='step', color=color, lw=1.6, weights=np.full(len(sub), 1 / len(sub)))
                msub = np.median(sub)
                ax.axvline(msub, ymax=0.68, color=color, ls=':', lw=1.8)
                ax.annotate('MTJ ' + fmt(msub), xy=(0.03, 0.82), xytext=(0, -31), xycoords='axes fraction',
                            textcoords='offset points', ha='left', va='top', fontsize=9, color=color, fontweight='bold')
        else:
            ax.text(0.5, 0.25, 'results pending', transform=ax.transAxes, ha='center', va='center',
                    fontsize=11, color=color, alpha=0.6, style='italic')
        ax.annotate(LABELS[which], xy=(0.03, 0.82), xycoords='axes fraction', ha='left', va='top',
                    fontsize=min(13, 13 * 22 / len(LABELS[which])), color=color, fontweight='bold')   # long names shrink to fit the panel
        ax.set_yticks([])
        ax.spines[['top', 'right', 'left']].set_visible(False)
        if i < len(RUNS) - 1:
            ax.tick_params(labelbottom=False, bottom=False)
    axes[-1].set_xlabel(xlabel)
    ymax = max(a.get_ylim()[1] for a, which in zip(axes, RUNS) if len(values[which]))   # a 'results pending' panel has the default ylim (0, 1): it must not set the scale
    for a in axes:
        a.set_ylim(0, 1.4 * ymax)   # headroom: tallest bar reaches ~70% of the panel
    return axes

# initiate the figure
fig = plt.figure(figsize=(fig_w, fig_h))

INSET_BOUNDS = (-125.4, -123.1, 39.90, 41.00)      # lon_min, lon_max, lat_min, lat_max of the MTJ zoom (before aspect fit)
LARGE_ERR_KM = 100                               # vertical line in (b)
def in_mtj(r):                                   # events whose ANSS location is inside the MTJ zoom box
    return ((r.usgs_lon.astype(float).between(*INSET_BOUNDS[:2])) & (r.usgs_lat.astype(float).between(*INSET_BOUNDS[2:])))

mtj = {w: r[in_mtj(r)] for w, r in results.items()}

# -- (b) location error --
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

# -- (c) magnitude error (shared bins) --
mag_vals = {w: r.mag_err.astype(float).dropna().values for w, r in results.items()}
mag_mtj = {w: r.mag_err.astype(float).dropna().values for w, r in mtj.items()}
mag_all = np.concatenate(list(mag_vals.values()))
mag_bins = np.linspace(mag_all.min(), mag_all.max(), len(LOC_BINS)) if len(mag_all) else np.linspace(-2, 2, len(LOC_BINS))   # same number of bins as (b)
axes_c = stacked_hists(x_b + HIST_W + GAP_BC, mag_vals, mag_mtj, mag_bins,
                       lambda m: f'{m:+.2f}'.replace('-', '−'), 'Magnitude − USGS mag')
axes_c[0].text(0, 0.87, '(d)', transform=axes_c[0].transAxes, ha='left', va='bottom', fontsize=13, fontweight='bold')
for ax in axes_c:
    ax.axvline(0, color='k', lw=0.8, alpha=0.5)

# -- (a) map of locations, colored by run --
ax_map = fig.add_axes(rect(MARGIN_L, map_w), projection=proj)
ax_map.set_extent(extent, crs=proj)

# Inset: zoom on the MTJ region, above the histograms and spanning both columns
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

out_stem = Path(__file__).resolve().parent / 'figures' / f'{SEQUENCE}_location_hist_{N_TRIGS}_comp{FIG_TAG}'
fig.savefig(out_stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
print('Saved', out_stem, f'(figure {fig_w:.1f} x {fig_h:.1f} in, map {map_w:.1f} x {map_h:.1f} in)')

# %%
