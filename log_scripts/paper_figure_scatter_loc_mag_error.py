#%%
# =============================================================================
# 2x2 scatter of horizontal location error (log x) vs magnitude error (linear y), one point per event and run.
# Panels: (a) California Benchmark, (b) MTJ 2024 M7, (c) Ridgecrest, (d) Test Suite (no data yet: union of a-c for now).
# Runs: EPIC (log replay), Control (log replay), ETAS (bEPIC re-run). Same sources and filters as
# paper_figure_improvement_map_logs.py: first alerted version with >= N_TRIGS stations, USGS M >= 3.5.
# Needs output/log_results_<SEQ>_nS<N>.csv (paper_figure_bm_log_error_histogram_map.py) and output/<SEQ>_station_masking.csv.
# =============================================================================
import os
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from benchmark import parsing_tools

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEQUENCES  = {'California_Benchmark': 'California Benchmark', 'MTJ': '2024 MTJ M7', 'Ridgecrest': 'Ridgecrest'}
N_TRIGS    = 4
MIN_MAG    = 3.5
RUNS   = {'epic': 'gray', 'control': 'blue', 'rerun': 'red'}          # draw order
LABELS = {'epic': 'EPIC', 'control': 'Control', 'rerun': 'ETAS'}
SIZE   = {'epic': 14, 'control': 14, 'rerun': 14}
MIN_ERR_KM = 0.1      # location errors below this are drawn at this value (log axis)

plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif', 'axes.titlesize': 13, 'axes.titleweight': 'bold',
                     'axes.labelsize': 11, 'figure.dpi': 150, 'savefig.transparent': True})

#%%
# One row per event and run, per sequence
parts = []
for seq in SEQUENCES:
    logs  = pd.read_csv(os.path.join(OUTPUT_DIR, 'output', f'log_results_{seq}_nS{N_TRIGS}.csv'))
    rerun = pd.read_csv(os.path.join(OUTPUT_DIR, 'output', f'{seq}_station_masking.csv')).assign(run='rerun')
    ev = pd.concat([logs[logs.run.isin(['epic', 'control'])], rerun]).assign(sequence=seq)
    ev = parsing_tools.pick_version(ev.query('usgs_mag >= @MIN_MAG'), N_TRIGS)
    parts.append(ev.drop_duplicates(['anss_id', 'run']))
data = {seq: p for seq, p in zip(SEQUENCES, parts)}
union = pd.concat(parts).drop_duplicates(['anss_id', 'run'])         # an event in two sequences is counted once

panels = [(SEQUENCES['California_Benchmark'], data['California_Benchmark']), (SEQUENCES['MTJ'], data['MTJ']),
          (SEQUENCES['Ridgecrest'], data['Ridgecrest']), ('Test Suite (union of a–c)', union)]

#%%
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
fig.subplots_adjust(hspace=0.28, wspace=0.28)
for ax, (title, df), letter in zip(axes.flat, panels, 'abcd'):
    for run, color in RUNS.items():
        r = df[df.run == run].dropna(subset=['loc_err_km', 'mag_err'])
        ax.scatter(r.loc_err_km.clip(lower=MIN_ERR_KM), r.mag_err, s=SIZE[run], color=color, alpha=0.5, linewidths=0,
                   label=f'{LABELS[run]} (n={len(r)})')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xscale('log')
    ax.text(0.02, 0.97, f'({letter}) {title}', transform=ax.transAxes, ha='left', va='top', fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(loc='lower right', fontsize=9, markerscale=1.5)
# KDE of the location errors (log10 km) for the three runs, above every panel, sharing its x axis
xs = np.logspace(np.log10(MIN_ERR_KM), 2.3, 300)
ys = np.linspace(-3, 2.4, 300)
for ax, (title, df) in zip(axes.flat, panels):
    kde_ax = ax.inset_axes([0, 1.03, 1, 0.15], sharex=ax)
    for run, color in RUNS.items():
        e = df[df.run == run].loc_err_km.dropna().clip(lower=MIN_ERR_KM)
        d = gaussian_kde(np.log10(e))(np.log10(xs))
        kde_ax.plot(xs, d, color=color, lw=1.8)
        kde_ax.fill_between(xs, d, color=color, alpha=0.15)
    kde_ax.set_ylim(bottom=0)
    kde_ax.set_yticks([])
    kde_ax.tick_params(labelbottom=False)
    # KDE of the magnitude errors, to the right of the panel, sharing its y axis
    kde_y = ax.inset_axes([1.03, 0, 0.15, 1], sharey=ax)
    for run, color in RUNS.items():
        m = df[df.run == run].mag_err.dropna()
        d = gaussian_kde(m)(ys)
        kde_y.plot(d, ys, color=color, lw=1.8)
        kde_y.fill_betweenx(ys, d, color=color, alpha=0.15)
    kde_y.set_xlim(left=0)
    kde_y.set_xticks([])
    kde_y.tick_params(labelleft=False)
    kde_y.set_xlabel('Density')
for ax in axes[1]:   # x axis shared: label the bottom row only
    ax.tick_params(labelbottom=True)
    ax.set_xlabel('Horizontal location error (km)')
for ax in axes[:, 0]:
    ax.set_ylabel('Magnitude error')
os.makedirs(os.path.join(OUTPUT_DIR, 'figures'), exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUTPUT_DIR, 'figures', f'scatter_loc_mag_error.{ext}'), dpi=200, bbox_inches='tight')
