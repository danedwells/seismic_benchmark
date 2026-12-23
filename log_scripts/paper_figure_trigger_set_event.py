"""
Does the trigger set explain why ETAS and Control locate one event differently?  (analysis figure, 2026-12-23)

Event nc73541781 (M4.69, offshore MTJ), the largest MTJ error of the ETAS run: Control 38 km at its first alert, ETAS 83 km.  Trajectories from the first alert to the later versions of
  Control            Amy's new 25/50 Control log (KDE prior, sigma 1)
  ETAS               Amy's new 25/50 ETAS log (per-event ETAS prior, sigma 0.22)
  ETAS, Control triggers   bEPIC replay of ETAS (same per-event prior, sigma 0.22, station mask) on the triggers, schedule, clusters and tterr flags of the CONTROL log
                     (rerun_ALL.py RUN=rerun PER_EVENT=1 SIGMA_S=0.22 LOGS_FROM=control OUT_TAG=_newlogs_perevent_sig0.22_ctltrig)
Also the same ETAS replay with sigma 0.27 and 0.35 (OUT_TAG=_newlogs_perevent_sig<x>_ctltrig).
(a) map with the stations of each log's alert version, (b) location error against the number of stations; (b) also has two thin decomposition replays on the Control triggers:
KDE prior with sigma 0.22 (RUN=control SIGMA_S=0.22 OUT_TAG=_newlogs_sig0.22_ctltrig) and the ETAS prior with sigma 1 (RUN=rerun PER_EVENT=1 SIGMA_S=1.0 LOGS_FROM=control OUT_TAG=_newlogs_perevent_sig1.0_ctltrig).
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
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from benchmark import parsing_tools

EVENT = 'nc73541781'
O = HERE / 'output' / 'rerun_ALL_California_Benchmark_'
LOGS = ROOT / 'log_files' / 'California_Benchmark-selected' / 'California_Benchmark_'
# key: (label, colour, line style, line width, csv, solution columns); the first three are drawn on the map and in (b), the last two only in (b)
SERIES = {
    'control':  ('Control', 'blue', '-', 2.2, 'control_g25_50_newlogs.csv', ('epic_lat', 'epic_lon', 'epic_err_km')),
    'etas':     ('ETAS σ = 0.22', 'red', '-', 2.2, 'rerun_g25_50_newlogs_perevent_sig0.22.csv', ('epic_lat', 'epic_lon', 'epic_err_km')),
    'etas_ctl': ('ETAS σ = 0.22, Control triggers', 'red', '--', 2.2, 'rerun_g25_50_newlogs_perevent_sig0.22_ctltrig.csv', ('lat', 'lon', 'loc_err_km')),
    'etas_ctl27': ('ETAS σ = 0.27, Control triggers', 'darkorange', '--', 2.2, 'rerun_g25_50_newlogs_perevent_sig0.27_ctltrig.csv', ('lat', 'lon', 'loc_err_km')),
    'etas_ctl35': ('ETAS σ = 0.35, Control triggers', '#7f0000', '--', 2.2, 'rerun_g25_50_newlogs_perevent_sig0.35_ctltrig.csv', ('lat', 'lon', 'loc_err_km')),
    'kde_s022': ('Control prior, σ = 0.22, Control triggers', 'blue', '--', 1.1, 'control_g25_50_newlogs_sig0.22_ctltrig.csv', ('lat', 'lon', 'loc_err_km')),
    'etas_s1':  ('ETAS prior, σ = 1, Control triggers', 'red', ':', 1.4, 'rerun_g25_50_newlogs_perevent_sig1.0_ctltrig.csv', ('lat', 'lon', 'loc_err_km')),
}
MAP_KEYS = ('control', 'etas', 'etas_ctl', 'etas_ctl27', 'etas_ctl35')
LABEL_NS = ('control', 'etas', 'etas_ctl')                 # station counts written on the map (the 0.27 / 0.35 replays share the same counts as the 0.22 one)
USGS = None
traj = {}
for k, (_, _, _, _, csv, cols) in SERIES.items():
    d = pd.read_csv(O.parent / (O.name + csv))
    d = d[d.anss_id == EVENT].sort_values('ver')
    USGS = d.iloc[0][['usgs_lat', 'usgs_lon', 'usgs_mag']]
    t = d[['ver', 'nS', 'epic_alerted', 'eventid', cols[0], cols[1], cols[2]]].set_axis(['ver', 'nS', 'alerted', 'eventid', 'lat', 'lon', 'err'], axis=1)
    first = t[(t.alerted == 1) & (t.nS >= 4)].ver.min()                       # first alert (the version the paper figures use)
    traj[k] = t[t.ver >= first].assign(alert=lambda x: x.ver == first)
    print(f'{k:9s} first alert version {int(first)}: ' + ', '.join(f'v{int(r.ver)} nS{int(r.nS)} {r.err:.1f} km' for r in traj[k].itertuples()))

# stations of the alert version in the two real logs
def alert_stations(folder, key):
    t = traj[key]; eid = int(t.eventid.iloc[0]); ver = int(t[t.alert].ver.iloc[0])
    eit = parsing_tools.read_eit(f'{LOGS}{folder}/epic/CA_benchmark_{EVENT}.log')
    s = eit[(eit.eventid == eid) & (eit.ver == ver)].drop_duplicates(['net', 'sta'])
    return {(r.net, r.sta): (r.lat, r.lon) for r in s.itertuples()}
st_ctl, st_etas = alert_stations('control', 'control'), alert_stations('sigma_and_prior', 'etas')
stations = {k: (v, 'both' if k in st_ctl and k in st_etas else 'control' if k in st_ctl else 'etas') for k, v in {**st_ctl, **st_etas}.items()}
print('alert-version stations: Control', sorted(s for _, s in st_ctl), '| ETAS', sorted(s for _, s in st_etas))

#%% Figure
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif', 'axes.labelsize': 11, 'figure.dpi': 150, 'savefig.transparent': True})
proj = ccrs.PlateCarree()
EXTENT = [-127.4, -123.3, 39.3, 41.15]                  # lon_min, lon_max, lat_min, lat_max (before the shape fit)
MAP_W, MAP_H = 8.6, 4.3
B_W, GAP = 4.3, 0.9
MARGIN_L, MARGIN_R, MARGIN_B, MARGIN_T = 0.95, 0.15, 0.85, 0.15
fig_w, fig_h = MARGIN_L + MAP_W + GAP + B_W + MARGIN_R, MARGIN_B + MAP_H + MARGIN_T
ext = list(EXTENT)                                       # widen one side so the extent has the panel's shape
if (ext[1] - ext[0]) * np.cos(np.radians(40.4)) / (ext[3] - ext[2]) < MAP_W / MAP_H:
    c, half = 0.5 * (ext[0] + ext[1]), 0.5 * (ext[3] - ext[2]) * MAP_W / MAP_H / np.cos(np.radians(40.4))
    ext[0], ext[1] = c - half, c + half
else:
    c, half = 0.5 * (ext[2] + ext[3]), 0.5 * (ext[1] - ext[0]) * np.cos(np.radians(40.4)) * MAP_H / MAP_W
    ext[2], ext[3] = c - half, c + half

fig = plt.figure(figsize=(fig_w, fig_h))
ax = fig.add_axes([MARGIN_L / fig_w, MARGIN_B / fig_h, MAP_W / fig_w, MAP_H / fig_h], projection=ccrs.PlateCarree())
ax_b = fig.add_axes([(MARGIN_L + MAP_W + GAP) / fig_w, MARGIN_B / fig_h, B_W / fig_w, MAP_H / fig_h])
ax.set_extent(ext, crs=proj)
ax.add_feature(cfeature.LAND,      facecolor='#f0f0f0', zorder=0)
ax.add_feature(cfeature.OCEAN,     facecolor='#d6eaf8', zorder=0)
ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=1)
ax.add_feature(cfeature.STATES,    linewidth=0.4, edgecolor='gray', zorder=1)

# -- (a) stations of the alert versions: both logs / Control only / ETAS only --
ST_STYLE = {'both': ('0.45', 'Station in both logs'), 'control': ('blue', 'Control log only'), 'etas': ('red', 'ETAS log only')}
for (net, sta), ((lat, lon), kind) in stations.items():
    ax.scatter(lon, lat, marker='^', s=75, color=ST_STYLE[kind][0], edgecolors='k', linewidths=0.7, transform=proj, zorder=3)
    left = sta == 'PETL'                                                                 # PETL and KCO are close: label PETL on the left
    ax.annotate(sta, (lon, lat), xycoords=proj._as_mpl_transform(ax), xytext=(-6 if left else 6, -3), textcoords='offset points', ha='right' if left else 'left',
                fontsize=8, color='k', zorder=3)

# -- (a) trajectories: first alert (big marker) -> later versions; a point repeated in consecutive versions is drawn once, labelled with its first station count --
def arrow(p, q, color, ls, lw):
    ax.annotate('', xy=(q[1], q[0]), xytext=(p[1], p[0]), xycoords=proj._as_mpl_transform(ax), textcoords=proj._as_mpl_transform(ax),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls, shrinkA=5, shrinkB=5, mutation_scale=12, alpha=0.9), zorder=5)
for k in MAP_KEYS:
    label, color, ls, lw, _, _ = SERIES[k]
    t = traj[k]
    pts = t.loc[(t[['lat', 'lon']].round(3).diff().abs().sum(axis=1) > 0) | t.alert]        # drop repeated solutions
    for (_, a), (_, b) in zip(pts.iloc[:-1].iterrows(), pts.iloc[1:].iterrows()):
        arrow((a.lat, a.lon), (b.lat, b.lon), color, ls, lw)
    hollow = ls == '--'
    for r in pts.itertuples():
        ax.scatter(r.lon, r.lat, s=130 if r.alert else 55, facecolors='white' if hollow else color, edgecolors=color, linewidths=1.8 if hollow else 0.8,
                   transform=proj, zorder=6)
        if k in LABEL_NS:
            ax.annotate(f'{int(r.nS)}', (r.lon, r.lat), xycoords=proj._as_mpl_transform(ax), xytext=(0, -17 if k == 'control' else 9), textcoords='offset points', ha='center',
                        fontsize=9, color=color, fontweight='bold', zorder=7)
ax.scatter(USGS.usgs_lon, USGS.usgs_lat, marker='*', s=330, color='gold', edgecolors='k', linewidths=0.9, transform=proj, zorder=8)

for set_ticks, lo_, hi_ in ((ax.set_xticks, *ext[:2]), (ax.set_yticks, *ext[2:])):
    set_ticks(np.round(np.arange(np.ceil(lo_ * 2) / 2, np.floor(hi_ * 2) / 2 + 0.1, 0.5 if set_ticks == ax.set_xticks else 0.5), 1), crs=proj)
ax.xaxis.set_major_formatter(LongitudeFormatter(number_format='.1f'))
ax.yaxis.set_major_formatter(LatitudeFormatter(number_format='.1f'))
ax.text(0.01, 0.98, '(a)', transform=ax.transAxes, ha='left', va='top', fontsize=13, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='none'), zorder=10)
handles = [mlines.Line2D([], [], color=SERIES[k][1], ls=SERIES[k][2], lw=SERIES[k][3], marker='o', markersize=7, mfc='white' if SERIES[k][2] == '--' else SERIES[k][1],
                         mew=1.6, label=SERIES[k][0]) for k in MAP_KEYS]
handles += [mlines.Line2D([], [], marker='*', ls='', color='gold', mec='k', markersize=13, label='ANSS location')]
handles += [mlines.Line2D([], [], marker='^', ls='', color=c, mec='k', markersize=8, label=l) for c, l in ST_STYLE.values()]
handles += [mlines.Line2D([], [], ls='', marker='o', color='0.5', markersize=11, label='First alert'), mlines.Line2D([], [], ls='', marker='o', color='0.5', markersize=6, label='Later version')]
ax.legend(handles=handles, loc='lower left', fontsize=9, framealpha=0.92, ncol=2, columnspacing=1.2)
ax.text(0.99, 0.02, 'numbers: stations', transform=ax.transAxes, ha='right', va='bottom', fontsize=9, color='0.3')

# -- (b) location error against the number of stations, same colours --
for k, (label, color, ls, lw, _, _) in SERIES.items():
    t = traj[k].drop_duplicates(['nS', 'err'])
    ax_b.plot(t.nS, t.err, color=color, ls=ls, lw=lw, alpha=0.9 if k in MAP_KEYS else 0.7, marker='o', markersize=6 if k in MAP_KEYS else 4,
              mfc='white' if ls == '--' and k in MAP_KEYS else color, label=label, zorder=3 if k in MAP_KEYS else 2)
    a = t[t.alert if 'alert' in t else slice(None)].iloc[:1]
    ax_b.scatter(a.nS, a.err, s=190, facecolors='none', edgecolors='k', linewidths=1.3, zorder=4)         # first alert
ax_b.set_yscale('log')
ax_b.set_yticks([10, 30, 100])
ax_b.get_yaxis().set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
ax_b.minorticks_off()
ax_b.set_xticks(range(4, 9))
ax_b.set_xlabel('Stations')
ax_b.set_ylabel('Location error (km)')
ax_b.spines[['top', 'right']].set_visible(False)
ax_b.text(0, 1.02, '(b)', transform=ax_b.transAxes, ha='left', va='bottom', fontsize=13, fontweight='bold')
ax_b.legend(fontsize=9, loc='upper left', frameon=False, bbox_to_anchor=(-0.02, -0.17), handlelength=2.6, labelspacing=0.4)
ax_b.annotate('ring: first alert', xy=(0.02, 0.03), xycoords='axes fraction', ha='left', va='bottom', fontsize=9, color='0.3')

out_stem = HERE / 'figures' / f'{EVENT}_trigger_set_trajectories'
fig.savefig(out_stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
print('Saved', out_stem, f'(figure {fig_w:.1f} x {fig_h:.1f} in)')
