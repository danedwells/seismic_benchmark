#%%
# =============================================================================
# Supplementary figure: California Benchmark events where the ETAS run locates WORSE than the Control run.
# Map of those events: USGS location (black dot), Control solution (blue), ETAS solution (red), each joined to USGS by a line.
# Same sources/filters as paper_figure_scatter_loc_mag_error.py: first alerted version with >= N_TRIGS stations, USGS M >= 3.5.
# Needs output/log_results_California_Benchmark_nS4.csv and output/California_Benchmark_station_masking.csv.
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from benchmark import parsing_tools

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEQ        = 'California_Benchmark'
N_TRIGS    = 4
MIN_MAG    = 3.5
MIN_WORSE_KM = 10.0    # only keep events where ETAS error exceeds Control error by more than this
COLORS = {'control': 'blue', 'rerun': 'red'}
LABELS = {'control': 'Control', 'rerun': 'ETAS'}

plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif', 'figure.dpi': 150, 'savefig.transparent': True})

#%%
logs  = pd.read_csv(os.path.join(OUTPUT_DIR, 'output', f'log_results_{SEQ}_nS{N_TRIGS}.csv'))
rerun = pd.read_csv(os.path.join(OUTPUT_DIR, 'output', f'{SEQ}_station_masking.csv')).assign(run='rerun')
ev = pd.concat([logs[logs.run == 'control'], rerun])
ev = parsing_tools.pick_version(ev.query('usgs_mag >= @MIN_MAG'), N_TRIGS).drop_duplicates(['anss_id', 'run'])

# one row per event with both runs side by side
w = ev.pivot(index='anss_id', columns='run', values=['lat', 'lon', 'loc_err_km']).dropna()
w.columns = [f'{a}_{b}' for a, b in w.columns]      # e.g. lat_control, loc_err_km_rerun
w['usgs_lat'] = ev.drop_duplicates('anss_id').set_index('anss_id').usgs_lat
w['usgs_lon'] = ev.drop_duplicates('anss_id').set_index('anss_id').usgs_lon
w['delta'] = w.loc_err_km_rerun - w.loc_err_km_control
worse = w[w.delta > MIN_WORSE_KM].sort_values('delta', ascending=False)
print(f'{len(worse)} of {len(w)} events: ETAS worse than Control (median +{worse.delta.median():.2f} km, max +{worse.delta.max():.1f} km)')

#%%
proj = ccrs.PlateCarree()
lats = np.concatenate([worse.usgs_lat, worse.lat_control, worse.lat_rerun])
lons = np.concatenate([worse.usgs_lon, worse.lon_control, worse.lon_rerun])
pad = 0.3
extent = [lons.min() - pad, lons.max() + pad, lats.min() - pad, lats.max() + pad]
fig = plt.figure(figsize=(8, 8 * (extent[3] - extent[2]) / ((extent[1] - extent[0]) * np.cos(np.radians(37)))))
ax = fig.add_subplot(1, 1, 1, projection=proj)
ax.set_extent(extent, crs=proj)
ax.add_feature(cfeature.LAND, facecolor='lightgray', zorder=0)
ax.add_feature(cfeature.OCEAN, facecolor='lightcyan', zorder=0)
ax.add_feature(cfeature.COASTLINE, linewidth=0.7, zorder=3)
ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor='gray', zorder=3)
for run, color in COLORS.items():
    for _, r in worse.iterrows():
        ax.plot([r.usgs_lon, r[f'lon_{run}']], [r.usgs_lat, r[f'lat_{run}']], color=color, lw=0.8, alpha=0.6, zorder=4, transform=proj)
    ax.scatter(worse[f'lon_{run}'], worse[f'lat_{run}'], s=22, color=color, edgecolor='k', linewidths=0.3, zorder=5,
               label=f'{LABELS[run]} location', transform=proj)
ax.scatter(worse.usgs_lon, worse.usgs_lat, s=16, color='k', zorder=6, label='USGS location', transform=proj)
ax.legend(loc='upper right', fontsize=10, title=f'{len(worse)} events where ETAS is worse than Control', title_fontsize=9)
gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.5)
gl.top_labels = gl.right_labels = False

os.makedirs(os.path.join(OUTPUT_DIR, 'figures'), exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUTPUT_DIR, 'figures', f'supp_etas_worse_than_control_map.{ext}'), dpi=200, bbox_inches='tight')

#%%
# Table of the events on the map, worst first
info = ev.drop_duplicates('anss_id').set_index('anss_id')[['usgs_mag', 'usgs_lat', 'usgs_lon']]
nS = ev[ev.run == 'rerun'].set_index('anss_id').nS
table = pd.DataFrame({'Event': worse.index, 'M': info.usgs_mag.reindex(worse.index).values,
                      'Lat': worse.usgs_lat.values, 'Lon': worse.usgs_lon.values,
                      'Stations': nS.reindex(worse.index).values.astype(int),
                      'Control (km)': worse.loc_err_km_control.values, 'ETAS (km)': worse.loc_err_km_rerun.values,
                      'Change (km)': worse.delta.values})
print(table.round(2).to_string(index=False))
table.round(2).to_csv(os.path.join(OUTPUT_DIR, 'output', 'supp_etas_worse_than_control_table.csv'), index=False)

#%%
# Location error vs magnitude for the events ETAS locates worse than Control by > MIN_WORSE_KM (same as the map),
# dropping those where both runs are within MIN_BOTH_KM of USGS. Control and ETAS side by side, linear axes, paired events.
MIN_BOTH_KM = 20.0
keep = worse[(worse.loc_err_km_control >= MIN_BOTH_KM) | (worse.loc_err_km_rerun >= MIN_BOTH_KM)]
print(f'{len(keep)} of {len(worse)} events kept (at least one run >= {MIN_BOTH_KM:g} km off)')
fig, ax = plt.subplots(figsize=(6.5, 4.8))
mags = info.usgs_mag.reindex(keep.index)
for run, color in COLORS.items():
    ax.scatter(mags, keep[f'loc_err_km_{run}'], s=36, color=color, alpha=0.8, edgecolor='k', linewidths=0.4, label=LABELS[run], zorder=3)
ax.vlines(mags, keep.loc_err_km_control, keep.loc_err_km_rerun, color='gray', lw=0.8, zorder=2)   # same event, Control -> ETAS
ax.set_xlabel('Magnitude')
ax.set_ylabel('Horizontal location error (km)')
ax.grid(alpha=0.3, lw=0.4)
ax.legend(loc='lower right', fontsize=10, title=f'n={len(keep)} events')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUTPUT_DIR, 'figures', f'supp_etas_worse_than_control_err_vs_mag.{ext}'), dpi=200, bbox_inches='tight')

#%%
# =============================================================================
# Case study of one outlier: the prior in use at the time, stations available and stations triggered. Quick exploration code.
# Panel 1 Control (static KDE prior, control log triggers), panel 2 ETAS (ETAS prior at the event time, sigma_and_prior log triggers).
# =============================================================================
import sys
from pathlib import Path
from priors import EtasPriorUpdater, SeismicPrior
import benchmark.config_california as config
from benchmark import runner as benchmark_runner

EVENT = 'nc73319936'
ROOT = Path(OUTPUT_DIR).parent
LOGS = ROOT / 'log_files' / 'California_Benchmark-selected'
u = pd.read_csv(os.path.join(OUTPUT_DIR, 'output', 'usgs_cache_California_Benchmark.csv'), parse_dates=['time']).set_index('anss_id').loc[EVENT]
row = ev[ev.anss_id == EVENT].set_index('run')            # the picked (alert) version of each run
print(row[['ver', 'nS', 'lat', 'lon', 'loc_err_km']])

# triggers at the picked version, from each run's log
def triggers(log_run, ver):
    path = LOGS / f'California_Benchmark_{log_run}' / 'epic' / f'CA_benchmark_{EVENT}.log'
    eid = parsing_tools.match_event(parsing_tools.read_ei(path), u.time, u.lat, u.lon, max_dt_s=30)
    t = parsing_tools.read_eit(path)
    for c in ('eventid', 'ver', 'lat', 'lon'):
        t[c] = pd.to_numeric(t[c], errors='coerce')
    return t[(t.eventid == eid) & (t.ver == ver)], t[t.eventid == eid].t.min()
trig_c, _ = triggers('control', int(row.loc['control', 'ver']))
trig_e, t0 = triggers('sigma_and_prior', int(row.loc['rerun', 'ver']))

# stations available to the event
inv = [l.split() for l in (ROOT / 'data' / 'channel_availability' / f'CA_benchmark_{EVENT}.dat').read_text().splitlines() if l and not l.startswith('#')]
inv = pd.DataFrame([(f[1], float(f[-5]), float(f[-6])) for f in inv], columns=['sta', 'lat', 'lon']).drop_duplicates('sta')

# priors: Control = raw KDE grid; ETAS = updater fed the benchmark catalog up to the first trigger
prior_c = SeismicPrior.from_tt3(Path('/home/a01738353/2024_NEHRP/priors/src/priors/data/smooth_seismicity_data/prior_seis_grid_US_Canada.tt3'))
config.ETAS_INVERSION_CONFIG['bw_sq'] = 4
ed = ROOT / 'data' / 'california' / 'etas_inversion'
inv_json = ed / f"parameters_{config.etas_output_id('benchmark')}.json"
benchmark_runner.repair_inversion_json_paths(str(inv_json))
hist_df = pd.read_csv(ed / 'input' / f"catalog_{config.etas_catalog_tag('benchmark')}.csv", index_col=0, dtype={'url': str, 'alert': str})
hist_df['time'] = pd.to_datetime(hist_df['time'], format='ISO8601', utc=True).dt.tz_convert(None)
updater = EtasPriorUpdater.from_inversion_json(json_path=str(inv_json), catalog_df=hist_df, **config.ETAS_UPDATER_CONFIG, spatial_factor=None)
ref = benchmark_runner.load_reference_catalog(ROOT / 'data' / 'california' / 'reference' / 'bEPIC_testing_catalog.txt')
t_ev = pd.Timestamp(t0, unit='s')
cs = (ref.rename(columns={'usgs_time': 'time', 'usgs_lat': 'latitude', 'usgs_lon': 'longitude', 'usgs_mag': 'magnitude'})
      .query(f"magnitude >= {config.ETAS_INVERSION_CONFIG['m_ref']} and anss_id != @EVENT"))
cs = cs[cs.time < t_ev]
updater.append_events(cs[['time', 'latitude', 'longitude', 'magnitude']])
prior_e = updater.update(t_ev)

#%%
# Replay each run with bEPIC up to its picked version and keep that version's grid output (likelihood map).
# ETAS: rerun settings (ETAS prior, sigma_s 0.35, station mask).  Control: static KDE prior, sigma_s 1.0, no mask.
import io, contextlib
from bEPIC import EPIC_locate_prelim
from benchmark.runner import make_epic_params

def load_inventory(anss_id):
    d = [l.split() for l in (ROOT / 'data' / 'channel_availability' / f'CA_benchmark_{anss_id}.dat').read_text().splitlines() if l and not l.startswith('#')]
    return (pd.DataFrame([(f[1], f[0], float(f[-5]), float(f[-6])) for f in d], columns=['station', 'network', 'longitude', 'latitude'])
            .drop_duplicates(['network', 'station']).reset_index(drop=True))

def replay(log_run, ver_pick, prior, sigma_s, inventory):
    path = LOGS / f'California_Benchmark_{log_run}' / 'epic' / f'CA_benchmark_{EVENT}.log'
    eid = parsing_tools.match_event(parsing_tools.read_ei(path), u.time, u.lat, u.lon, max_dt_s=30)
    tr = parsing_tools.read_eit(path)
    for c in ('eventid', 'ver', 'order', 'lat', 'lon'):
        tr[c] = pd.to_numeric(tr[c], errors='coerce')
    tr = tr[tr.eventid == eid]
    le = [f for f in parsing_tools._lines(path, '| INFO | L:E:') if len(f) >= 5 and f[0].lstrip('-').isdigit() and int(f[0]) == eid][0]
    event = EPIC_locate_prelim.Event(lat=float(le[3]), lon=float(le[4]), time=tr.t.min(), misfit_rms=0, misfit_ave=0, eventid=str(eid), version=0)
    params = make_epic_params(prior, True, dict(grid_size=20, grid_km=40, max_trigs=10, migrate_grid=True, migrate_grid_min_stations=1,
                              min_stations_grid_search=3, activity_threshold=0.40, resample_distant_events=False, sigma_s=sigma_s,
                              edt_sigma_s=0.02, dtt_weight=0.0, search_depths=[8.0]), station_inventory=inventory)
    for ver, tv in tr.groupby('ver'):
        if ver > ver_pick:
            break
        g = tv.sort_values('order')
        event.time = g.t.min()
        event.trigs = [EPIC_locate_prelim.TriggerManager(lon=r.lon, lat=r.lat, trigger_time=r.t, sta=r.sta, net=r.net, chan=r.chan) for r in g.itertuples()]
        with contextlib.redirect_stdout(io.StringIO()):
            t, out = EPIC_locate_prelim.E2Location_locate(params, event)
        print(f'  {log_run} ver {ver}: start ({le[3]}, {le[4]}) nTrig {len(g)} nSta {g.sta.nunique()} -> ({t.posterior_lat:.3f}, {t.posterior_lon:.3f})')
    return t, out

t_c, out_c = replay('control', int(row.loc['control', 'ver']), prior_c, 1.0, None)
t_e, out_e = replay('sigma_and_prior', int(row.loc['rerun', 'ver']), prior_e, 0.35, load_inventory(EVENT))
print(f'replayed posterior: Control ({t_c.posterior_lat:.3f}, {t_c.posterior_lon:.3f})  ETAS ({t_e.posterior_lat:.3f}, {t_e.posterior_lon:.3f})')

#%%
fig, axs = plt.subplots(2, 2, figsize=(14, 13), sharex=True, sharey=True)
axes = axs[0]
pts = [(r.lat, r.lon) for r in row.itertuples()] + [(u.lat, u.lon)]
lat0, lon0 = u.lat, u.lon
lo = [min(p[1] for p in pts) - 0.6, max(p[1] for p in pts) + 0.6]
la = [min(p[0] for p in pts) - 0.6, max(p[0] for p in pts) + 0.6]
for ax, name, run, prior, trig in zip(axes, ['Control', 'ETAS'], ['control', 'rerun'], [prior_c, prior_e], [trig_c, trig_e]):
    g = np.log10(np.clip(prior.grid, 1e-12, None))
    m = (prior.lons >= lo[0]) & (prior.lons <= lo[1]), (prior.lats >= la[0]) & (prior.lats <= la[1])
    sub = g[np.ix_(m[1], m[0])]
    im = ax.pcolormesh(prior.lons[m[0]], prior.lats[m[1]], sub, cmap='magma_r', vmin=np.nanmax(sub) - 5, shading='auto')
    fig.colorbar(im, ax=ax, label='log10 prior', shrink=0.8)
    ax.scatter(inv.lon, inv.lat, marker='^', s=25, facecolor='none', edgecolor='gray', lw=0.7, label=f'Station available (n={len(inv)})')
    tr = trig.drop_duplicates('sta')
    ax.scatter(tr.lon, tr.lat, marker='^', s=70, color='cyan', edgecolor='k', lw=0.8, label=f'Station triggered (n={len(tr)})')
    ax.scatter(u.lon, u.lat, marker='*', s=400, color='yellow', edgecolor='k', zorder=6, label='USGS location')
    r = row.loc[run]
    ax.scatter(r.lon, r.lat, marker='o', s=90, color=COLORS[run], edgecolor='k', zorder=6, label=f'{name} location ({r.loc_err_km:.0f} km off)')
    ax.set_xlim(lo); ax.set_ylim(la)
    ax.set_title(f'{name}: {EVENT}, M{u.mag}, version {int(r.ver)}', fontweight='bold')
    ax.set_xlabel('Longitude'); ax.set_xticks(np.arange(np.ceil(lo[0] * 2) / 2, lo[1], 0.5)); ax.set_xlim(lo)
    ax.legend(loc='lower left', fontsize=8)
axes[0].set_ylabel('Latitude')
# bottom row: normalised likelihood at the picked version
for ax, name, run, out, t, trig in zip(axs[1], ['Control', 'ETAS'], ['control', 'rerun'], [out_c, out_e], [t_c, t_e], [trig_c, trig_e]):
    im = ax.tricontourf(out.lon, out.lat, out.like / out.like.max(), levels=np.linspace(0, 1, 21), cmap='viridis')
    fig.colorbar(im, ax=ax, label='Likelihood / max', shrink=0.8)
    tr = trig.drop_duplicates('sta')
    ax.scatter(tr.lon, tr.lat, marker='^', s=70, color='cyan', edgecolor='k', lw=0.8, label='Station triggered')
    ax.scatter(u.lon, u.lat, marker='*', s=400, color='yellow', edgecolor='k', zorder=6, label='USGS location')
    ax.scatter(t.posterior_lon, t.posterior_lat, marker='o', s=90, color=COLORS[run], edgecolor='k', zorder=6, label=f'{name} posterior')
    ax.set_title(f'{name} likelihood (nS={int(row.loc[run, "nS"])})', fontweight='bold')
    ax.set_xlabel('Longitude')
    ax.legend(loc='lower left', fontsize=8)
axs[1, 0].set_ylabel('Latitude')
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'figures', f'supp_case_{EVENT}_prior_stations.png'), dpi=200, bbox_inches='tight')

#%%
# =============================================================================
# Case study 2: the M4.69 off Cape Mendocino (MTJ region), same code as above with a new EVENT: the prior in use at the time, stations available and stations triggered. Quick exploration code.
# Panel 1 Control (static KDE prior, control log triggers), panel 2 ETAS (ETAS prior at the event time, sigma_and_prior log triggers).
# =============================================================================
import sys
from pathlib import Path
from priors import EtasPriorUpdater, SeismicPrior
import benchmark.config_california as config
from benchmark import runner as benchmark_runner

EVENT = 'nc73541781'
ROOT = Path(OUTPUT_DIR).parent
LOGS = ROOT / 'log_files' / 'California_Benchmark-selected'
u = pd.read_csv(os.path.join(OUTPUT_DIR, 'output', 'usgs_cache_California_Benchmark.csv'), parse_dates=['time']).set_index('anss_id').loc[EVENT]
row = ev[ev.anss_id == EVENT].set_index('run')            # the picked (alert) version of each run
print(row[['ver', 'nS', 'lat', 'lon', 'loc_err_km']])

# triggers at the picked version, from each run's log
def triggers(log_run, ver):
    path = LOGS / f'California_Benchmark_{log_run}' / 'epic' / f'CA_benchmark_{EVENT}.log'
    eid = parsing_tools.match_event(parsing_tools.read_ei(path), u.time, u.lat, u.lon, max_dt_s=30)
    t = parsing_tools.read_eit(path)
    for c in ('eventid', 'ver', 'lat', 'lon'):
        t[c] = pd.to_numeric(t[c], errors='coerce')
    return t[(t.eventid == eid) & (t.ver == ver)], t[t.eventid == eid].t.min()
trig_c, _ = triggers('control', int(row.loc['control', 'ver']))
trig_e, t0 = triggers('sigma_and_prior', int(row.loc['rerun', 'ver']))

# stations available to the event
inv = [l.split() for l in (ROOT / 'data' / 'channel_availability' / f'CA_benchmark_{EVENT}.dat').read_text().splitlines() if l and not l.startswith('#')]
inv = pd.DataFrame([(f[1], float(f[-5]), float(f[-6])) for f in inv], columns=['sta', 'lat', 'lon']).drop_duplicates('sta')

# priors: Control = raw KDE grid; ETAS = updater fed the benchmark catalog up to the first trigger
prior_c = SeismicPrior.from_tt3(Path('/home/a01738353/2024_NEHRP/priors/src/priors/data/smooth_seismicity_data/prior_seis_grid_US_Canada.tt3'))
config.ETAS_INVERSION_CONFIG['bw_sq'] = 4
ed = ROOT / 'data' / 'california' / 'etas_inversion'
inv_json = ed / f"parameters_{config.etas_output_id('benchmark')}.json"
benchmark_runner.repair_inversion_json_paths(str(inv_json))
hist_df = pd.read_csv(ed / 'input' / f"catalog_{config.etas_catalog_tag('benchmark')}.csv", index_col=0, dtype={'url': str, 'alert': str})
hist_df['time'] = pd.to_datetime(hist_df['time'], format='ISO8601', utc=True).dt.tz_convert(None)
updater = EtasPriorUpdater.from_inversion_json(json_path=str(inv_json), catalog_df=hist_df, **config.ETAS_UPDATER_CONFIG, spatial_factor=None)
ref = benchmark_runner.load_reference_catalog(ROOT / 'data' / 'california' / 'reference' / 'bEPIC_testing_catalog.txt')
t_ev = pd.Timestamp(t0, unit='s')
cs = (ref.rename(columns={'usgs_time': 'time', 'usgs_lat': 'latitude', 'usgs_lon': 'longitude', 'usgs_mag': 'magnitude'})
      .query(f"magnitude >= {config.ETAS_INVERSION_CONFIG['m_ref']} and anss_id != @EVENT"))
cs = cs[cs.time < t_ev]
updater.append_events(cs[['time', 'latitude', 'longitude', 'magnitude']])
prior_e = updater.update(t_ev)

#%%
# Replay each run with bEPIC up to its picked version and keep that version's grid output (likelihood map).
# ETAS: rerun settings (ETAS prior, sigma_s 0.35, station mask).  Control: static KDE prior, sigma_s 1.0, no mask.
import io, contextlib
from bEPIC import EPIC_locate_prelim
from benchmark.runner import make_epic_params

def load_inventory(anss_id):
    d = [l.split() for l in (ROOT / 'data' / 'channel_availability' / f'CA_benchmark_{anss_id}.dat').read_text().splitlines() if l and not l.startswith('#')]
    return (pd.DataFrame([(f[1], f[0], float(f[-5]), float(f[-6])) for f in d], columns=['station', 'network', 'longitude', 'latitude'])
            .drop_duplicates(['network', 'station']).reset_index(drop=True))

def replay(log_run, ver_pick, prior, sigma_s, inventory):
    path = LOGS / f'California_Benchmark_{log_run}' / 'epic' / f'CA_benchmark_{EVENT}.log'
    eid = parsing_tools.match_event(parsing_tools.read_ei(path), u.time, u.lat, u.lon, max_dt_s=30)
    tr = parsing_tools.read_eit(path)
    for c in ('eventid', 'ver', 'order', 'lat', 'lon'):
        tr[c] = pd.to_numeric(tr[c], errors='coerce')
    tr = tr[tr.eventid == eid]
    le = [f for f in parsing_tools._lines(path, '| INFO | L:E:') if len(f) >= 5 and f[0].lstrip('-').isdigit() and int(f[0]) == eid][0]
    event = EPIC_locate_prelim.Event(lat=float(le[3]), lon=float(le[4]), time=tr.t.min(), misfit_rms=0, misfit_ave=0, eventid=str(eid), version=0)
    params = make_epic_params(prior, True, dict(grid_size=50, grid_km=100, max_trigs=10, migrate_grid=True, migrate_grid_min_stations=1,
                              min_stations_grid_search=3, activity_threshold=0.40, resample_distant_events=False, sigma_s=sigma_s,
                              edt_sigma_s=0.02, dtt_weight=0.0, search_depths=[8.0]), station_inventory=inventory)
    for ver, tv in tr.groupby('ver'):
        if ver > ver_pick:
            break
        g = tv.sort_values('order')
        event.time = g.t.min()
        event.trigs = [EPIC_locate_prelim.TriggerManager(lon=r.lon, lat=r.lat, trigger_time=r.t, sta=r.sta, net=r.net, chan=r.chan) for r in g.itertuples()]
        with contextlib.redirect_stdout(io.StringIO()):
            t, out = EPIC_locate_prelim.E2Location_locate(params, event)
        print(f'  {log_run} ver {ver}: start ({le[3]}, {le[4]}) nTrig {len(g)} nSta {g.sta.nunique()} -> ({t.posterior_lat:.3f}, {t.posterior_lon:.3f})')
    return t, out

t_c, out_c = replay('control', int(row.loc['control', 'ver']), prior_c, 1.0, None)
t_e, out_e = replay('sigma_and_prior', int(row.loc['rerun', 'ver']), prior_e, 0.35, load_inventory(EVENT))
print(f'replayed posterior: Control ({t_c.posterior_lat:.3f}, {t_c.posterior_lon:.3f})  ETAS ({t_e.posterior_lat:.3f}, {t_e.posterior_lon:.3f})')

#%%
fig, axs = plt.subplots(2, 2, figsize=(14, 13), sharex=True, sharey=True)
axes = axs[0]
pts = [(r.lat, r.lon) for r in row.itertuples()] + [(u.lat, u.lon)]
lat0, lon0 = u.lat, u.lon
lo = [min(p[1] for p in pts) - 1.5, max(p[1] for p in pts) + 1.5]
la = [min(p[0] for p in pts) - 1.5, max(p[0] for p in pts) + 1.5]
for ax, name, run, prior, trig in zip(axes, ['Control', 'ETAS'], ['control', 'rerun'], [prior_c, prior_e], [trig_c, trig_e]):
    g = np.log10(np.clip(prior.grid, 1e-12, None))
    m = (prior.lons >= lo[0]) & (prior.lons <= lo[1]), (prior.lats >= la[0]) & (prior.lats <= la[1])
    sub = g[np.ix_(m[1], m[0])]
    im = ax.pcolormesh(prior.lons[m[0]], prior.lats[m[1]], sub, cmap='magma_r', vmin=np.nanmax(sub) - 5, shading='auto')
    fig.colorbar(im, ax=ax, label='log10 prior', shrink=0.8)
    ax.scatter(inv.lon, inv.lat, marker='^', s=25, facecolor='none', edgecolor='gray', lw=0.7, label=f'Station available (n={len(inv)})')
    tr = trig.drop_duplicates('sta')
    ax.scatter(tr.lon, tr.lat, marker='^', s=70, color='cyan', edgecolor='k', lw=0.8, label=f'Station triggered (n={len(tr)})')
    ax.scatter(u.lon, u.lat, marker='*', s=400, color='yellow', edgecolor='k', zorder=6, label='USGS location')
    r = row.loc[run]
    ax.scatter(r.lon, r.lat, marker='o', s=90, color=COLORS[run], edgecolor='k', zorder=6, label=f'{name} location ({r.loc_err_km:.0f} km off)')
    ax.set_xlim(lo); ax.set_ylim(la)
    ax.set_title(f'{name}: {EVENT}, M{u.mag}, version {int(r.ver)}', fontweight='bold')
    ax.set_xlabel('Longitude'); ax.set_xticks(np.arange(np.ceil(lo[0] * 2) / 2, lo[1], 0.5)); ax.set_xlim(lo)
    ax.legend(loc='lower left', fontsize=8)
axes[0].set_ylabel('Latitude')
# bottom row: normalised likelihood at the picked version
for ax, name, run, out, t, trig in zip(axs[1], ['Control', 'ETAS'], ['control', 'rerun'], [out_c, out_e], [t_c, t_e], [trig_c, trig_e]):
    im = ax.tricontourf(out.lon, out.lat, out.like / out.like.max(), levels=np.linspace(0, 1, 21), cmap='viridis')
    fig.colorbar(im, ax=ax, label='Likelihood / max', shrink=0.8)
    tr = trig.drop_duplicates('sta')
    ax.scatter(tr.lon, tr.lat, marker='^', s=70, color='cyan', edgecolor='k', lw=0.8, label='Station triggered')
    ax.scatter(u.lon, u.lat, marker='*', s=400, color='yellow', edgecolor='k', zorder=6, label='USGS location')
    ax.scatter(t.posterior_lon, t.posterior_lat, marker='o', s=90, color=COLORS[run], edgecolor='k', zorder=6, label=f'{name} posterior')
    ax.set_title(f'{name} likelihood (nS={int(row.loc[run, "nS"])})', fontweight='bold')
    ax.set_xlabel('Longitude')
    ax.legend(loc='lower left', fontsize=8)
axs[1, 0].set_ylabel('Latitude')
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'figures', f'supp_case_{EVENT}_prior_stations.png'), dpi=200, bbox_inches='tight')
