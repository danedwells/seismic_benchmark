"""
grid_resolution_surfaces.py -- the posterior surface behind the grid-resolution flips of the MTJ replays (2026-12-17).

Context: rerun_ALL.py at GridKm 50 and GridSize 25 / 50 / 100 (2 / 1 / 0.5 km spacing) moved some events more than 5 km between the 2 km and the 0.5 km grid.  This draws the
posterior surface of the last search of such an event, for the EPIC run (no prior, sigma_s 1.0: posterior = likelihood) or the ETAS run (dynamic ETAS prior + station activity
mask, sigma_s 0.22, same set-up as rerun_ALL.py RUN=rerun).
  EPIC:  nc75096071 (M3.6, 2 km grid 9 km from USGS, 1 and 0.5 km grids 62 km), nc75099986 (M3.6, 2 km 46 km, 1 and 0.5 km 22 km)
  ETAS:  nc75097611 (M3.7, alert version: 2 km 16 km, 1 and 0.5 km 5 km), nc75102586 version 0 (2 km 4 km, finer 27 km), nc75098631 version 7 (2 km 16 km, finer 2 km)

For each event the replay is the one of rerun_ALL.py (rules 4-8), run per grid up to the alert version (first version with >= 4 stations) or up to the version given as id@ver;
the full surface of the LAST search that produced that version's location is kept.  Panels:
  As run     the surface each replay actually searched: its own grid centre (the grid re-centres on every solution), 2 / 1 / 0.5 km spacing.
  Same box   that same search (same triggers) re-evaluated on ONE grid centre (the 2 km replay's) at 2 / 1 / 0.5 / 0.25 km: only the spacing changes.
             If the best node moves here, the spacing alone decides it; if not, the flip in the as-run row comes from the different grid centres.
  Wide box   (EPIC) the same search on a +-100 km box centred on the USGS location (1 km spacing): is the surface closed inside the migrated box at all?
  Prior      (ETAS) the ETAS prior alone on the same box, at 0.25 km: its cells (0.05 deg) and spikes against the node spacing.
  Profile    the highest value over north at every east position (the ridge crest), same-box grids and wide box (and the prior), with the edges of the as-run box.

Run:  [RUN=epic|rerun] [EVENTS=nc75096071,nc75102586@0] python grid_resolution_surfaces.py        (python = myeq3.12)
Output: figures/grid_resolution_<anss_id>.png (EPIC) or grid_resolution_etas_<anss_id>[_v<ver>].png, and a table of the highest local maxima of every surface on the terminal.
"""
#%%
import io
import os
import sys
import contextlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.ndimage import maximum_filter, label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import parsing_tools
from benchmark.runner import make_epic_params
from benchmark.metrics import _haversine_km
from bEPIC import EPIC_locate_prelim
from priors import SeismicPrior

RUN = os.environ.get('RUN', 'epic')                          # 'epic' | 'rerun' (= ETAS)
if RUN not in ('epic', 'rerun'):
    raise SystemExit('set RUN=epic or RUN=rerun')
USE_PRIOR = RUN == 'rerun'
DEFAULT_EVENTS = 'nc75096071,nc75099986' if RUN == 'epic' else 'nc75097611,nc75102586@0,nc75098631@7'
EVENTS = [(e.split('@')[0], int(e.split('@')[1]) if '@' in e else None) for e in os.environ.get('EVENTS', DEFAULT_EVENTS).split(',')]      # (anss_id, version or None = alert)
SEQUENCE, GRID_KM = 'MTJ', 50
AS_RUN = [25, 50, 100]                          # GridSize of the replays: 2, 1, 0.5 km
WIDE = (100, 100)                               # (GridSize, GridKm) of the wide box: +-100 km, 1 km spacing
SAME_BOX = [25, 50, 100, 200]                   # GridSize of the re-evaluations: 2, 1, 0.5, 0.25 km (0.25 = reference)
SIGMA_S, EDT_SIGMA_S = (0.22 if USE_PRIOR else 1.0), 0.02
MIN_STATIONS_GRID_SEARCH, MAX_TRIGS, ALERT_MIN_STATIONS = 3, 10, 4
OUT = Path(__file__).resolve().parent / 'output'
FIG = Path(__file__).resolve().parent / 'figures'
CTX = dict(prior=SeismicPrior.from_tt3('/home/a01738353/2024_NEHRP/priors/src/priors/data/smooth_seismicity_data/prior_seis_grid_US_Canada.tt3'),   # EPIC: loaded, not used
           inventory=None)                       # ETAS: set per event to that event's ETAS prior and the station mask inventory

#%% Logs, USGS solution, triggers
run_dir = ROOT / 'log_files' / f'{SEQUENCE}-selected' / f'{SEQUENCE}_{"EPIC_50_25_grid" if RUN == "epic" else "sigma_and_prior"}'
run_dir = run_dir / 'epic' if (run_dir / 'epic').is_dir() else run_dir
usgs = pd.read_csv(OUT / f'usgs_cache_{SEQUENCE}.csv', parse_dates=['time']).set_index('anss_id')

def load_event(anss_id):
    u = usgs.loc[anss_id]
    path = run_dir / f'{anss_id}.log'
    eid = parsing_tools.match_event(parsing_tools.read_ei(path), u.time, u.lat, u.lon, max_dt_s=30)
    tr = parsing_tools.read_eit(path)
    for c in ('eventid', 'ver', 'order', 'lat', 'lon', 'log_pd', 'updm', 'buftime'):
        tr[c] = pd.to_numeric(tr[c], errors='coerce')
    tr = tr[tr.eventid == eid]
    le = parsing_tools.read_le(path)
    le = le[le.eventid == eid]
    return u, eid, tr, le, parsing_tools.cluster_labels(path), parsing_tools.dropped_triggers(path)

def search(lat0, lon0, g, grid_size, grid_km=GRID_KM):   # one bEPIC search on triggers g, grid centred on (lat0, lon0); returns the SearchOut, the grid table and the event
    ev = EPIC_locate_prelim.Event(lat=lat0, lon=lon0, time=g.t.min(), misfit_rms=0, misfit_ave=0, eventid='x', version=0)
    ev.trigs = [EPIC_locate_prelim.TriggerManager(lon=r.lon, lat=r.lat, trigger_time=r.t, sta=r.sta, net=r.net, chan=r.chan) for r in g.itertuples()]
    params = make_epic_params(CTX['prior'], USE_PRIOR, dict(grid_size=grid_size, grid_km=grid_km, max_trigs=MAX_TRIGS, migrate_grid=True, migrate_grid_min_stations=1,
                              min_stations_grid_search=MIN_STATIONS_GRID_SEARCH, activity_threshold=0.40, resample_distant_events=False, sigma_s=SIGMA_S,
                              edt_sigma_s=EDT_SIGMA_S, dtt_weight=0.0, search_depths=[8.0]), station_inventory=CTX['inventory'])
    with contextlib.redirect_stdout(io.StringIO()):
        t, df = EPIC_locate_prelim.E2Location_locate(params, ev)
    return t, df, ev

def replay(anss_id, grid_size, stop_ver):           # rerun_ALL.py loop up to the alert version (stop_ver None) or to version stop_ver; returns the last search before it ends
    u, eid, trig, le, lab, drops = load_event(anss_id)
    event_lat, event_lon = le.lat0.iloc[0], le.lon0.iloc[0]
    last = None
    for ver, tv in trig.groupby('ver'):
        g = tv.sort_values('order').reset_index(drop=True)
        capped = False
        for sr in le[le.ver == ver].itertuples():
            if sr.s != 3:                           # rule 6
                event_lat, event_lon = sr.lat0, sr.lon0
            gs = parsing_tools.drop_tterr999(g.iloc[:sr.nT], drops.get((eid, ver, sr.nT)))      # rules 4, 8
            gs = parsing_tools.cluster_rule(gs, lab, sr.s)                                      # rule 7
            lat0, lon0 = event_lat, event_lon
            t, df, ev = search(lat0, lon0, gs, grid_size)
            event_lat, event_lon = ev.lat, ev.lon   # the migrated centre, as in rerun_ALL.py
            last = dict(ver=ver, lat0=lat0, lon0=lon0, gs=gs, t=t, df=df, nT=sr.nT)
            if sr.nT >= MAX_TRIGS:
                capped = True
                break
        if capped:
            g = g.iloc[:MAX_TRIGS]
        n_sta = g[['net', 'sta']].drop_duplicates().shape[0]
        if (n_sta >= ALERT_MIN_STATIONS) if stop_ver is None else (ver == stop_ver):
            return last, ver, u
    raise RuntimeError(f'{anss_id}: version {stop_ver} / {ALERT_MIN_STATIONS} stations never reached')

#%% ETAS: updater with the catalog, station mask inventory (as in rerun_ALL.py RUN=rerun)
if USE_PRIOR:
    from priors import EtasPriorUpdater
    from benchmark import runner as benchmark_runner
    from benchmark.usgs import download_case_study_catalog
    import benchmark.config_california as config
    config.ETAS_INVERSION_CONFIG['bw_sq'] = 4
    CASE = 'MTJ_2024_M7'
    cs_data = ROOT / 'data' / 'california' / 'case_studies' / CASE
    inv_json = cs_data / 'etas_inversion' / f"parameters_{config.etas_output_id(CASE)}.json"
    benchmark_runner.repair_inversion_json_paths(str(inv_json))
    hist_df = pd.read_csv(cs_data / 'etas_inversion' / 'input' / f"catalog_{config.etas_catalog_tag(CASE)}.csv", index_col=0, dtype={'url': str, 'alert': str})
    hist_df['time'] = pd.to_datetime(hist_df['time'], format='ISO8601', utc=True).dt.tz_convert(None)
    updater = EtasPriorUpdater.from_inversion_json(json_path=str(inv_json), catalog_df=hist_df, **config.ETAS_UPDATER_CONFIG, spatial_factor=None)
    cat = download_case_study_catalog(config.CASE_STUDIES[CASE], cache_dir=str(cs_data), REDOWNLOAD=False)
    cs = (cat[['id', 'time', 'latitude', 'longitude', 'mag']].rename(columns={'mag': 'magnitude'})
          .assign(time=lambda d: pd.to_datetime(d['time']).dt.tz_localize(None))
          .query(f"magnitude >= {config.ETAS_INVERSION_CONFIG['m_ref']}").sort_values('time'))
    added = set()
    d = [l.split() for l in (ROOT / 'data' / 'channel_availability' / f'{SEQUENCE}_channels.dat').read_text().splitlines() if l and not l.startswith('#')]
    INVENTORY = pd.DataFrame([(f[1], f[0], float(f[-5]), float(f[-6])) for f in d], columns=['station', 'network', 'longitude', 'latitude']        # blank location code: count from the end
                             ).drop_duplicates(['network', 'station']).reset_index(drop=True)

#%% Replays + same-box re-evaluations
def km_xy(lat, lon, u):                             # km east / north of the USGS location
    return (np.asarray(lon) - u.lon) * 111.19 * np.cos(np.radians(u.lat)), (np.asarray(lat) - u.lat) * 111.19

def surface(df, u, col='post'):                     # a grid column as a (n, n) array normalised to its maximum, with km coordinates
    n = int(round(np.sqrt(len(df))))
    X, Y = km_xy(df.lat.values, df.lon.values, u)
    Z = df[col].values.reshape(n, n)
    return X.reshape(n, n), Y.reshape(n, n), Z / Z.max()

def maxima(Z, k=3):                                 # the k highest local maxima (3 x 3 neighbourhood): (iy, ix)
    pk = (Z == maximum_filter(Z, size=3)) & (Z > 0)
    iy, ix = np.nonzero(pk)
    o = np.argsort(-Z[iy, ix])[:k]
    return iy[o], ix[o]

results = {}
for anss_id, sv in sorted(EVENTS, key=lambda e: load_event(e[0])[2].t.min()):       # oldest first (the ETAS prior only sees earlier events)
    if USE_PRIOR:
        t_ev = pd.Timestamp(load_event(anss_id)[2].t.min(), unit='s')
        new = cs[(cs.time < t_ev) & (cs.id != anss_id) & ~cs.id.isin(added)]
        if len(new):
            updater.append_events(new[['time', 'latitude', 'longitude', 'magnitude']])
            added.update(new.id)
        CTX['prior'], CTX['inventory'] = updater.update(t_ev), INVENTORY
    runs = {gs_: replay(anss_id, gs_, sv) for gs_ in AS_RUN}
    u = runs[AS_RUN[0]][2]
    ref = runs[AS_RUN[0]][0]                        # the 2 km replay's last search: triggers and centre of the "same box" row
    box = {gs_: search(ref['lat0'], ref['lon0'], ref['gs'], gs_)[:2] for gs_ in SAME_BOX}
    wide = search(u.lat, u.lon, ref['gs'], *WIDE)[:2]
    results[(anss_id, sv)] = (u, runs, ref, box, wide, CTX['prior'])

#%% Table of local maxima
def describe(label, df, t, u):
    X, Y, Z = surface(df, u)
    iy, ix = maxima(Z, 4 if USE_PRIOR else 3)
    err = float(_haversine_km(u.lat, u.lon, t.posterior_lat, t.posterior_lon))
    by, bx = np.unravel_index(np.argmax(Z), Z.shape)
    edge = by in (0, Z.shape[0] - 1) or bx in (0, Z.shape[1] - 1)                     # highest node on the edge of the search box
    flat = Z >= 0.99                                                                   # nodes within 1 % of the peak: how far the surface is flat
    span = max(np.ptp(X[flat]), np.ptp(Y[flat]))
    inside = X.min() <= 0 <= X.max() and Y.min() <= 0 <= Y.max()                       # USGS location inside the box?
    zu = Z.flat[np.argmin(X ** 2 + Y ** 2)] if inside else np.nan
    peaks = '  '.join(f'{Z[a, b]:.3f}@({X[a, b]:+.0f},{Y[a, b]:+.0f})' for a, b in zip(iy, ix))
    k = df.post.values.argmax()
    parts = (f'; at the MAP: likelihood {df.like.values[k] / df.like.max():.2f} x prior {df.prior.values[k] / df.prior.max():.2f} of their maxima' if USE_PRIOR else '')
    print(f'  {label:<18} MAP {err:5.1f} km from USGS{" (ON BOX EDGE)" if edge else ""}; nodes >= 0.99 of peak span {span:.0f} km; '
          f'USGS node height {"outside box" if not inside else f"{zu:.3f}"}; local maxima {peaks}{parts}')

for (anss_id, sv), (u, runs, ref, box, wide, prior) in results.items():
    print(f'\n{anss_id}  M{u.mag}  {"alert version" if sv is None else "version"} {runs[AS_RUN[0]][1]}, last search nT = {ref["nT"]} (version {ref["ver"]}), stations: '
          f'{sorted(set(ref["gs"].net + "." + ref["gs"].sta))}')
    if USE_PRIOR:
        pz = box[SAME_BOX[-1]][1].prior.values
        print(f'  ETAS prior: cells {np.diff(prior.lats).mean():.3f} x {np.diff(prior.lons).mean():.3f} deg = {np.diff(prior.lats).mean() * 111.19:.1f} x '
              f'{np.diff(prior.lons).mean() * 111.19 * np.cos(np.radians(u.lat)):.1f} km (searched by nearest cell); in the box: max / median = {pz.max() / np.median(pz):.1f}, '
              f'{(pz >= 0.5 * pz.max()).mean() * 100:.1f} % of the nodes within a factor 2 of the max')
        X, Y, L = surface(box[SAME_BOX[-1]][1], u, 'like')                     # width of the likelihood hill under the 0.25 km MAP, at half its height there
        k = int(box[SAME_BOX[-1]][1].post.values.argmax())
        reg = label(L >= 0.5 * L.flat[k])[0]
        reg = reg == reg.flat[k]
        print(f'  likelihood hill under the 0.25 km MAP, at half its height there: {np.ptp(X[reg]) + 0.25:.1f} km east-west x {np.ptp(Y[reg]) + 0.25:.1f} km north-south '
              f'(node spacings 2 / 1 / 0.5 km)')
    for gs_, (last, ver, _) in runs.items():
        describe(f'as run {GRID_KM / gs_:g} km', last['df'], last['t'], u)
        row = pd.read_csv(OUT / f'rerun_ALL_{SEQUENCE}_{RUN}_g{gs_}_{GRID_KM}.csv').query('anss_id == @anss_id and ver == @ver').iloc[0]      # check against the sweep's own output
        d = float(_haversine_km(row.lat, row.lon, last['t'].posterior_lat, last['t'].posterior_lon))
        print(f'  {"":<22} replay vs rerun_ALL csv at that version: {d:.3f} km apart' + ('' if d < 0.01 else '   <-- MISMATCH'))
    for gs_, (t, df) in box.items():
        describe(f'same box {GRID_KM / gs_:g} km', df, t, u)
    describe(f'wide box {WIDE[1] / WIDE[0]:g} km', wide[1], wide[0], u)

#%% Figure
BLUE = LinearSegmentedColormap.from_list('blue', ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])      # palette.md sequential blue, step 100 -> 700
INK, INK2, ORANGE, GOLD = '#191919', '#666666', '#f47230', '#f2a600'

def panel(ax, df, t, u, gs, title, xlim, ylim, col='post', rings=True, sub=None):
    X, Y, Z = surface(df, u, col)
    ax.pcolormesh(X, Y, Z, cmap=BLUE, vmin=0, vmax=1, shading='nearest', rasterized=True)
    ax.contour(X, Y, Z, levels=[0.5, 0.9], colors='white', linewidths=0.6, alpha=0.8)
    iy, ix = maxima(Z)
    if rings and len(iy) > 1:                       # second-highest local maximum: the competing mode
        ax.plot(X[iy[1], ix[1]], Y[iy[1], ix[1]], 'o', mfc='none', mec=ORANGE, mew=1.6, ms=11, zorder=4)
    mx, my = km_xy(t.posterior_lat, t.posterior_lon, u)
    ax.plot(mx, my, 'o', mfc=ORANGE, mec='white', mew=1, ms=9, zorder=5)
    sx, sy = km_xy(gs.lat.values, gs.lon.values, u)
    ax.plot(sx, sy, '^', color=INK, mec='white', mew=0.8, ms=8, zorder=3)
    ax.plot(0, 0, '*', color=GOLD, mec=INK, mew=0.8, ms=17, zorder=6)
    err = float(_haversine_km(u.lat, u.lon, t.posterior_lat, t.posterior_lon))
    ax.set_title(f'{title}\n{f"{err:.1f} km" if sub is None else sub}', fontsize=11, color=INK)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=8, colors=INK2)
    for s_ in ax.spines.values():
        s_.set_color('#c2c2c2')

STEP = {25: '#84b9f3', 50: '#338ced', 100: '#1b64be', 200: '#0e3d7e'}                       # blue ramp steps 250 / 400 / 550 / 700: ordered by spacing, coarse light -> fine dark

def crest(ax, box, wide, u):                        # highest value over north at every east position, one line per spacing (same box), the wide box and (ETAS) the prior alone
    for gs_ in SAME_BOX:
        X, Y, Z = surface(box[gs_][1], u)
        c = Z.max(axis=0)
        ax.plot(X[0], c, color=STEP[gs_], lw=1.6, label=f'Same box, {GRID_KM / gs_:g} km')
        ax.plot(X[0][c.argmax()], c.max(), 'o', mfc=STEP[gs_], mec=ORANGE, mew=1.8, ms=8, zorder=5)   # the highest node of that grid
        if gs_ == SAME_BOX[0]:
            ax.axvline(X.min(), color=INK2, ls=':', lw=1.2, label='Edges of the as-run box')
            ax.axvline(X.max(), color=INK2, ls=':', lw=1.2)
    X, Y, Z = surface(wide[1], u)
    c = Z.max(axis=0)
    ax.plot(X[0], c, color=INK, lw=1.2, ls='--', label=f'Wide box, {WIDE[1] / WIDE[0]:g} km')
    ax.plot(X[0][c.argmax()], c.max(), 'D', mfc=INK, mec=ORANGE, mew=1.8, ms=7, zorder=5)
    if USE_PRIOR:
        X, Y, Z = surface(box[SAME_BOX[-1]][1], u, 'prior')
        ax.plot(X[0], Z.max(axis=0), color='#9c9c9c', lw=1.0, label='Prior alone, 0.25 km')
    ax.axvline(0, color=GOLD, lw=2.5, label='USGS location (true)')
    ax.set_xlabel('East of the USGS location (km)', fontsize=9, color=INK2)
    ax.set_ylabel('Value at the ridge crest,\nrelative to peak', fontsize=9, color=INK2)
    ax.set_title('Ridge crest: highest posterior value over north at each east position (orange rings: highest node of each grid)', fontsize=10, color=INK)
    ax.set_ylim(*((0.0, 1.17) if USE_PRIOR else (0.85, 1.04)))
    ax.set_xlim(-103, 106)
    ax.grid(color='#e7e7e7', lw=0.8)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.legend(fontsize=9, frameon=False, loc='upper center', ncol=8 if USE_PRIOR else 7, handlelength=1.6, columnspacing=1.0)
    for s_ in ax.spines.values():
        s_.set_color('#c2c2c2')

FIG.mkdir(exist_ok=True)
for (anss_id, sv), (u, runs, ref, box, wide, prior) in results.items():
    xs, ys = [0.0], [0.0]                           # limits common to the as-run and same-box panels
    if USE_PRIOR:                                   # ETAS: the posterior is a few blocks, so zoom on its support (nodes >= 0.02 of the peak) and the solutions; stations fall outside the view
        X, Y, Z = surface(box[SAME_BOX[-1]][1], u)
        xs += list(X[Z >= 0.02])
        ys += list(Y[Z >= 0.02])
        for last, _, _ in runs.values():
            a, b = km_xy(last['t'].posterior_lat, last['t'].posterior_lon, u)
            xs.append(float(a))
            ys.append(float(b))
        pad = 6
    else:                                           # EPIC: every grid, every station, the USGS location
        for last, _, _ in runs.values():
            X, Y, _ = surface(last['df'], u)
            xs += [X.min(), X.max()]
            ys += [Y.min(), Y.max()]
        sx, sy = km_xy(ref['gs'].lat.values, ref['gs'].lon.values, u)
        xs += list(sx)
        ys += list(sy)
        pad = 4
    xlim, ylim = (min(xs) - pad, max(xs) + pad), (min(ys) - pad, max(ys) + pad)
    if USE_PRIOR and np.ptp(ylim) < 0.5 * np.ptp(xlim):         # keep the zoomed maps from becoming thin strips
        mid_y = np.mean(ylim)
        ylim = (mid_y - 0.25 * np.ptp(xlim), mid_y + 0.25 * np.ptp(xlim))
    map_h = 0.9 + 4.1 * np.ptp(ylim) / np.ptp(xlim)              # inches per map row: title and labels + a 4.1 in wide panel at the window's aspect
    fig = plt.figure(figsize=(17, 2 * map_h + 3.6), constrained_layout=True)
    grid = fig.add_gridspec(3, 4, height_ratios=[map_h, map_h, 2.9])
    top = [fig.add_subplot(grid[0, j]) for j in range(4)]
    mid = [fig.add_subplot(grid[1, j]) for j in range(4)]
    for j, gs_ in enumerate(AS_RUN):
        last = runs[gs_][0]
        panel(top[j], last['df'], last['t'], u, last['gs'], f'As run, {GRID_KM / gs_:g} km spacing', xlim, ylim)
    if USE_PRIOR:
        tb, dfb = box[SAME_BOX[-1]]
        dy, dx = np.diff(prior.lats).mean() * 111.19, np.diff(prior.lons).mean() * 111.19 * np.cos(np.radians(u.lat))
        panel(top[3], dfb, tb, u, ref['gs'], 'ETAS prior alone, same box', xlim, ylim, col='prior', rings=False, sub=f'cells {dy:.1f} x {dx:.1f} km')
    else:
        panel(top[3], wide[1], wide[0], u, ref['gs'], f'Wide box, \u00b1{WIDE[1]} km around USGS, {WIDE[1] / WIDE[0]:g} km', (-106, 106), (-106, 106))
    for j, gs_ in enumerate(SAME_BOX):
        t, df = box[gs_]
        panel(mid[j], df, t, u, ref['gs'], f'Same box, {GRID_KM / gs_:g} km spacing' + (' (reference)' if gs_ == SAME_BOX[-1] else ''), xlim, ylim)
    crest(fig.add_subplot(grid[2, :]), box, wide, u)
    for ax in mid:
        ax.set_xlabel('East (km)', fontsize=9, color=INK2)
    for ax in (top[0], mid[0]):
        ax.set_ylabel('North (km)', fontsize=9, color=INK2)
    fig.legend(handles=[
        Line2D([], [], marker='s', ls='', mfc='#338ced', mec='none', ms=11, label='Posterior relative to its maximum (white contours: 0.5, 0.9)'),
        Line2D([], [], marker='o', ls='', mfc=ORANGE, mec='white', ms=9, label='Highest node (the location)'),
        Line2D([], [], marker='o', ls='', mfc='none', mec=ORANGE, mew=1.6, ms=11, label='Second-highest local maximum'),
        *([] if USE_PRIOR else [Line2D([], [], marker='^', ls='', color=INK, ms=8, label='Triggered stations of this search')]),
        Line2D([], [], marker='*', ls='', mfc=GOLD, mec=INK, ms=16, label='USGS location (true)')],
        loc='outside lower center', ncol=5, frameon=False, fontsize=10)
    run_label = 'EPIC run (no prior)' if RUN == 'epic' else 'ETAS run (ETAS prior, station mask)'
    fig.suptitle(f'{anss_id}, M{u.mag}, {run_label}, {"alert version" if sv is None else f"version {sv}"}: posterior surface of the last search.\n'
                 'Maps: km east / north of the USGS location' + ('' if not USE_PRIOR else ' (zoomed on the posterior; stations are ~55 km east, out of view)')
                 + '; number under each title: distance of the highest node to USGS', fontsize=11, color=INK)
    path = FIG / f'grid_resolution_{"" if RUN == "epic" else "etas_"}{anss_id}{"" if sv is None else f"_v{sv}"}.png'
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print('Saved', path)
