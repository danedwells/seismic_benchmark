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
LOG_PREFIX = {'California_Benchmark': 'CA_benchmark_', 'Testsuite': '', 'MTJ': '', 'Ridgecrest': ''}[SEQUENCE]   # log files are <prefix><anss_id>.log
RUNS = {'epic': 'gray', 'control': 'blue', 'rerun': 'red'}          # plotted, in draw order
LABELS = {'epic': 'EPIC', 'control': 'Control', 'rerun': 'ETAS'}   # names shown on the paper figure
LOG_RUNS = {'epic': {'California_Benchmark': 'EPIC', 'Testsuite': 'EPIC', 'MTJ': 'EPIC_50_25_grid', 'Ridgecrest': 'EPIC_50_25_grid'}[SEQUENCE], 'control': 'control', 'sigma_only': 'sigma_only', 'sigma_and_prior': 'sigma_and_prior'}   # run -> log folder suffix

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

# GEt the RERUN of station masking from bEPIC w/sigma and ETAS prior
# bEPIC re-run: every version too (run_station_masking.py)
rerun_csv = Path(__file__).resolve().parent / 'output' / f'{SEQUENCE}_station_masking.csv'
if rerun_csv.exists():
    all_versions['rerun'] = pd.read_csv(rerun_csv)
else:
    warnings.warn(f'ETAS: {rerun_csv.name} not found; plotting a placeholder')
    all_versions['rerun'] = pd.DataFrame(columns=all_versions['control'].columns)

# The version plotted for each event in the logs: the first with nS >= N_TRIGS (alerted or not)
results_log = {which: parsing_tools.pick_version(all_versions[which], N_TRIGS, False) for which in RUNS}

#%% nS experiment: relocate every run with EXACTLY N_TRIGS stations
# If the log jumps from e.g. 3 to 6 stations, keep the stations of the previous version and add the first (MODE='first') or
# random (MODE='random') of the new ones until there are N_TRIGS.  Both the all-stations replay and the reduced replay are saved.
# Run one run per process:  RUN=epic|control|rerun MODE=first|random python nS_test.py   (no RUN: collect the csvs, table, figure)
import io, copy, contextlib
from bEPIC import EPIC_locate_prelim
from benchmark.runner import make_epic_params
from benchmark.metrics import _haversine_km

MODE = os.environ.get('MODE', 'first')
RUN = os.environ.get('RUN')
LIMIT = int(os.environ.get('LIMIT', 0))                 # test with a few events only
OUT = Path(__file__).resolve().parent / 'output'
# per run: log folder, sigma_s, grid_size/grid_km, prior, station mask.  epic = no prior, control = KDE, rerun = ETAS (rerun_ETAS_from_logs script)
SIGMA_ETAS = 0.35 if SEQUENCE == 'California_Benchmark' else 0.22      # as in rerun_ETAS_from_logs_station_masking.py (case studies 0.22)
CASE = {'MTJ': 'MTJ_2024_M7', 'Ridgecrest': 'Ridgecrest'}.get(SEQUENCE)   # case-study key (None for California)
PFX = 'nS_test' if SEQUENCE == 'California_Benchmark' else f'nS_test_{SEQUENCE}'   # output file prefix
SET = {'epic':    dict(log='epic',            sigma=1.0,  gs=25, gk=50),
       'control': dict(log='control',         sigma=1.0,  gs=25, gk=50),
       'rerun':   dict(log='sigma_and_prior', sigma=SIGMA_ETAS, gs=20, gk=40)}

if os.environ.get('GRID'):                              # e.g. GRID=25,50 : same grid for all three runs
    for _k in SET:
        SET[_k]['gs'], SET[_k]['gk'] = (int(v) for v in os.environ['GRID'].split(','))
TAG = '_g' + os.environ['GRID'].replace(',', '_') if os.environ.get('GRID') else ''

# EPIC-matching rules (2026-12-16): the same rules as rerun_ETAS_from_logs_station_masking.py -- read its docstring and benchmark/parsing_tools.py ("EPIC replay
# rules") for the full description, log_scripts/test_scripts/grid_reproduction_2026-12/README.md for the evidence.  Why: with one search per version and no knowledge
# of EPIC's station rules, bEPIC reproduced EPIC's own location in only 55-62 % of versions (the EPIC run here); with them 97-99 %.
#   4  ONE SEARCH PER L:E: LINE (always on, run_version): EPIC searches once per added trigger and re-centres its grid after every search; search k uses the first
#      nT triggers of its version's block.  Before: one search per version with the whole block.
#   5  TRIGGER CAP (always on, run_version): MAX_TRIGS = 10 counts triggers; a version stops at the first search that uses 10 triggers (the cap applies to the
#      search only: the Pd magnitude below still uses every trigger of the picked version).
#   6  'build'     event-build searches (L:E: s = 1, 2) start at their logged lat0/lon0 instead of the previous solution
#   7  'cluster'   a cluster of nearby stations counts as ONE station (parsing_tools.cluster_rule; labels from the replayed log's own E:C: lines)
#   8  'tterr999'  leave out the trigger EPIC marks tterr = -999 in that search (parsing_tools.drop_tterr999)
# To REVERT rule 6, 7 or 8, comment out its line here.  How they apply in this script: versions before the pick and the all-stations replay of the pick version
# (lat_all) use rules 4-8 like the rerun script; the exactly-N_TRIGS-stations replay (lat) is ONE search on a synthetic station set, so only rule 7 can apply to it
# (rule 4, 6 and 8 need a logged L:E: / L:T: record).
RULES = {
    'build',        # 6
    'cluster',      # 7
    'tterr999',     # 8
}
MAX_TRIGS = 10
# The output files carry the rule set so results of different rule sets (and the earlier one-search-per-version results, which have no such tag) never overwrite each other.
TAG += '_r45' + ''.join('_' + r for r in sorted(RULES))

if RUN:
    st = SET[RUN]
    rng = np.random.default_rng(0)
    ROOT_DATA = ROOT / 'data'
    prior, use_prior = None, False
    if RUN in ('epic', 'control'):                      # epic: the grid file is loaded but not used (use_prior False)
        from priors import SeismicPrior
        prior = SeismicPrior.from_tt3('/home/a01738353/2024_NEHRP/priors/src/priors/data/smooth_seismicity_data/prior_seis_grid_US_Canada.tt3')
        use_prior = RUN == 'control'
    if RUN == 'rerun':                                  # ETAS updater, set up as in rerun_ETAS_from_logs_station_masking.py
        from priors import EtasPriorUpdater
        from benchmark import runner as benchmark_runner
        config.ETAS_INVERSION_CONFIG['bw_sq'] = 4
        if CASE is None:                                # California benchmark inversion, fed with the benchmark reference catalog
            ed, ctx = ROOT_DATA / 'california' / 'etas_inversion', 'benchmark'
        else:                                           # case-study inversion, fed with the case-study catalog
            cs_data = ROOT_DATA / 'california' / 'case_studies' / CASE
            ed, ctx = cs_data / 'etas_inversion', CASE
        inv_json = ed / f"parameters_{config.etas_output_id(ctx)}.json"
        benchmark_runner.repair_inversion_json_paths(str(inv_json))
        hist_df = pd.read_csv(ed / 'input' / f"catalog_{config.etas_catalog_tag(ctx)}.csv", index_col=0, dtype={'url': str, 'alert': str})
        hist_df['time'] = pd.to_datetime(hist_df['time'], format='ISO8601', utc=True).dt.tz_convert(None)
        updater = EtasPriorUpdater.from_inversion_json(json_path=str(inv_json), catalog_df=hist_df, **config.ETAS_UPDATER_CONFIG, spatial_factor=None)
        if CASE is None:
            ref = benchmark_runner.load_reference_catalog(ROOT_DATA / 'california' / 'reference' / 'bEPIC_testing_catalog.txt')
            cs = (ref.rename(columns={'anss_id': 'id', 'usgs_time': 'time', 'usgs_lat': 'latitude', 'usgs_lon': 'longitude', 'usgs_mag': 'magnitude'})
                  [['id', 'time', 'latitude', 'longitude', 'magnitude']].query(f"magnitude >= {config.ETAS_INVERSION_CONFIG['m_ref']}").sort_values('time'))
        else:
            from benchmark.usgs import download_case_study_catalog
            cat = download_case_study_catalog(config.CASE_STUDIES[CASE], cache_dir=str(cs_data), REDOWNLOAD=False)
            cs = (cat[['id', 'time', 'latitude', 'longitude', 'mag']].rename(columns={'mag': 'magnitude'})
                  .assign(time=lambda d: pd.to_datetime(d['time']).dt.tz_localize(None))
                  .query(f"magnitude >= {config.ETAS_INVERSION_CONFIG['m_ref']}").sort_values('time'))
        added = set()

    def inventory_of(anss_id):                          # station mask: only for ETAS
        if RUN != 'rerun':
            return None
        d = [l.split() for l in (ROOT_DATA / 'channel_availability' / (f'CA_benchmark_{anss_id}.dat' if CASE is None else f'{SEQUENCE}_channels.dat')).read_text().splitlines() if l and not l.startswith('#')]
        return pd.DataFrame([(f[1], f[0], float(f[-5]), float(f[-6])) for f in d], columns=['station', 'network', 'longitude', 'latitude']
                            ).drop_duplicates(['network', 'station']).reset_index(drop=True)

    def locate(event, g, prior, inventory):             # one bEPIC search on the triggers g; re-centres `event` on the result
        event.time = g.t.min()
        event.trigs = [EPIC_locate_prelim.TriggerManager(lon=r.lon, lat=r.lat, trigger_time=r.t, sta=r.sta, net=r.net, chan=r.chan) for r in g.itertuples()]
        params = make_epic_params(prior, use_prior, dict(grid_size=st['gs'], grid_km=st['gk'], max_trigs=MAX_TRIGS, migrate_grid=True,
                                  migrate_grid_min_stations=1, min_stations_grid_search=3, activity_threshold=0.40, resample_distant_events=False,
                                  sigma_s=st['sigma'], edt_sigma_s=0.02, dtt_weight=0.0, search_depths=[8.0]), station_inventory=inventory)
        with contextlib.redirect_stdout(io.StringIO()):
            t, _ = EPIC_locate_prelim.E2Location_locate(params, event)
        return t.posterior_lat, t.posterior_lon

    def pd_mag(tv, lat, lon):                           # EPIC Pd magnitude from the triggers used for magnitude, weighted by waveform seconds
        tw = tv[tv.updm == 1]
        if tw.empty:
            return np.nan
        r = np.maximum(_haversine_km(lat, lon, tw.lat.values, tw.lon.values), 1.0)
        m = 1.23 * tw.log_pd.values + 1.39 * np.log10(r) + 5.39
        w = np.clip(tw.buftime.values / 4.0, 0, 1)
        return float(np.average(m, weights=w)) if w.sum() > 0 else np.nan

    def run_version(event, g, ver, prior, inventory, le, lab, drops):
        """Replay EPIC's searches inside one version (g = the version's trigger block sorted by `order`, le = the event's L:E: lines, lab = its cluster labels,
        drops = its tterr = -999 triggers); returns (lat, lon) of the last search, or None if EPIC ran no search in this version.  A version with no L:E: line (69 % of
        the logged versions) is one in which EPIC ran no location: its logged solution repeats the previous version's (100 % of them), so the caller keeps the previous
        location.  Rules 4-8, see the RULES comment above."""
        searches = le[le.ver == ver]
        if searches.empty:
            return None
        for sr in searches.itertuples():                # rule 4: one search per L:E: line
            if 'build' in RULES and sr.s != 3:          # rule 6: event-build search, EPIC's own start instead of the previous solution
                event.lat, event.lon = sr.lat0, sr.lon0
            gs = g.iloc[:sr.nT]                         # rule 4: the first nT triggers of the block
            if 'tterr999' in RULES:                     # rule 8
                gs = parsing_tools.drop_tterr999(gs, drops.get((sr.eventid, ver, sr.nT)))
            if 'cluster' in RULES:                      # rule 7
                gs = parsing_tools.cluster_rule(gs, lab, sr.s)
            lat, lon = locate(event, gs, prior, inventory)
            if sr.nT >= MAX_TRIGS:                      # rule 5: 10 triggers reached, no more searches
                break
        return lat, lon

    # one job per event: the first version with nS >= N_TRIGS
    jobs = []
    for anss_id, log in all_logs[st['log']].items():
        if log.empty or anss_id not in usgs.index:
            continue
        u = usgs.loc[anss_id]
        if not u.mag >= MIN_USGS_MAG:
            continue
        eid = parsing_tools.match_event(log, u.time, u.lat, u.lon, max_dt_s=MAX_ORIGIN_DIFF_S)
        if eid is None or not ((log.eventid == eid) & (log.nS >= N_TRIGS)).any():
            continue
        vpick = log[(log.eventid == eid) & (log.nS >= N_TRIGS)].ver.iloc[0]
        path = ROOT / 'log_files' / f'{SEQUENCE}-selected' / f'{SEQUENCE}_{LOG_RUNS[st["log"]]}' / 'epic' / f'{LOG_PREFIX}{anss_id}.log'
        if not path.exists():
            path = path.parent.parent / path.name
        tr = parsing_tools.read_eit(path)
        for c in ('eventid', 'ver', 'order', 'lat', 'lon', 'log_pd', 'updm', 'buftime'):
            tr[c] = pd.to_numeric(tr[c], errors='coerce')
        tr = tr[tr.eventid == eid]
        le = parsing_tools.read_le(path)
        le = le[le.eventid == eid]                      # the event's L:E: lines in log order
        if tr.empty or le.empty:
            continue
        lab = parsing_tools.cluster_labels(path) if 'cluster' in RULES else {}          # rule 7: this log's own cluster labels
        drops = parsing_tools.dropped_triggers(path) if 'tterr999' in RULES else {}     # rule 8: {(eventid, ver, nT): {(net, sta, chan)}}
        jobs.append((tr.t.min(), anss_id, u, tr, le, vpick, lab, drops))
    jobs.sort(key=lambda j: j[0])                       # oldest first (the ETAS prior only sees earlier events)
    if LIMIT:
        jobs = jobs[:LIMIT]
    print(f'{RUN} {MODE}: {len(jobs)} events')

    rows = []
    for t0, anss_id, u, tr, le, vpick, lab, drops in jobs:
        if RUN == 'rerun':
            t_ev = pd.Timestamp(t0, unit='s')
            new = cs[(cs.time < t_ev) & (cs.id != anss_id) & ~cs.id.isin(added)]
            if len(new):
                updater.append_events(new[['time', 'latitude', 'longitude', 'magnitude']])
                added.update(new.id)
            prior, use_prior = updater.update(t_ev), True
        inv = inventory_of(anss_id)
        event = EPIC_locate_prelim.Event(lat=le.lat0.iloc[0], lon=le.lon0.iloc[0], time=t0, misfit_rms=0, misfit_ave=0, eventid=anss_id, version=0)
        old_vers = [v for v in sorted(tr.ver.unique()) if v < vpick]
        loc = None                                      # EPIC's current location of this event
        for ver in old_vers:                            # versions before the pick: replayed as EPIC ran them (they have < N_TRIGS stations)
            loc = run_version(event, tr[tr.ver == ver].sort_values('order'), ver, prior, inv, le, lab, drops) or loc
        g = tr[tr.ver == vpick].sort_values('order')
        old = set(zip(tr[tr.ver == old_vers[-1]].net, tr[tr.ver == old_vers[-1]].sta)) if old_vers else set()
        stas = g.drop_duplicates(['net', 'sta'])[['net', 'sta', 't']].sort_values('t')     # stations in trigger-time order
        old &= set(zip(stas.net, stas.sta))
        newst = [(n, s_) for n, s_ in zip(stas.net, stas.sta) if (n, s_) not in old]
        need = max(N_TRIGS - len(old), 0)
        pick = newst[:need] if MODE == 'first' else [newst[i] for i in rng.choice(len(newst), need, replace=False)]
        keep = old | set(pick)
        g_red = g[[(n, s_) in keep for n, s_ in zip(g.net, g.sta)]]
        ev2 = copy.deepcopy(event)
        lat_a, lon_a = run_version(event, g, vpick, prior, inv, le, lab, drops) or loc or locate(event, g, prior, inv)   # all stations of the pick version (rules 4-8; no search there: the previous location)
        g_loc = parsing_tools.cluster_rule(g_red, lab, 3 if old_vers else 2) if 'cluster' in RULES else g_red   # rule 7 only (synthetic station set); s = 2 if it is the event's first version
        lat_r, lon_r = locate(ev2, g_loc, prior, inv)                               # exactly N_TRIGS stations; g_red still feeds the magnitude
        rows.append(dict(anss_id=anss_id, ver=vpick, nS_pick=len(stas), n_added=len(pick), usgs_mag=u.mag, usgs_lat=u.lat, usgs_lon=u.lon,
                         lat=lat_r, lon=lon_r, lat_all=lat_a, lon_all=lon_a,
                         loc_err_km=_haversine_km(u.lat, u.lon, lat_r, lon_r), loc_err_all_km=_haversine_km(u.lat, u.lon, lat_a, lon_a),
                         mag_err=pd_mag(g_red, lat_r, lon_r) - u.mag, mag_err_all=pd_mag(g, lat_a, lon_a) - u.mag))
    pd.DataFrame(rows).to_csv(OUT / f'{PFX}_{RUN}_{MODE}{TAG}.csv', index=False)
    print('Saved', OUT / f'{PFX}_{RUN}_{MODE}{TAG}.csv')
    sys.exit()

# no RUN: collect the three runs
results = {w: pd.read_csv(OUT / f'{PFX}_{w}_{MODE}{TAG}.csv') for w in RUNS}
USE = os.environ.get('USE', 'reduced')                  # 'all': plot the replay with all stations of the pick version instead of exactly N_TRIGS
if USE == 'all':
    results = {w: r.assign(lat=r.lat_all, lon=r.lon_all, loc_err_km=r.loc_err_all_km, mag_err=r.mag_err_all) for w, r in results.items()}
print(f'\nLocation error (km) / magnitude error, MODE={MODE}.  log = the original picked version of the logs (rerun: the ETAS csv); all = bEPIC replay with all'
      f' stations of that version; {N_TRIGS} = replay with exactly {N_TRIGS} stations')
for subset in ('all events', f'events with nS > {N_TRIGS} at the pick'):
    print(f'--- {subset}')
    for w, r in results.items():
        r = r if subset == 'all events' else r[r.nS_pick > N_TRIGS]
        lg = results_log[w].set_index('anss_id').reindex(r.anss_id)
        print(f'{LABELS[w]:8s} n={len(r):3d}  loc median/mean/p90:  log {lg.loc_err_km.median():5.2f}/{lg.loc_err_km.mean():5.2f}/{lg.loc_err_km.quantile(.9):6.2f}'
              f'   all {r.loc_err_all_km.median():5.2f}/{r.loc_err_all_km.mean():5.2f}/{r.loc_err_all_km.quantile(.9):6.2f}'
              f'   {N_TRIGS} {r.loc_err_km.median():5.2f}/{r.loc_err_km.mean():5.2f}/{r.loc_err_km.quantile(.9):6.2f}'
              f'   | mag median log {lg.mag_err.median():+.2f} all {r.mag_err_all.median():+.2f} {N_TRIGS} {r.mag_err.median():+.2f}')

if SEQUENCE != 'California_Benchmark':
    sys.exit()                                          # the figure below is the California map layout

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

out_stem = Path(__file__).resolve().parent / 'figures' / f'nS_test_{MODE}{TAG}' if USE == 'reduced' else Path(__file__).resolve().parent / 'figures' / f'nS_test_{MODE}{TAG}_{USE}'
fig.savefig(out_stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
fig.savefig(out_stem.with_suffix('.pdf'), bbox_inches='tight')
print('Saved', out_stem, f'(figure {fig_w:.1f} x {fig_h:.1f} in, map {map_w:.1f} x {map_h:.1f} in)')

# %%
