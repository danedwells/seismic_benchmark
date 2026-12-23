"""
rerun_ALL.py -- bEPIC replay of EVERY logged version of every event, for the three runs (EPIC, Control, ETAS), on a new grid (default GridSize 25 / GridKm 50).

Why: the EPIC logs were run on a mistyped grid (GridSize 50 / GridKm 25, a typo per Amy); corrected logs are not available yet, so all three runs are replayed with bEPIC
instead.  Copied from nS_test.py (2026-12-16) and reduced to the replay itself: nothing is cut down to N_TRIGS = 4 stations any more (no pick version, no "exactly 4
stations" replay, no table or figure here).  Every event is replayed version by version, search by search, through the 10-trigger cap, and one row per (event, version)
is written, the same columns as output/<SEQUENCE>_station_masking.csv of rerun_ETAS_from_logs_station_masking.py.  Figures: paper_figure_rerun_ALL.py.

One run per process:
    SEQUENCE=MTJ RUN=epic|control|rerun [GRID=25,50] [LIMIT=3] [BW_SQ=8] [OUT_TAG=_x] python rerun_ALL.py        SEQUENCE = California_Benchmark | Ridgecrest | MTJ
  BW_SQ (California_Benchmark, RUN=rerun only): bw_sq sweep, uses the inversion parameters_benchmark_bwsweep__...bw<N>.json of preparation_scripts/build_bw_sq_sweep_california.py
  and writes ..._g<size>_<km>_bw<N>.csv.  Unset: bw_sq 4 from the older 'benchmark' inversion, file names as below.
  PER_EVENT=1 / NO_MASK=1 (California_Benchmark, RUN=rerun only, 2026-12-21): PER_EVENT reads the per-event ETAS priors of bepic_etas_prior/etas_out/California_Benchmark/per_event instead of
  the in-process updater (the files Amy's sigma_and_prior logs ran with; evaluated 1 h before each event, interpolated onto the reference grid); NO_MASK drops the station activity mask.
  LOGS_FROM=<folder suffix> reads triggers / schedule / clusters from another run's logs (e.g. RUN=epic LOGS_FROM=control: EPIC settings on the schedule of the new 25/50 Control logs; the epic_* columns and epic_alerted
  are then THAT log's).  SIGMA_S overrides the run's sigma_s (default 0.35 California / 0.22 case studies). Use OUT_TAG to name the output.
  PRIOR_SPACING (California_Benchmark, RUN=rerun only): MTJ prior-grid test (2026-12-18).  The ETAS prior grid is built ONLY over PRIOR_BOX at this spacing in degrees (the whole
  California grid at 0.02 deg needs ~44 GB for the history weights; at the default 0.05 deg it is ~7 GB), and only the events whose USGS location is inside EVENT_BOX are replayed
  (the ETAS updater still sees every earlier catalog event, so each event gets the same prior state as in a whole-California run).  Output ..._mtj_ps<spacing>.csv.  Run it at 0.05
  as well: that is the control (same box, same cells as the whole-California prior) and should reproduce the whole-California 0.05 results for these events.
  epic     no prior, sigma_s 1.0                                          (log folder of the pure EPIC run)
  control  smooth-seismicity (KDE) prior, sigma_s 1.0                     (control logs)
  rerun    ETAS = the dynamic ETAS prior (EtasPriorUpdater, bw_sq 4, updated before every event with the catalog events that happened before it) AND the station activity
           mask (output of make_unified_channel_availability / data/channel_availability, ACTIVITY_THRESHOLD), sigma_s 0.35 (California) / 0.22 (case studies);
           same set-up as rerun_ETAS_from_logs_station_masking.py (sigma_and_prior logs)
Each run reads the triggers, the L:E: search schedule, the cluster labels and the tterr = -999 triggers from ITS OWN log folder (EPIC / control / sigma_and_prior); only the
locations are recomputed.  Events are replayed oldest first (the ETAS prior must only see earlier events).  Events whose log never reaches 4 stations are skipped (they cannot
appear in any figure or table, which use the first version with at least 4 stations).

EPIC-matching rules (same as rerun_ETAS_from_logs_station_masking.py; read its docstring and benchmark/parsing_tools.py "EPIC replay rules" for the full description):
  4  one search per L:E: line, search k on the first nT triggers of its version's block; a version with no L:E: line (69 % of them) keeps the previous location, no search
  5  trigger cap: MAX_TRIGS = 10 triggers; an event stops at the first search that uses 10 triggers (that version is its last row, from its first 10 triggers)
  6  'build'     event-build searches (L:E: s = 1, 2) start at their logged lat0/lon0
  7  'cluster'   a station cluster counts once
  8  'tterr999'  the trigger EPIC marks tterr = -999 is left out of that search
Rules 6-8 are entries of RULES below: to REVERT one, comment out its line.

Output: output/rerun_ALL_<SEQUENCE>_<RUN>_g<GRID_SIZE>_<GRID_KM>.csv, one row per (event, version):
  anss_id, eventid, ver, nS, nT, n_search (searches run in this version), alert (first version with >= 4 stations), epic_alerted (EPIC's own alert flag at that version in the
  log), lat, lon, mag (bEPIC replay), usgs_lat, usgs_lon, usgs_mag, epic_lat, epic_lon, epic_mag (the log's own solution, from the 50/25 grid; reference only, never used),
  loc_err_km, epic_err_km, mag_err.
"""
#%%
import io
import os
import sys
import json
import tempfile
import contextlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark.usgs import get_usgs_event
import benchmark.config_california as config
from benchmark import parsing_tools
from benchmark.runner import make_epic_params
from benchmark.metrics import _haversine_km
from bEPIC import EPIC_locate_prelim

SEQUENCE = os.environ.get('SEQUENCE', 'California_Benchmark')      # 'California_Benchmark' | 'Ridgecrest' | 'MTJ'
RUN = os.environ.get('RUN')                                        # 'epic' | 'control' | 'rerun' (= ETAS)
if RUN not in ('epic', 'control', 'rerun'):
    raise SystemExit('set RUN=epic|control|rerun (one run per process), e.g.  SEQUENCE=MTJ RUN=epic python rerun_ALL.py')
LIMIT = int(os.environ.get('LIMIT', 0))                            # test with a few events only
GRID_SIZE, GRID_KM = (int(v) for v in os.environ.get('GRID', '25,50').split(','))      # 2 km spacing, 51 x 51 nodes, +-50 km box
BW_SQ = os.environ.get('BW_SQ')                                    # bw_sq sweep (California, RUN=rerun): the inversion from build_bw_sq_sweep_california.py; unset = bw_sq 4, old inversion
if BW_SQ and (RUN != 'rerun' or SEQUENCE != 'California_Benchmark'):
    raise SystemExit('BW_SQ only applies to SEQUENCE=California_Benchmark RUN=rerun')
PRIOR_SPACING = os.environ.get('PRIOR_SPACING')                    # MTJ prior-grid test: prior grid spacing (deg) over PRIOR_BOX, events inside EVENT_BOX only; unset = whole California, 0.05 deg
if PRIOR_SPACING and (RUN != 'rerun' or SEQUENCE != 'California_Benchmark'):
    raise SystemExit('PRIOR_SPACING only applies to SEQUENCE=California_Benchmark RUN=rerun')
PER_EVENT = os.environ.get('PER_EVENT') == '1'                     # per-event ETAS priors of bepic_etas_prior (the files Amy's sigma_and_prior logs ran with) instead of the in-process updater
NO_MASK = os.environ.get('NO_MASK') == '1'                         # RUN=rerun: leave out the station activity mask (Amy's logs have none)
if (PER_EVENT or NO_MASK) and (RUN != 'rerun' or SEQUENCE != 'California_Benchmark'):
    raise SystemExit('PER_EVENT / NO_MASK only apply to SEQUENCE=California_Benchmark RUN=rerun')
PER_EVENT_DIR = Path('/home/a01738353/2024_NEHRP/bepic_etas_prior/etas_out/California_Benchmark/per_event')   # etas_prior_<anss_id>_<forecast time>.{tt3,json}; forecast time = origin time - 1 h
PRIOR_BOX = (38.5, 42.0, -127.0, -122.5)                           # (lat_min, lat_max, lon_min, lon_max) of the prior grid; corners are on the 0.05 deg lines of the whole-California grid
EVENT_BOX = (39.3, 41.6, -126.5, -123.4)                           # USGS locations of the replayed events: the MTJ region (43 of the 456 events)

LOG_PREFIX = 'CA_benchmark_' if SEQUENCE == 'California_Benchmark' else ''          # California log files are CA_benchmark_<anss_id>.log
CASE = {'MTJ': 'MTJ_2024_M7', 'Ridgecrest': 'Ridgecrest'}.get(SEQUENCE)             # case-study key (None for California)
EPIC_LOGS = {'California_Benchmark': 'EPIC', 'Ridgecrest': 'EPIC_50_25_grid', 'MTJ': 'EPIC_50_25_grid'}[SEQUENCE]
SET = {'epic':    dict(log=EPIC_LOGS,         sigma=1.0),
       'control': dict(log='control',         sigma=1.0),
       'rerun':   dict(log='sigma_and_prior', sigma=0.35 if SEQUENCE == 'California_Benchmark' else 0.22)}   # sigma as in rerun_ETAS_from_logs_station_masking.py
st = dict(SET[RUN])
if os.environ.get('SIGMA_S'):                         # opt-in override of this run's sigma_s (any RUN; e.g. which ETAS value reproduces the logs, or the sigma-only test)
    st['sigma'] = float(os.environ['SIGMA_S'])
if os.environ.get('LOGS_FROM'):                       # opt-in: take triggers, L:E: schedule, clusters and tterr flags from another run's log folder (suffix: control, sigma_and_prior, EPIC, ...); settings stay those of RUN
    st['log'] = os.environ['LOGS_FROM']

MIN_STATIONS_GRID_SEARCH = 3         # EPIC: below 3 stations no grid search (station / 2:1 point)
MIGRATE_MIN_STATIONS = 1             # re-centre the grid after every station
EDT_SIGMA_S = 0.02
ACTIVITY_THRESHOLD = 0.40            # station mask (ETAS run only): minimum availability
SEARCH_DEPTHS = [8.0]                # km
MAX_TRIGS = 10                       # rule 5: cap on TRIGGERS; an event stops at the first search that uses 10 triggers (later versions are not used in the analysis)
ALERT_MIN_STATIONS = 4               # `alert` = first version with this many distinct stations; events that never reach it are skipped
MAX_ORIGIN_DIFF_S = 30               # match log event to USGS origin time within this
MIN_USGS_MAG = 3.5                   # only events with USGS magnitude >= this
RULES = {                            # EPIC-matching rules 6-8; to REVERT a rule, comment out its line (4 and 5 are built into the loop)
    'build',        # 6  event-build searches (L:E: s = 1, 2) start at their logged lat0/lon0, not at the previous solution
    'cluster',      # 7  stations in one EPIC cluster count once (parsing_tools.cluster_rule)
    'tterr999',     # 8  leave out the trigger EPIC marks tterr = -999 in that search (parsing_tools.drop_tterr999)
}
if os.environ.get('RULES') is not None:                # opt-in: comma-separated subset of build,cluster,tterr999 (empty string = none); default = all three
    RULES = {r for r in os.environ['RULES'].split(',') if r}
OUT = Path(__file__).resolve().parent / 'output'
BW_TAG = f'_bw{float(BW_SQ):g}' if BW_SQ else ''
PS_TAG = f'_mtj_ps{float(PRIOR_SPACING):g}' if PRIOR_SPACING else ''
OUT_TAG = os.environ.get('OUT_TAG', '')                           # appended to the output file name, e.g. OUT_TAG=_newlogs (keeps the existing files of the same run)
OUT_CSV = OUT / f'rerun_ALL_{SEQUENCE}_{RUN}_g{GRID_SIZE}_{GRID_KM}{BW_TAG}{PS_TAG}{OUT_TAG}.csv'
DATA = ROOT / 'data'

#%% Logs of this run and USGS solutions (cached)
run_dir = ROOT / 'log_files' / f'{SEQUENCE}-selected' / f'{SEQUENCE}_{st["log"]}'
run_dir = run_dir / 'epic' if (run_dir / 'epic').is_dir() else run_dir              # some runs have the nested folder
if not run_dir.is_dir():
    raise FileNotFoundError(f'No logs for {SEQUENCE}: {run_dir} does not exist')
logs = {p.stem.removeprefix(LOG_PREFIX): parsing_tools.read_ei(p) for p in sorted(run_dir.glob('*.log'))}
reach = {i for i, d in logs.items() if not d.empty and (d.nS >= ALERT_MIN_STATIONS).any()}
print(f'{RUN}: {len(logs)} logs in {run_dir.name}; {len(reach)} reach nS >= {ALERT_MIN_STATIONS}', flush=True)

def fetch_usgs(anss_id):
    try:
        g = get_usgs_event(anss_id)
        lon, lat, dep = g['geometry']['coordinates']
        return dict(anss_id=anss_id, lat=lat, lon=lon, mag=g['properties']['mag'], time=pd.to_datetime(g['properties']['time'], unit='ms'))
    except Exception as e:
        print(f'USGS lookup failed for {anss_id}: {e}')

USGS_CACHE = OUT / f'usgs_cache_{SEQUENCE}.csv'
usgs = pd.read_csv(USGS_CACHE, parse_dates=['time']) if USGS_CACHE.exists() else pd.DataFrame(columns=['anss_id', 'lat', 'lon', 'mag', 'time'])
todo = sorted(reach - set(usgs.anss_id))
if todo:
    with ThreadPoolExecutor(8) as ex:
        new = [r for r in ex.map(fetch_usgs, todo) if r]
    usgs = pd.concat([usgs, pd.DataFrame(new)], ignore_index=True)
    usgs.to_csv(USGS_CACHE, index=False)
usgs = usgs.set_index('anss_id')

#%% Prior (and, for ETAS, the dynamic updater and the station mask)
use_prior = RUN != 'epic'                            # epic: the grid file is loaded but not used
if RUN in ('epic', 'control'):
    from priors import SeismicPrior
    prior = SeismicPrior.from_tt3('/home/a01738353/2024_NEHRP/priors/src/priors/data/smooth_seismicity_data/prior_seis_grid_US_Canada.tt3')
elif PER_EVENT:                                      # one prior file per event, found through the event_id in its sidecar json
    from priors import SeismicPrior
    per_event_files = {json.loads(f.read_text())['event_id']: f.with_suffix('.tt3') for f in PER_EVENT_DIR.glob('*.json')}
    print(f'{len(per_event_files)} per-event ETAS priors in {PER_EVENT_DIR}', flush=True)
else:                                                # ETAS updater, set up as in rerun_ETAS_from_logs_station_masking.py
    from priors import EtasPriorUpdater
    from benchmark import runner as benchmark_runner
    config.ETAS_INVERSION_CONFIG['bw_sq'] = float(BW_SQ) if BW_SQ else 4
    if CASE is None:                                 # California benchmark inversion, fed with the benchmark reference catalog
        ed, ctx = DATA / 'california' / 'etas_inversion', 'benchmark'
    else:                                            # case-study inversion, fed with the case-study catalog
        cs_data = DATA / 'california' / 'case_studies' / CASE
        ed, ctx = cs_data / 'etas_inversion', CASE
    inv_ctx = 'benchmark_bwsweep' if BW_SQ else ctx  # the sweep inversions have their own context name (the history catalog is the same: ctx)
    inv_json = ed / f"parameters_{config.etas_output_id(inv_ctx)}.json"
    benchmark_runner.repair_inversion_json_paths(str(inv_json))
    hist_df = pd.read_csv(ed / 'input' / f"catalog_{config.etas_catalog_tag(ctx)}.csv", index_col=0, dtype={'url': str, 'alert': str})
    hist_df['time'] = pd.to_datetime(hist_df['time'], format='ISO8601', utc=True).dt.tz_convert(None)
    upd_cfg = dict(config.ETAS_UPDATER_CONFIG)
    if PRIOR_SPACING:                                # grid over PRIOR_BOX only: a copy of the inversion JSON whose polygon is the box (the P_background events are all still used)
        upd_cfg['grid_spacing'] = float(PRIOR_SPACING)
        box = json.loads(inv_json.read_text())
        la0, la1, lo0, lo1 = PRIOR_BOX
        box['shape_coords'] = str([np.array(c) for c in ((la0, lo0), (la1, lo0), (la1, lo1), (la0, lo1))])      # (lat, lon) as the repr of numpy arrays, the format of the inversion JSON
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            (Path(tmp) / 'box.json').write_text(json.dumps(box))
            updater = EtasPriorUpdater.from_inversion_json(json_path=str(Path(tmp) / 'box.json'), catalog_df=hist_df, **upd_cfg, spatial_factor=None)
    else:
        updater = EtasPriorUpdater.from_inversion_json(json_path=str(inv_json), catalog_df=hist_df, **upd_cfg, spatial_factor=None)
    print(f'ETAS prior grid: {updater.n_grid_points} cells, spacing {upd_cfg["grid_spacing"]} deg', flush=True)
    if CASE is None:
        ref = benchmark_runner.load_reference_catalog(DATA / 'california' / 'reference' / 'bEPIC_testing_catalog.txt')
        cs = (ref.rename(columns={'anss_id': 'id', 'usgs_time': 'time', 'usgs_lat': 'latitude', 'usgs_lon': 'longitude', 'usgs_mag': 'magnitude'})
              [['id', 'time', 'latitude', 'longitude', 'magnitude']].query(f"magnitude >= {config.ETAS_INVERSION_CONFIG['m_ref']}").sort_values('time'))
    else:
        from benchmark.usgs import download_case_study_catalog
        cat = download_case_study_catalog(config.CASE_STUDIES[CASE], cache_dir=str(cs_data), REDOWNLOAD=False)
        cs = (cat[['id', 'time', 'latitude', 'longitude', 'mag']].rename(columns={'mag': 'magnitude'})
              .assign(time=lambda d: pd.to_datetime(d['time']).dt.tz_localize(None))
              .query(f"magnitude >= {config.ETAS_INVERSION_CONFIG['m_ref']}").sort_values('time'))
    added = set()

def inventory_of(anss_id):                           # station mask: ETAS run only (one row per net.sta of the channels file used for this event)
    if RUN != 'rerun' or NO_MASK:
        return None
    name = f'CA_benchmark_{anss_id}.dat' if CASE is None else f'{SEQUENCE}_channels.dat'
    d = [l.split() for l in (DATA / 'channel_availability' / name).read_text().splitlines() if l and not l.startswith('#')]
    # the location code can be blank, so latitude / longitude are counted from the end of the line
    return pd.DataFrame([(f[1], f[0], float(f[-5]), float(f[-6])) for f in d], columns=['station', 'network', 'longitude', 'latitude']
                        ).drop_duplicates(['network', 'station']).reset_index(drop=True)

def locate(event, g, prior, inventory):              # one bEPIC search on the triggers g; re-centres `event` on the result
    event.time = g.t.min()
    event.trigs = [EPIC_locate_prelim.TriggerManager(lon=r.lon, lat=r.lat, trigger_time=r.t, sta=r.sta, net=r.net, chan=r.chan) for r in g.itertuples()]
    params = make_epic_params(prior, use_prior, dict(grid_size=GRID_SIZE, grid_km=GRID_KM, max_trigs=MAX_TRIGS, migrate_grid=True,
                              migrate_grid_min_stations=MIGRATE_MIN_STATIONS, min_stations_grid_search=MIN_STATIONS_GRID_SEARCH,
                              activity_threshold=ACTIVITY_THRESHOLD, resample_distant_events=False, sigma_s=st['sigma'], edt_sigma_s=EDT_SIGMA_S,
                              dtt_weight=0.0, search_depths=SEARCH_DEPTHS), station_inventory=inventory)
    with contextlib.redirect_stdout(io.StringIO()):
        t, _ = EPIC_locate_prelim.E2Location_locate(params, event)
    return t.posterior_lat, t.posterior_lon

def pd_mag(tv, lat, lon):                            # EPIC Pd magnitude from the triggers used for magnitude (updm == 1), weighted by seconds of waveform
    tw = tv[tv.updm == 1]
    if tw.empty:
        return np.nan
    r = np.maximum(_haversine_km(lat, lon, tw.lat.values, tw.lon.values), 1.0)       # 1 km floor
    m = 1.23 * tw.log_pd.values + 1.39 * np.log10(r) + 5.39
    w = np.clip(tw.buftime.values / 4.0, 0, 1)       # per trigger (a station's HH and HN each count); linear taper, 1 from 4 s of waveform on
    return float(np.average(m, weights=w)) if w.sum() > 0 else np.nan

#%% One job per matched event: its triggers, search schedule (L:E:), cluster labels and -999 triggers, all from this run's own log
jobs = []
for anss_id in sorted(reach):
    if anss_id not in usgs.index:
        continue
    u = usgs.loc[anss_id]
    if not u.mag >= MIN_USGS_MAG:
        continue
    ei = logs[anss_id]
    eid = parsing_tools.match_event(ei, u.time, u.lat, u.lon, max_dt_s=MAX_ORIGIN_DIFF_S)
    if eid is None:
        continue
    path = run_dir / f'{LOG_PREFIX}{anss_id}.log'
    tr = parsing_tools.read_eit(path)
    for c in ('eventid', 'ver', 'order', 'lat', 'lon', 'log_pd', 'updm', 'buftime'):
        tr[c] = pd.to_numeric(tr[c], errors='coerce')
    tr = tr[tr.eventid == eid]
    le = parsing_tools.read_le(path)
    le = le[le.eventid == eid]                       # the event's L:E: lines in log order
    if tr.empty or le.empty:
        continue
    lab = parsing_tools.cluster_labels(path) if 'cluster' in RULES else {}          # rule 7: this log's own cluster labels
    drops = parsing_tools.dropped_triggers(path) if 'tterr999' in RULES else {}     # rule 8: {(eventid, ver, nT): {(net, sta, chan)}}
    jobs.append((tr.t.min(), anss_id, eid, u, tr, le, ei[ei.eventid == eid].set_index('ver'), lab, drops))
jobs.sort(key=lambda j: j[0])                        # oldest first (the ETAS prior only sees earlier events)
if PRIOR_SPACING:                                    # MTJ prior-grid test: the events located inside EVENT_BOX
    la0, la1, lo0, lo1 = EVENT_BOX
    jobs = [j for j in jobs if la0 <= j[3].lat <= la1 and lo0 <= j[3].lon <= lo1]
if LIMIT:
    jobs = jobs[:LIMIT]
print(f'{RUN} {SEQUENCE}: {len(jobs)} events, grid {GRID_SIZE}/{GRID_KM}, rules {sorted(RULES)}', flush=True)

#%% Replay, oldest event first
rows = []
for n_job, (t0, anss_id, eventid, u, trig, le, ei, lab, drops) in enumerate(jobs, 1):
    if PER_EVENT:                                    # the prior file built for this event (evaluated 1 h before its origin time)
        if anss_id not in per_event_files:
            print(f'no per-event prior for {anss_id}: event skipped', flush=True)
            continue
        prior = SeismicPrior.from_tt3(str(per_event_files[anss_id]))
    elif RUN == 'rerun':                             # the ETAS prior at this event's time, from the catalog events before it
        t_ev = pd.Timestamp(t0, unit='s')
        new = cs[(cs.time < t_ev) & (cs.id != anss_id) & ~cs.id.isin(added)]
        if len(new):
            updater.append_events(new[['time', 'latitude', 'longitude', 'magnitude']])
            added.update(new.id)
        prior = updater.update(t_ev)
    inventory = inventory_of(anss_id)
    event = EPIC_locate_prelim.Event(lat=le.lat0.iloc[0], lon=le.lon0.iloc[0], time=t0, misfit_rms=0, misfit_ave=0,
                                     eventid=str(eventid), version=0)       # grid starts at EPIC's own starting point
    alerted = False
    capped = False
    lat = lon = None                                                        # EPIC's current location of this event
    for ver, tv in trig.groupby('ver'):                                     # versions in order; the grid migrates between searches
        g = tv.sort_values('order').reset_index(drop=True)                  # the version's final trigger block
        searches = le[le.ver == ver]                                        # EPIC's searches inside this version (one per added trigger)
        n_run = 0
        if searches.empty and lat is None:                                  # no L:E: line and nothing to carry over (not seen in the logs): one search with the whole block
            lat, lon = locate(event, g, prior, inventory)
            n_run = 1
        # (no L:E: line otherwise: EPIC ran no location in this version, so lat, lon stay those of the previous version)
        for sr in searches.itertuples():                                    # rule 4: one search per L:E: line
            if 'build' in RULES and sr.s != 3:                              # rule 6: event-build search, EPIC's own start instead of the previous solution
                event.lat, event.lon = sr.lat0, sr.lon0
            gs = g.iloc[:sr.nT]                                             # rule 4: the first nT triggers of the block
            if 'tterr999' in RULES:                                         # rule 8: leave out the trigger EPIC marked tterr = -999 in this search
                gs = parsing_tools.drop_tterr999(gs, drops.get((eventid, ver, sr.nT)))
            if 'cluster' in RULES:                                          # rule 7: a station cluster counts once
                gs = parsing_tools.cluster_rule(gs, lab, sr.s)
            lat, lon = locate(event, gs, prior, inventory)                  # the last search of the version is the version's location
            n_run += 1
            if sr.nT >= MAX_TRIGS:                                          # rule 5: 10 triggers reached: no more searches for this event (later versions are not used)
                capped = True
                break
        if capped:
            g = g.iloc[:MAX_TRIGS]                                          # this version stops at the cap: location, magnitude and counts all use its first 10 triggers
        n_sta = g[['net', 'sta']].drop_duplicates().shape[0]
        alert = (not alerted) and n_sta >= ALERT_MIN_STATIONS               # first version with enough stations
        alerted |= alert
        e = ei.loc[ver] if ver in ei.index else None                        # the log's own solution, for comparison only; never used in the relocation
        rows.append(dict(anss_id=anss_id, eventid=eventid, ver=ver, nS=n_sta, nT=len(g), n_search=n_run, alert=alert,
                         epic_alerted=int(e.Ast == 1) if e is not None else 0,
                         lat=lat, lon=lon, mag=pd_mag(g, lat, lon),
                         usgs_lat=u.lat, usgs_lon=u.lon, usgs_mag=u.mag,
                         epic_lat=e.lat if e is not None else np.nan, epic_lon=e.lon if e is not None else np.nan,
                         epic_mag=e.mag if e is not None else np.nan))
        if capped:                                                          # the capped version is the event's last row; skip the remaining versions
            break
    if n_job % 25 == 0 or n_job == len(jobs):
        print(f'{RUN} {SEQUENCE}: {n_job}/{len(jobs)} events, {len(rows)} version rows', flush=True)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)                     # saved as it goes, so a crash keeps what was done

res = pd.DataFrame(rows)
res['loc_err_km'] = _haversine_km(res.usgs_lat.values, res.usgs_lon.values, res.lat.values, res.lon.values)
res['epic_err_km'] = _haversine_km(res.usgs_lat.values, res.usgs_lon.values, res.epic_lat.values, res.epic_lon.values)
res['mag_err'] = res.mag - res.usgs_mag
res.to_csv(OUT_CSV, index=False)

a = res[res.alert]
print(f'{res.anss_id.nunique()} events, {len(res)} version rows, {len(a)} events reach nS >= {ALERT_MIN_STATIONS}')
print(f'first version with >= {ALERT_MIN_STATIONS} stations: median location error {a.loc_err_km.median():.2f} km (the log, 50/25 grid: {a.epic_err_km.median():.2f} km), '
      f'median magnitude error {a.mag_err.median():+.2f}')
print('Saved', OUT_CSV)
