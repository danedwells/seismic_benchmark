"""
Alert table for one sequence: did each run alert, and should it have?

  Alerted      the run has a version with >= N_TRIGS stations where EPIC passes the event on (epic_alerted == 1, the Ast flag)
               AND the run's own magnitude is >= ALERT_MAG (the cut the ShakeAlert Decision Module applies after EPIC)
  Should have  the USGS magnitude is >= ALERT_MAG

Runs are read the same way as plot_paper_case_studies_comp.py: EPIC and Control from output/log_results_<SEQUENCE>_nS4.csv,
the ETAS re-run from output/<SEQUENCE>_station_masking.csv.  Both hold one row per event and version for the events whose
log matched a USGS event with M >= 3.5; events that never reach N_TRIGS stations are not in them and are not counted.
"""
#%%
import os
import warnings
from pathlib import Path
import pandas as pd


SEQUENCE = os.environ.get('SEQUENCE', 'Ridgecrest')     # 'MTJ' | 'Ridgecrest'
N_TRIGS = 4                                              # station count of the log results
ALERT_MAG = 4.5                                          # public alerts need M >= 4.5
OUT = Path(__file__).resolve().parent / 'output'

LABELS = {'epic': 'EPIC', 'control': 'Control', 'rerun': 'ETAS'}
PATHS = {'epic':    OUT / f'log_results_{SEQUENCE}_nS{N_TRIGS}.csv',
         'control': OUT / f'log_results_{SEQUENCE}_nS{N_TRIGS}.csv',
         'rerun':   OUT / f'{SEQUENCE}_station_masking.csv'}
RUN_NAMES = {'epic': 'epic', 'control': 'control', 'rerun': None}   # value of the 'run' column; None = file has one run only

#%% One row per event: alerted? should have alerted?
def load_events(which):
    """Table with one row per event (anss_id, usgs_mag, alerted, should_alert), or None if the results file is missing."""
    if not PATHS[which].exists():
        warnings.warn(f'{LABELS[which]}: results not found ({PATHS[which].name}); skipped')
        return None
    versions = pd.read_csv(PATHS[which])
    if RUN_NAMES[which] is not None:
        versions = versions[versions.run == RUN_NAMES[which]]
    versions = versions[versions.nS >= N_TRIGS]
    versions['alerts'] = (versions.epic_alerted == 1) & (versions.mag >= ALERT_MAG)   # no magnitude (NaN) gives False
    events = versions.drop_duplicates('anss_id')[['anss_id', 'usgs_mag']].reset_index(drop=True)
    events['alerted'] = events.anss_id.isin(versions[versions.alerts].anss_id)
    events['should_alert'] = events.usgs_mag >= ALERT_MAG
    return events

#%% 2x2 table per run and alert rule
for which in PATHS:
    events = load_events(which)
    if events is None:
        continue
    print(f'\n{LABELS[which]}  ({SEQUENCE}, {len(events)} events with >= {N_TRIGS} stations, USGS M >= 3.5)')
    table = pd.crosstab(events.should_alert, events.alerted).reindex(index=[True, False], columns=[True, False], fill_value=0)
    table.index = ['Should have alerted', 'Should not have alerted']
    table.columns = ['Alerted', 'Did not alert']
    print(table)
