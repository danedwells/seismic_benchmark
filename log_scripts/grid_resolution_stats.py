"""
grid_resolution_stats.py -- does a finer search grid improve the replay statistically?  (2026-12-17)

Reads output/rerun_ALL_<SEQUENCE>_<run>_g25_50 / g50_50 / g100_50.csv (rerun_ALL.py at GridKm 50, GridSize 25 / 50 / 100 = 2 / 1 / 0.5 km spacing; same events, versions and triggers,
only the grid differs) and compares the location error against USGS, event by event (paired).
  A  alert version (first version with >= 4 stations), 38 events: error distribution per spacing, paired difference finer - 2 km (negative = finer is better),
     bootstrap 95 % CI over events, Wilcoxon signed-rank test, events better / worse by more than 0.5 km.
  B  every version with >= 4 stations: per event the mean paired difference over its versions, then the same tests over events (versions of one event are not independent).
  C  alert version split by USGS magnitude.
  D  self-consistency (needs no truth): distance of the 2 km and 1 km solutions from the 0.5 km solution, all versions with a grid search.
Run:  [SEQUENCE=MTJ|California_Benchmark] [RUNS=rerun,control,epic] python grid_resolution_stats.py        (python = myeq3.12; California only has the ETAS run, RUNS=rerun)
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

OUT = Path(__file__).resolve().parent / 'output'
SEQ = os.environ.get('SEQUENCE', 'MTJ')
RUNS = os.environ.get('RUNS', 'rerun,control,epic').split(',')
SP = {'2 km': 'g25_50', '1 km': 'g50_50', '0.5 km': 'g100_50'}
PAIRS = [('1 km', '2 km'), ('0.5 km', '2 km'), ('0.5 km', '1 km')]        # (finer, coarser)
TOL = 0.5                                                                  # km: a change smaller than this counts as no change
rng = np.random.default_rng(0)

def hav(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))

def boot_ci(x, f, n=10000):                         # 95 % bootstrap CI of f(x) over the rows of x (events)
    x = np.asarray(x)
    return np.percentile([f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)], [2.5, 97.5])

def paired(d):                                      # d = finer - coarser error per event (km)
    d = np.asarray(d)
    lo_m, hi_m = boot_ci(d, np.mean)
    lo_d, hi_d = boot_ci(d, np.median)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return (f'mean {d.mean():+5.2f} [{lo_m:+5.2f}, {hi_m:+5.2f}]  median {np.median(d):+5.2f} [{lo_d:+5.2f}, {hi_d:+5.2f}]  '
            f'better {(d < -TOL).sum():2d} / worse {(d > TOL).sum():2d} / same {(np.abs(d) <= TOL).sum():2d}  Wilcoxon p = {p:.2f}')

for run, label in [(r, l) for r, l in [('rerun', 'ETAS (dynamic ETAS prior + station mask)'), ('control', 'Control (KDE prior, sigma_s 1.0)'), ('epic', 'EPIC (no prior, sigma_s 1.0)')] if r in RUNS]:
    D = {k: pd.read_csv(OUT / f'rerun_ALL_{SEQ}_{run}_{v}.csv') for k, v in SP.items()}
    base = D['2 km']
    assert all(D[k][['anss_id', 'ver']].equals(base[['anss_id', 'ver']]) for k in D)            # identical event / version rows
    for k in D:
        D[k]['err'] = hav(D[k].usgs_lat, D[k].usgs_lon, D[k].lat, D[k].lon)
    print(f'\n{"=" * 30} {SEQ}: {label} {"=" * 30}')

    # A: alert version
    al = {k: d[d.alert].set_index('anss_id') for k, d in D.items()}
    print(f'A  alert version, {len(al["2 km"])} events: location error vs USGS (km)')
    for k, d in al.items():
        e = d.err
        print(f'   {k:7s} median {e.median():5.1f}  mean {e.mean():5.1f}  75th pct {e.quantile(.75):5.1f}  90th pct {e.quantile(.9):5.1f}   within 10 km: {(e <= 10).mean():.0%}   within 20 km: {(e <= 20).mean():.0%}')
    print('   paired difference in error, finer - coarser (km; 95 % bootstrap CI over events in brackets; negative = finer better)')
    for f, c in PAIRS:
        print(f'   {f:>6s} - {c:<5s} ' + paired((al[f].err - al[c].err).values))

    # B: all versions with >= 4 stations, per-event mean difference
    print('B  all versions with >= 4 stations, per-event mean of the paired difference')
    for f, c in PAIRS:
        x = pd.DataFrame({'anss_id': D[f].anss_id, 'd': D[f].err - D[c].err, 'nS': D[f].nS})
        x = x[x.nS >= 4].groupby('anss_id').d.mean()
        print(f'   {f:>6s} - {c:<5s} ({len(x)} events, {int((D[f].nS >= 4).sum())} versions) ' + paired(x.values))

    # C: by magnitude (alert version)
    print('C  alert version by magnitude: median paired difference, finer - 2 km (km)')
    m = al['2 km'].usgs_mag
    for name, sel in [('M < 4', m < 4), ('M 4-5', (m >= 4) & (m < 5)), ('M >= 5', m >= 5)]:
        ids = m.index[sel]
        if len(ids) < 5:
            print(f'   {name:7s} n = {len(ids):2d}   (too few events)')
            continue
        print(f'   {name:7s} n = {len(ids):2d}   1 km: {np.median((al["1 km"].err - al["2 km"].err)[ids]):+5.2f}   0.5 km: {np.median((al["0.5 km"].err - al["2 km"].err)[ids]):+5.2f}   '
              f'(median error at 2 km: {al["2 km"].err[ids].median():.1f} km)')

    # D: self-consistency, all versions with a grid search
    gs_rows = base.nS >= 3
    print(f'D  distance from the 0.5 km solution, {int(gs_rows.sum())} versions with a grid search')
    for k in ('2 km', '1 km'):
        dd = hav(D[k].lat, D[k].lon, D['0.5 km'].lat, D['0.5 km'].lon)[gs_rows]
        print(f'   {k:7s} median {np.median(dd):4.2f} km   90th pct {np.percentile(dd, 90):5.2f} km   > 3 km: {(dd > 3).mean():5.1%}   > 10 km: {int((dd > 10).sum())} versions')
