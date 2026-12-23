"""
bw_sq_stats.py -- does the smoothing of the ETAS background (bw_sq) change the California replay?  (2026-12-17)

Reads output/rerun_ALL_California_Benchmark_rerun_<grid>_bw<N>.csv for N = 2, 4, 8, 16, 32 and grid g25_50 (2 km) / g100_50 (0.5 km): rerun_ALL.py with BW_SQ=<N>, i.e. a fresh ETAS
inversion per value (preparation_scripts/build_bw_sq_sweep_california.py).  Same events, versions and triggers in every file, only the prior differs.  References: Control (KDE
prior) and EPIC (no prior) at the same grid, and the OLD bw 4 inversion (rerun_ALL_California_Benchmark_rerun_<grid>.csv, pre 2026-08-27 etas_2 code).
Paired per-event differences vs bw 4 (the current default), negative = larger/smaller bw better than bw 4; bootstrap 95 % CI over events (10,000 resamples, seed 0), Wilcoxon.
  A  alert version (first version with >= 4 stations): error per bw and references, Friedman test across the five bw, paired differences vs bw 4.
     PRIMARY comparison (stated before looking): median and mean error vs bw 4 at 2 km.  Everything else is exploratory, p-values are not corrected for multiple comparisons.
  B  every version with >= 4 stations: per event the mean paired difference, then the same tests over events.
  C  alert version by USGS magnitude.
  D  how far solutions move relative to bw 4 (alert version; all versions with a grid search).
  E  grid interaction: per bw, the paired change 0.5 km - 2 km.
  F  new bw 4 inversion against the OLD one (did the etas_2 changes of 2026-08-27 matter?).
Run:  python bw_sq_stats.py        (python = myeq3.12)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon, friedmanchisquare

OUT = Path(__file__).resolve().parent / 'output'
GRIDS = {'2 km': 'g25_50', '0.5 km': 'g100_50'}
BWS = [2, 4, 8, 16, 32]
REF = 4                                                                    # reference bw_sq
TOL = 0.5                                                                  # km: a change smaller than this counts as no change
rng = np.random.default_rng(0)


def hav(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))

def load(name):
    d = pd.read_csv(OUT / f'rerun_ALL_California_Benchmark_{name}.csv')
    d['err'] = hav(d.usgs_lat, d.usgs_lon, d.lat, d.lon)
    return d

def boot_ci(x, f, n=10000):                         # 95 % bootstrap CI of f(x) over the rows of x (events)
    x = np.asarray(x)
    return np.percentile([f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)], [2.5, 97.5])

def paired(d):                                      # d = error(other) - error(reference) per event (km)
    d = np.asarray(d)
    lo_m, hi_m = boot_ci(d, np.mean)
    lo_d, hi_d = boot_ci(d, np.median)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return (f'mean {d.mean():+5.2f} [{lo_m:+5.2f}, {hi_m:+5.2f}]  median {np.median(d):+5.2f} [{lo_d:+5.2f}, {hi_d:+5.2f}]  '
            f'better {(d < -TOL).sum():3d} / worse {(d > TOL).sum():3d} / same {(np.abs(d) <= TOL).sum():3d}  Wilcoxon p = {p:.3f}')

ALERT = {}                                          # grid -> bw -> alert-version rows, for section E
for gname, g in GRIDS.items():
    D = {bw: load(f'rerun_{g}_bw{bw}') for bw in BWS}
    base = D[REF]
    assert all(D[b][['anss_id', 'ver']].equals(base[['anss_id', 'ver']]) for b in BWS)           # identical event / version rows
    al = {b: d[d.alert].set_index('anss_id') for b, d in D.items()}
    ALERT[gname] = al
    ids = al[REF].index
    print(f'\n{"=" * 30} ETAS, grid {gname} ({g}), {len(ids)} events {"=" * 30}')

    # A: alert version
    print(f'A  alert version: location error vs USGS (km); paired differences vs bw {REF} (km, 95 % bootstrap CI in brackets)')
    rows = [(f'bw {b:>2}', al[b].err) for b in BWS]
    for name, f in [('Control (KDE)', f'control_{g}'), ('EPIC (no prior)', f'epic_{g}')]:
        r = load(f)
        rows.append((name, r[r.alert].set_index('anss_id').err.reindex(ids)))
    for name, e in rows:
        e = e.dropna()                                   # references cover fewer events; shares are of the events they have
        n = len(e)
        print(f'   {name:16s} n {n:3d}  median {e.median():5.2f}  mean {e.mean():5.2f}  75th pct {e.quantile(.75):5.2f}  90th pct {e.quantile(.9):5.2f}   '
              f'within 10 km: {(e <= 10).mean():.0%}   within 20 km: {(e <= 20).mean():.0%}')
    stat, p = friedmanchisquare(*[al[b].err.values for b in BWS])
    print(f'   Friedman test across the five bw: chi2 = {stat:.2f}, p = {p:.3f}')
    for b in BWS:
        if b != REF:
            print(f'   bw {b:>2} - bw {REF}  ' + paired((al[b].err - al[REF].err).values))

    # B: all versions with >= 4 stations, per-event mean difference
    print(f'B  all versions with >= 4 stations, per-event mean of the paired difference vs bw {REF}')
    for b in BWS:
        if b != REF:
            x = pd.DataFrame({'anss_id': base.anss_id, 'd': D[b].err - base.err, 'nS': base.nS})
            x = x[x.nS >= 4].groupby('anss_id').d.mean()
            print(f'   bw {b:>2} - bw {REF}  ({len(x)} events) ' + paired(x.values))

    # C: by magnitude (alert version)
    print(f'C  alert version by magnitude: median paired difference vs bw {REF} (km); n in brackets; median error at bw {REF}')
    m = al[REF].usgs_mag
    for name, sel in [('M < 4', m < 4), ('M 4-5', (m >= 4) & (m < 5)), ('M >= 5', m >= 5)]:
        i = m.index[sel]
        if len(i) < 5:
            print(f'   {name:7s} n = {len(i):2d}   (too few events)')
            continue
        print(f'   {name:7s} n = {len(i):3d}   ' + '   '.join(f'bw {b}: {np.median((al[b].err - al[REF].err)[i]):+5.2f}' for b in BWS if b != REF) +
              f'   (median error at bw {REF}: {al[REF].err[i].median():.2f} km)')

    # D: how far solutions move relative to bw 4
    gs = base.nS >= 3
    print(f'D  distance of the solution from the bw {REF} solution: alert version (events moved > 5 / > 10 km) and all {int(gs.sum())} versions with a grid search (> 10 km)')
    for b in BWS:
        if b != REF:
            a = hav(al[b].lat, al[b].lon, al[REF].lat, al[REF].lon)
            v = hav(D[b].lat, D[b].lon, base.lat, base.lon)[gs]
            print(f'   bw {b:>2}  alert: {int((a > 5).sum()):3d} / {int((a > 10).sum()):3d} events   all versions: {int((v > 10).sum()):4d} ({(v > 10).mean():.1%})')

    # F: new bw 4 inversion against the old one
    old = load(f'rerun_{g}')
    if old[['anss_id', 'ver']].equals(base[['anss_id', 'ver']]):
        v = hav(old.lat, old.lon, base.lat, base.lon)[gs]
        oa = old[old.alert].set_index('anss_id').err
        print(f'F  new bw 4 inversion vs the old one ({int(gs.sum())} versions with a grid search): differ > 0.01 km in {int((v > 0.01).sum())}, > 1 km in {int((v > 1).sum())}, '
              f'> 10 km in {int((v > 10).sum())}; alert-version median error old {oa.median():.2f} / new {al[REF].err.median():.2f} km, mean {oa.mean():.2f} / {al[REF].err.mean():.2f} km')
    else:
        print('F  old bw 4 file has different (event, version) rows; not compared')

# E: grid interaction
print(f'\n{"=" * 30} E  grid interaction: paired change 0.5 km - 2 km per bw (alert version) {"=" * 30}')
for b in BWS:
    print(f'   bw {b:>2}  ' + paired((ALERT['0.5 km'][b].err - ALERT['2 km'][b].err).values))
