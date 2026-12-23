"""
bw_sq_prior_grid_stats.py -- does the bw_sq effect in the MTJ region depend on the resolution of the ETAS prior grid (0.05 vs 0.02 deg)?  (2026-12-18)

Reads the replays of rerun_ALL.py with PRIOR_SPACING set (California_Benchmark, RUN=rerun, the 43 events whose USGS location is inside EVENT_BOX, bw_sq = 2, 4, 8, 16, 32, bEPIC grids
g25_50 = 2 km and g100_50 = 0.5 km):
    output/rerun_ALL_California_Benchmark_rerun_<grid>_bw<N>_mtj_ps0.02.csv   prior grid 0.02 deg over PRIOR_BOX (the test)
    output/rerun_ALL_California_Benchmark_rerun_<grid>_bw<N>_mtj_ps0.05.csv   prior grid 0.05 deg over the same box (control: same cells as the whole-California prior)
    output/rerun_ALL_California_Benchmark_rerun_<grid>_bw<N>.csv              the whole-California 0.05 deg replay of the bw_sq sweep (reference for the control)
  A  control: box 0.05 must reproduce the whole-California 0.05 replay of the same events (else the box is too small / cuts a search).
  B  alert version (first version with >= 4 stations): error per bw at each prior spacing, Friedman test across bw.
  C  how far the solution moves with bw_sq at each spacing: alert-version solution at bw 2 vs bw 32, and every bw vs bw 4; events whose error changes by > 5 km across the sweep.
  D  paired change 0.02 - 0.05 per bw (error, km; negative = finer prior grid better), bootstrap 95 % CI over events (10,000 resamples, seed 0), Wilcoxon; solutions that move > 5 km.
  E  the events with the largest error range across bw at either spacing, error per bw at both.
N = 43 events: descriptive, p-values not corrected for multiple comparisons.
Run:  python bw_sq_prior_grid_stats.py        (python = myeq3.12)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon, friedmanchisquare

OUT = Path(__file__).resolve().parent / 'output'
GRIDS = {'2 km': 'g25_50', '0.5 km': 'g100_50'}
BWS = [2, 4, 8, 16, 32]
REF = 4
TOL, MOVED = 0.5, 5.0                               # km: no-change tolerance; "moved" threshold
rng = np.random.default_rng(0)

def hav(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))

def load(g, bw, tag=''):
    d = pd.read_csv(OUT / f'rerun_ALL_California_Benchmark_rerun_{g}_bw{bw}{tag}.csv')
    d['err'] = hav(d.usgs_lat, d.usgs_lon, d.lat, d.lon)
    return d

def boot_ci(x, f, n=10000):
    x = np.asarray(x)
    return np.percentile([f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)], [2.5, 97.5])

def paired(d):                                      # d = error(other) - error(reference) per event
    d = np.asarray(d)
    lo, hi = boot_ci(d, np.mean)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return f'mean {d.mean():+5.2f} [{lo:+5.2f}, {hi:+5.2f}]  median {np.median(d):+5.2f}  better {(d < -TOL).sum():2d} / worse {(d > TOL).sum():2d} / same {(np.abs(d) <= TOL).sum():2d}  Wilcoxon p = {p:.3f}'

SPACINGS = {'0.05': '_mtj_ps0.05', '0.02': '_mtj_ps0.02'}
for gname, g in GRIDS.items():
    R = {sp: {bw: load(g, bw, tag) for bw in BWS} for sp, tag in SPACINGS.items()}      # box replays: spacing -> bw -> all version rows
    W = {bw: load(g, bw) for bw in BWS}                                                  # whole-California 0.05 replays
    al = {sp: {bw: d[d.alert].set_index('anss_id') for bw, d in R[sp].items()} for sp in SPACINGS}
    ids = al['0.02'][REF].index
    assert all(al[sp][bw].index.equals(ids) for sp in SPACINGS for bw in BWS)
    print(f'\n{"=" * 30} bEPIC grid {gname} ({g}), {len(ids)} MTJ-region events {"=" * 30}')

    print('A  control: box 0.05 against the whole-California 0.05 replay (same events), alert version and all version rows')
    for bw in BWS:
        a = al['0.05'][bw]
        wa = W[bw][W[bw].alert].set_index('anss_id').reindex(ids)
        dist = hav(a.lat, a.lon, wa.lat, wa.lon)
        m = R['0.05'][bw].merge(W[bw], on=['anss_id', 'ver'], suffixes=('', '_w'))
        dv = hav(m.lat, m.lon, m.lat_w, m.lon_w)
        print(f'   bw {bw:>2}: alert versions that differ > 0.01 km: {(dist > 0.01).sum():2d} of {len(ids)} (max {dist.max():.2f} km);  all version rows: {(dv > 0.01).sum()} of {len(m)} differ')

    print('B  alert version: location error vs USGS (km)')
    for sp in SPACINGS:
        for bw in BWS:
            e = al[sp][bw].err
            print(f'   prior {sp}  bw {bw:>2}  median {e.median():5.2f}  mean {e.mean():5.2f}  90th pct {e.quantile(.9):5.2f}  within 10 km {(e <= 10).mean():.0%}')
        stat, p = friedmanchisquare(*[al[sp][b].err.values for b in BWS])
        print(f'   prior {sp}  Friedman across bw: chi2 = {stat:.2f}, p = {p:.3f}')

    print(f'C  how much does bw_sq move the solution?  (alert version; solution distance in km, error range = max - min error over the five bw)')
    for sp in SPACINGS:
        a = al[sp]
        d_2_32 = hav(a[2].lat, a[2].lon, a[32].lat, a[32].lon)
        rng_err = pd.concat([a[b].err for b in BWS], axis=1).pipe(lambda x: x.max(axis=1) - x.min(axis=1))
        vs4 = {b: (hav(a[b].lat, a[b].lon, a[REF].lat, a[REF].lon) > MOVED).sum() for b in BWS if b != REF}
        print(f'   prior {sp}: solution at bw 2 vs bw 32 more than {MOVED:g} km apart in {(d_2_32 > MOVED).sum()} events (mean {d_2_32.mean():.2f} km);  error range over bw > {MOVED:g} km in {(rng_err > MOVED).sum()} events;  '
              f'moved > {MOVED:g} km vs bw {REF}: ' + ', '.join(f'bw {b}: {n}' for b, n in vs4.items()))

    print('D  paired change in error, prior 0.02 minus prior 0.05 (negative = finer prior grid better)')
    for bw in BWS:
        d = (al['0.02'][bw].err - al['0.05'][bw].err).values
        mv = (hav(al['0.02'][bw].lat, al['0.02'][bw].lon, al['0.05'][bw].lat, al['0.05'][bw].lon) > MOVED).sum()
        print(f'   bw {bw:>2}: {paired(d)}   solutions moved > {MOVED:g} km: {mv}')
    d_all = np.concatenate([(al['0.02'][bw].err - al['0.05'][bw].err).values for bw in BWS])
    print(f'   all five bw pooled ({len(d_all)} event-bw pairs, not independent): mean {d_all.mean():+.2f} km, better {(d_all < -TOL).sum()} / worse {(d_all > TOL).sum()}')

    print(f'E  events whose error range over bw exceeds {MOVED:g} km at either spacing: error (km) at bw ' + ' / '.join(map(str, BWS)))
    rows = []
    for k in ids:
        r = {sp: [al[sp][b].err[k] for b in BWS] for sp in SPACINGS}
        if max(max(v) - min(v) for v in r.values()) > MOVED:
            u = al['0.02'][REF].loc[k]
            rows.append((k, u.usgs_mag, r['0.05'], r['0.02']))
    for k, m, a05, a02 in sorted(rows, key=lambda t: -max(max(t[2]) - min(t[2]), max(t[3]) - min(t[3]))):
        print(f'   {k}  M{m:.1f}   0.05: ' + ' '.join(f'{x:5.1f}' for x in a05) + '    0.02: ' + ' '.join(f'{x:5.1f}' for x in a02))
