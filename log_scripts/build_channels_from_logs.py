"""
Build a channel inventory ({SEQUENCE}_channels_constructed.dat) from the E:I:T: trigger lines of all EPIC logs of one
scenario, in the same column layout as data/channel_availability/MTJ_channels.dat.  Only what the logs carry is filled:
network station location channel latitude longitude; elevation = 0, samplerate = sps, gain = 0, units = NA (not in the logs).
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import parsing_tools

SEQUENCE = 'California_Benchmark'      # 'California_Benchmark' | 'Ridgecrest' | 'MTJ'
LOG_DIR = ROOT / 'log_files' / f'{SEQUENCE}-selected' / f'{SEQUENCE}_sigma_and_prior' / 'epic'
MERGE_EXISTING = True                # also include every *channels.dat already in the folder (their metadata wins on duplicates)
OUT_FILE = ROOT / 'data' / 'channel_availability' / f'{SEQUENCE}_channels_constructed.dat'

rows = set()
for p in sorted(LOG_DIR.glob('*.log')):
    hdr = None
    for f in parsing_tools._lines(p, '| INFO | E:I:T:'):
        if f and f[0] == 'H:':
            hdr = hdr or f[1:]
        elif hdr and len(f) >= len(hdr) and f[0].lstrip('-').isdigit():
            r = dict(zip(hdr, f))
            rows.add((r['net'], r['sta'], r['loc'], r['chan'], r['lat'], r['lon'], r['sps']))

df = pd.DataFrame(sorted(rows), columns=['network', 'station', 'location', 'channel', 'latitude', 'longitude', 'samplerate'])
df['elevation'], df['gain'], df['units'] = 0.0, 0, 'NA'
df = df[['network', 'station', 'location', 'channel', 'latitude', 'longitude', 'elevation', 'samplerate', 'gain', 'units']]
if MERGE_EXISTING:
    COLS = list(df.columns)
    existing = [pd.read_csv(f, sep=r'\s+', comment='#', names=COLS, dtype=str, keep_default_na=False)
                for f in sorted(OUT_FILE.parent.glob('*channels.dat'))]    # '*channels.dat' skips *_constructed.dat
    df = pd.concat(existing + [df.astype(str)], ignore_index=True).drop_duplicates(['network', 'station', 'location', 'channel'])
    df = df.sort_values(['network', 'station', 'location', 'channel'])
with open(OUT_FILE, 'w') as fh:
    fh.write('# columns: network station location channel latitude longitude elevation samplerate gain units\n')
    df.to_csv(fh, sep=' ', header=False, index=False)
print(f'{len(df)} channels, {df[["network", "station"]].drop_duplicates().shape[0]} stations -> {OUT_FILE}')
