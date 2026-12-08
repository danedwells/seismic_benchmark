"""
Union of every channel inventory in data/channel_availability/ (per-event CA_benchmark_<anss_id>.dat, Ridgecrest, MTJ
and the log-constructed file) -> all_stations_available.dat, same column layout, one row per network.station.location.channel.
"""
from pathlib import Path
import pandas as pd

CH_DIR = Path(__file__).resolve().parents[1] / 'data' / 'channel_availability'
OUT_FILE = CH_DIR / 'all_stations_available.dat'
COLS = 'network station location channel latitude longitude elevation samplerate gain units'.split()

# *_constructed.dat goes last: its elevation / gain / units are placeholders, so any other file wins on duplicates
files = sorted((f for f in CH_DIR.glob('*.dat') if f != OUT_FILE), key=lambda f: (f.stem.endswith('_constructed'), f.name))
rows = [l.split() for f in files for l in f.read_text().splitlines() if l and not l.startswith('#')]
for r in rows:
    if len(r) == len(COLS) - 1:      # blank location code in some files
        r.insert(2, '--')
df = pd.DataFrame(rows, columns=COLS)
df = df.drop_duplicates(COLS[:4]).sort_values(COLS[:4])

with open(OUT_FILE, 'w') as f:
    f.write('# columns: ' + ' '.join(COLS) + '\n')
    df.to_csv(f, sep=' ', index=False, header=False)
print(f'{len(files)} files -> {len(df)} channels, {len(df.drop_duplicates(COLS[:2]))} stations -> {OUT_FILE}')
