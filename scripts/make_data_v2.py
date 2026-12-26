"""Data v2: drop the articles whose text already appears, ignoring spacing.

python scripts/make_data_v2.py data/raw/bbc-text.csv
"""

import sys

import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path)
duplicated = df["text"].str.split().str.join(" ").duplicated()
df[~duplicated].to_csv(path, index=False)
print(f"{len(df)} articles -> {(~duplicated).sum()} ({duplicated.sum()} duplicates removed)")
