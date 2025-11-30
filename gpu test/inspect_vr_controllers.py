import os
from glob import glob
import pandas as pd

BASE_DIR = r"F:\thesis\dataset\WhoIsAlyx\who-is-alyx"

# find one vr-controllers.csv somewhere in players/*/*/vr-controllers.csv
pattern = os.path.join(BASE_DIR, "players", "*", "*", "vr-controllers.csv")
files = glob(pattern)

print("Found vr-controllers.csv files:", len(files))
if not files:
    exit()

sample_path = files[0]
print("Sample file:", sample_path)

df = pd.read_csv(sample_path)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())
