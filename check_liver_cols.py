# check_liver_cols.py
import pandas as pd
import os

# Find the CSV automatically
for root, dirs, files in os.walk("data/liver_cirrhosis"):
    for file in files:
        if file.endswith(".csv"):
            path = os.path.join(root, file)
            print("Found:", path)
            df = pd.read_csv(path)
            print(df.columns.tolist())
            print(df.head(2))
            print("Target values:", df["Stage"].unique())