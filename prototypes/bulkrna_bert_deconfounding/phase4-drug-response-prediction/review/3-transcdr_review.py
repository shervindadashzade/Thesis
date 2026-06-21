import pandas as pd

df = pd.read_csv(
    "storage/transcdr/data/GDSC/data_processed/CDR_n156813.txt", sep="\t", index_col=0
)
df.columns
