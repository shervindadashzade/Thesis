import pandas as pd


df = pd.read_csv("storage/CCLE/Model.csv")


df.columns


df["OncotreePrimaryDisease"].unique()
