import pandas as pd
import numpy as np

ccle_cnv = pd.read_csv("storage/CCLE/OmicsCNGeneWGS.csv", index_col=0)

ccle_data = ccle_cnv.iloc[:, 5:]

ccle_data.max().max()

ccle_data.min().min()

ccle_data.mean().mean()


def discretize_cn_ratio(x):
    if pd.isna(x):
        return float("nan")
    if x < 0.25:
        return 0
    elif x < 0.75:
        return 1
    elif x < 1.25:
        return 2
    elif x < 2.5:
        return 3
    else:
        return 4


cn_discrete = ccle_data.applymap(discretize_cn_ratio)


# %%
gdsc_cnv = pd.read_csv("storage/GDSC/cnv/WGS_purple_genes_cn_category_20250207.csv")

gdsc_cnv.iloc[3:, 1:]

subset = gdsc_cnv.iloc[3:, 1:]

set(subset.select_dtypes(include="object").values.ravel())
