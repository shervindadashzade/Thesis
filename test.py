import pandas as pd

ccle_rna_data = pd.read_csv("bulkrna_bert/data/ccle_all_log2p1.csv", index_col=0)

ccle_rna_data


gdsc_rna_data = pd.read_csv("bulkrna_bert/data/gdsc_all.csv", index_col=0)

gdsc_rna_data


a = pd.read_csv("storage/CCLE/Model.csv")
a.columns


c = set(a["SangerModelID"])
len(c)


b = set(a["COSMICID"].astype("string"))
len(b)
