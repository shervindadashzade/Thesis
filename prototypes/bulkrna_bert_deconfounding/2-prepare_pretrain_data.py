from scipy.stats import spearmanr
import pandas as pd
import numpy as np
from tqdm import tqdm
import os

data_path = "prototypes/bulkrna_bert_deconfounding/data"

# prepare tcga data dataframe for bulkrna_bert
tcga_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/rna_data.csv"
)

bulkrna_bert_ref_genes = pd.read_csv("bulkrna_bert/data/tcga_sample.csv").columns[:-1]

tcga_genes = np.array(list(map(lambda x: x.split('.')[0],tcga_rna_data.columns[1:])))
tcga_expressions = tcga_rna_data.iloc[:,1:].values
tcga_gene_exp_sum = tcga_expressions.sum(axis=0)


#%%
tcga_expressions_bulkrna = np.zeros((tcga_expressions.shape[0], len(bulkrna_bert_ref_genes)))
for i,gene_id in enumerate(bulkrna_bert_ref_genes):
    indices = np.where(tcga_genes == gene_id)[0]
    index = indices[np.argmax(tcga_gene_exp_sum[indices])]
    print(gene_id, tcga_genes[index])
    tcga_expressions_bulkrna[:,i] = tcga_expressions[:, index]
#%%

tcga_expressions_bulkrna_df = pd.DataFrame(tcga_expressions_bulkrna, columns=bulkrna_bert_ref_genes)
tcga_expressions_bulkrna_df.insert(0, 'identifier', tcga_rna_data["identifier"])
tcga_expressions_bulkrna_df

tcga_expressions_bulkrna_df.to_csv(os.path.join(data_path, "TCGA","rna_bulkrna_bert_data.csv"), index=False)


## prepare gdsc data
gdsc_rna_data = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/passport_rna_data.csv")

gdsc_genes = list(gdsc_rna_data.columns[1:])
gdsc_expressions = gdsc_rna_data.iloc[:,1:].values

#%%
gdsc_expressions_bulkrna = np.zeros((gdsc_expressions.shape[0], len(bulkrna_bert_ref_genes)))
for i,gene_name in enumerate(bulkrna_bert_ref_genes):
    if gene_name in gdsc_genes:
        gdsc_index = gdsc_genes.index(gene_name)
        gdsc_expressions_bulkrna[:, i] = gdsc_expressions[:, gdsc_index]
    else:
        print(f"{gene_name} not in GDSC")

gdsc_expressions_bulkrna_df = pd.DataFrame(gdsc_expressions_bulkrna, columns=bulkrna_bert_ref_genes)
gdsc_expressions_bulkrna_df.insert(0, "identifier", gdsc_rna_data['sanger_id'])

gdsc_expressions_bulkrna_df.to_csv(os.path.join(data_path, "GDSC","rna_bulkrna_bert_data.csv"), index=False)
#%%
## prepare ccle data
ccle_rna_data = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/CCLE/rna_data.csv")

ccle_genes = list(ccle_rna_data.columns[2:])
ccle_expressions = ccle_rna_data.iloc[:,2:].values

#%%
c = 0
ccle_expressions_bulkrna = np.zeros((ccle_expressions.shape[0], len(bulkrna_bert_ref_genes)))
for i,gene_name in enumerate(bulkrna_bert_ref_genes):
    if gene_name in ccle_genes:
        ccle_index = ccle_genes.index(gene_name)
        ccle_expressions_bulkrna[:, i] = ccle_expressions[:, ccle_index]
        print(f"{gene_name} not in CCLE")
    else:
        c+=1
print(c)
#%%
ccle_expressions_bulkrna_df = pd.DataFrame(ccle_expressions_bulkrna, columns=bulkrna_bert_ref_genes)
ccle_expressions_bulkrna_df.insert(0, "identifier", ccle_rna_data['identifier'])
ccle_expressions_bulkrna_df.insert(0, "model_id", ccle_rna_data['model_id'])

ccle_expressions_bulkrna_df.to_csv(os.path.join(data_path, "CCLE","rna_bulkrna_bert_data.csv"), index=False)
#%%
common_sanger_ids = set(ccle_expressions_bulkrna_df["identifier"]).intersection(gdsc_expressions_bulkrna_df['identifier'])
sampled_sanger_id = list(common_sanger_ids)[0]

gdsc_index = list(gdsc_rna_data['sanger_id']).index(sampled_sanger_id)
ccle_index = list(ccle_rna_data['identifier']).index(sampled_sanger_id)


ccle_sample = ccle_expressions_bulkrna[ccle_index, :]
gdsc_sample = gdsc_expressions_bulkrna[gdsc_index, :]


#%%
rho, _ = spearmanr(ccle_sample, gdsc_sample)
print(rho)
