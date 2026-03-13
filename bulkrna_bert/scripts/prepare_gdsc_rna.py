import pandas as pd
import torch
import numpy as np

# %%
csv_path = "storage/GDSC/rna_seq_passports/rnaseq_merged_rsem_tpm_20250922.csv"


df = pd.read_csv(csv_path)
df
# %%
sanger_ids = df.columns[3:]
model_names = df.iloc[0, :][3:]
df = df.iloc[3:, :]
# %%
# rows are genes and columns are samples
expressions = df.iloc[:, 3:].values

expressions = expressions.astype(np.float32)
expressions = np.nan_to_num(expressions, nan=0.0)


ref_gene_ids = pd.read_csv("bulkrna_bert/data/tcga_sample.csv").columns[:-1].tolist()

gdsc_genes = df.iloc[:, 1].tolist()
# %%
expression_values = np.zeros((len(ref_gene_ids), len(model_names)))
for idx, gene in enumerate(ref_gene_ids):
    if gene not in gdsc_genes:
        continue
    gene_idx = gdsc_genes.index(gene)
    expression_values[idx, :] = expressions[gene_idx, :]
# %%

gdsc_expression = pd.DataFrame(data=expression_values.T, columns=ref_gene_ids)
gdsc_expression["identifier"] = sanger_ids.values.tolist()

model_info = pd.read_excel(
    "storage/GDSC/Cell_Lines_Details.xlsx", sheet_name="Cell line details"
)

# %%
df
# check integrity
c = 0
for model in model_names:
    if model not in model_info["Sample Name"].values:
        print(model)
        c += 1
print(c)
# %%

gdsc_expression.to_csv("bulkrna_bert/data/gdsc_all.csv")

gdsc_expression = pd.read_csv("bulkrna_bert/data/gdsc_all.csv", index_col=0)

gdsc_expression["identifier"].value_counts()

gdsc_expression = gdsc_expression.values[:, :-1].astype(np.float32)

gdsc_expression.max()

gdsc_log10p1_expression = gdsc_expression / np.log2(10)


from bulkrna_bert.tokenizer import BinnedOmicTokenizer

repo = "InstaDeepAI/BulkRNABert"
tokenizer = BinnedOmicTokenizer.from_pretrained(repo)
tokenizer.normalization_factor = tokenizer.normalization_factor + 0.001


input_ids = tokenizer.batch_encode_plus(gdsc_log10p1_expression, return_tensors="pt")[
    "input_ids"
]


torch.save(input_ids, "bulkrna_bert/data/gdsc_input_ids.pt")
