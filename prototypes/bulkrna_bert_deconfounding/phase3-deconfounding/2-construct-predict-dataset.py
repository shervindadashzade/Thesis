import torch
from tqdm import tqdm
import numpy as np
import pandas as pd
import torch
from prototypes.bulkrna_bert_deconfounding.modules import BinnedOmicTokenizer, REPO_NAME

gdsc_rna_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_rna_data.csv"
)

gdsc_cnv_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_cnv_data.csv"
)

gdsc_info = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/GDSC2.csv")
tcga_meta_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/meta_data.csv"
)

test_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/test_dataset.pt"
)


gdsc_info["TCGA_DESC"].unique()


tokenizer = BinnedOmicTokenizer.from_pretrained(REPO_NAME)


len(gdsc_rna_df["identifier"])
len(set(gdsc_rna_df["identifier"]))

len(gdsc_cnv_df["identifier"])
len(set(gdsc_cnv_df["identifier"]))


gdsc_rna_identifiers = gdsc_rna_df["identifier"].values
gdsc_cnv_identifiers = gdsc_cnv_df["identifier"].values

gdsc_identifiers = sorted(
    list(set(gdsc_rna_identifiers.tolist() + gdsc_cnv_identifiers.tolist()))
)

# %%
gdsc_rna_ids = tokenizer.batch_encode_plus(
    gdsc_rna_df.values[:, 1:], return_tensors="pt"
)["input_ids"]

gdsc_cnv_ids = torch.tensor((gdsc_cnv_df.values[:, 1:] + 2).astype(np.int8))
# %%
dataset_gdsc_rna_ids = []
dataset_gdsc_cnv_ids = []

RNA_MASK_ID = 65
CNV_MASK_ID = 5

for identifier in tqdm(gdsc_identifiers):
    rna_idx = np.where(gdsc_rna_identifiers == identifier)[0]
    if len(rna_idx) != 0:
        rna_idx = rna_idx[0]
        rna_ids = gdsc_rna_ids[rna_idx].reshape(1, -1)
    else:
        rna_ids = torch.ones((1, 19062), dtype=torch.int8) * RNA_MASK_ID

    cnv_idx = np.where(gdsc_cnv_identifiers == identifier)[0]
    if len(cnv_idx) != 0:
        cnv_idx = cnv_idx[0]
        cnv_ids = gdsc_cnv_ids[cnv_idx].reshape(1, -1)
    else:
        cnv_ids = torch.ones((1, 19062), dtype=torch.int8) * CNV_MASK_ID
    dataset_gdsc_rna_ids.append(rna_ids)
    dataset_gdsc_cnv_ids.append(cnv_ids)

# %%
dataset_gdsc_rna_ids = torch.cat(dataset_gdsc_rna_ids)
dataset_gdsc_cnv_ids = torch.cat(dataset_gdsc_cnv_ids)
# %%
tcga_indices = torch.where(test_dataset["dataset_labels"] == 0)[0]

tcga_rna_ids = test_dataset["rna_input_ids"][tcga_indices]
tcga_cnv_ids = test_dataset["cnv_input_ids"][tcga_indices]
tcga_identifiers = test_dataset["identifiers"][: len(tcga_indices)]

# %%
predict_dataset = {
    "rna_input_ids": torch.cat([tcga_rna_ids, dataset_gdsc_rna_ids]),
    "cnv_input_ids": torch.cat([tcga_cnv_ids, dataset_gdsc_cnv_ids]),
    "identifiers": tcga_identifiers + gdsc_identifiers,
    "dataset_labels": torch.cat(
        [torch.zeros(len(tcga_identifiers)), torch.ones(len(gdsc_identifiers))]
    ),
}
# %%
# adding cancer types
cancer_types = []
for identifier in tqdm(predict_dataset["identifiers"]):
    if identifier.startswith("TCGA"):
        cancer_type = tcga_meta_data[tcga_meta_data["patient_id"] == identifier][
            "cancer_type"
        ].values[0]
    else:
        cancer_type = gdsc_info[gdsc_info["SANGER_MODEL_ID"] == identifier][
            "TCGA_DESC"
        ].values[0]

        if isinstance(cancer_type, str):
            cancer_type = "TCGA-" + cancer_type
        else:
            cancer_type = "TCGA-UNCLASSIFIED"
    cancer_types.append(cancer_type)
# %%

predict_dataset["cancer_types"] = cancer_types

torch.save(
    predict_dataset,
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/predict_dataset.pt",
)
