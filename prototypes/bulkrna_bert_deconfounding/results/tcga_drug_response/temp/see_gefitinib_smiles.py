import torch

drug_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/data/drug_data.pt"
)


drug_data.keys()

drug_data["names"].index("Gefitinib")
