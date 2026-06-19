from prototypes.bulkrna_bert_deconfounding.modules.dataset import DrugCellLineDataset


train_dataset = DrugCellLineDataset(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/train_dataset.pt"
)


sample = train_dataset[0]

sample["rna_input_ids"]
sample["cnv_input_ids"]

sample["drug_embeddings"]
sample["ic50"]

len(train_dataset)
