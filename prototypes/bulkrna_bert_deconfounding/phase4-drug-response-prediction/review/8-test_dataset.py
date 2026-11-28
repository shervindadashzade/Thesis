from tqdm import tqdm
from prototypes.bulkrna_bert_deconfounding.modules import (
    DrugCellLineDataModuleV2,
    BulkRNACNVBertDrugModelV2,
)
import lightning as L
from lightning.pytorch import seed_everything
from prototypes.bulkrna_bert_deconfounding.modules.dataset import DrugCellLineDatasetV2
import os
import torch

data_base_dir = "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start_new_format"
train_path = os.path.join(data_base_dir, "train.pt")
val_path = os.path.join(data_base_dir, "val.pt")
test_path = os.path.join(data_base_dir, "test.pt")


datamodule = DrugCellLineDataModuleV2(
    train_path,
    val_path,
    test_path,
    predict_path=test_path,
    batch_size=16,
    num_workers=4,
)
# %%
test_dataset = DrugCellLineDatasetV2(test_path)

# %%
len(test_dataset.dataset)


# %%
d = torch.load(test_path, weights_only=False)

# %%
for i in tqdm(range(len(test_dataset))):
    sample = test_dataset[i]
    assert sample["rna_input_ids"].shape[0] == 19062
    assert sample["cnv_input_ids"].shape[0] == 19062
    assert sample["drug_embedding"].shape[0] == 768
    assert not torch.isnan(sample["rna_input_ids"]).any(), (
        f"NaN in rna_input_ids at index {i}"
    )
    assert not torch.isnan(sample["cnv_input_ids"]).any(), (
        f"NaN in cnv_input_ids at index {i}"
    )

# %%
