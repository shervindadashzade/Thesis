from prototypes.bulkrna_bert_deconfounding.modules import (
    DrugCellLineDataModule,
    BulkRNACNVBertDrugModel,
)
from tqdm import tqdm
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error
import numpy as np
import lightning as L
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
import os
import torch


torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(False)

seed_everything(42, workers=True)
data_base_dir = "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start"
train_path = os.path.join(data_base_dir, "train.pt")
val_path = os.path.join(data_base_dir, "val.pt")
test_path = os.path.join(data_base_dir, "test.pt")


datamodule = DrugCellLineDataModule(
    train_path,
    val_path,
    test_path,
    predict_path=test_path,
    batch_size=1,
    num_workers=4,
)

checkpoint = "checkpoints/phase4-drug-response-warm-start/v2_best_val_loss_epoch=29_val_loss=1.4345.ckpt"

model = BulkRNACNVBertDrugModel.load_from_checkpoint(
    checkpoint, backbone_checkpoint=None
)


trainer = L.Trainer(
    accelerator="gpu",
    devices=[1],
    precision="bf16-mixed",
)

preds = trainer.predict(model, datamodule)
# %%
test_dataset = torch.load(test_path)
actual_ic50_list = []
pred_ic50_list = []
for i in tqdm(range(len(test_dataset))):
    actual_ic50 = test_dataset[i]["ic50"].to(torch.float32).tolist()
    pred_ic50 = preds[i]["ic50"].squeeze().to(torch.float32).tolist()
    actual_ic50_list.extend(actual_ic50)
    pred_ic50_list.extend(pred_ic50)
# %%

corr = pearsonr(actual_ic50_list, pred_ic50_list).statistic.item()
rmse = root_mean_squared_error(actual_ic50_list, pred_ic50_list)
print("rmse", rmse)
print("corr", corr)
# %%
