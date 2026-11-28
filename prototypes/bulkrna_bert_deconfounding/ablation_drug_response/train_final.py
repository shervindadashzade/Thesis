from prototypes.bulkrna_bert_deconfounding.ablation_drug_response.models import (
    DrugResponseLightningModule,
    DrugResponseInteractionModel,
)

from prototypes.bulkrna_bert_deconfounding.ablation_drug_response.dataset import (
    DrugResponseDataModule,
)
import lightning as L
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
import os
import torch


def main():
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)

    seed_everything(42, workers=True)
    data_base_dir = "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/final_train_regression"
    checkpoint_base_dir = (
        "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/runs"
    )

    train_path = os.path.join(data_base_dir, "train.txt")
    val_path = os.path.join(data_base_dir, "val.txt")
    test_path = os.path.join(data_base_dir, "val.txt")

    datamodule = DrugResponseDataModule(
        train_path,
        val_path,
        test_path,
        batch_size=64,
        num_workers=0,
    )

    model = DrugResponseInteractionModel(dropout=0.3)

    module = DrugResponseLightningModule(model, learning_rate=1e-3, weight_decay=1e-3)

    experiment_name = "final_run"
    checkpoint_dir = os.path.join(checkpoint_base_dir, experiment_name)

    tf_logger = TensorBoardLogger(
        save_dir=os.path.join(checkpoint_base_dir, "logs"), name=experiment_name
    )

    best_val_loss_cb = ModelCheckpoint(
        checkpoint_dir,
        "best_loss_{epoch}_{val_loss:.4f}",
        "val_loss",
        save_last=True,
    )

    trainer = L.Trainer(
        accelerator="gpu",
        devices=[0],
        precision="32-true",
        max_epochs=500,
        log_every_n_steps=1,
        # gradient_clip_val=1,
        deterministic=True,
        logger=tf_logger,
        callbacks=[
            best_val_loss_cb,
        ],
        check_val_every_n_epoch=1,
    )

    trainer.fit(module, datamodule)


if __name__ == "__main__":
    main()
