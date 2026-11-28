import argparse
from prototypes.bulkrna_bert_deconfounding.ablation_drug_response.models import (
    DrugResponseLightningModule,
    DrugResponseInteractionBinaryModel,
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


def main(args):
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)

    seed_everything(42, workers=True)
    data_base_dir = args.dataset_path
    checkpoint_base_dir = (
        "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/runs"
    )

    train_path = os.path.join(data_base_dir, "train.txt")
    val_path = os.path.join(data_base_dir, "val.txt")
    test_path = os.path.join(data_base_dir, "test.txt")

    datamodule = DrugResponseDataModule(
        train_path,
        val_path,
        test_path,
        batch_size=args.batch_size,
        num_workers=0,
    )

    model = DrugResponseInteractionBinaryModel(dropout=0.3)

    module = DrugResponseLightningModule(model, learning_rate=1e-3, weight_decay=1e-3)

    parts = data_base_dir.split("/")
    experiment_name = "/".join([parts[-2] + "_binary", parts[-1]])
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
        devices=[args.gpu_idx],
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
    parser = argparse.ArgumentParser(
        description="Train drug response prediction model."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to the dataset directory containing train.txt, val.txt and test.txt.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--gpu_idx",
        type=int,
        default=0,
    )

    args = parser.parse_args()
    main(args)
