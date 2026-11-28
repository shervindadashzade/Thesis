from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_model import (
    BulkRNACNVBertConfig,
    BulkRNACNVBert,
)
from torchmetrics import MetricCollection, F1Score, Accuracy, Precision, Recall
from torchmetrics.classification import BinaryAUROC
import lightning as L
import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from prototypes.bulkrna_bert_deconfounding.modules.losses import mmd_loss


class BulkRNACNVBertDeconfoundingMMDCancerTypeAwareModel(L.LightningModule):
    def __init__(
        self,
        repo_name="InstaDeepAI/BulkRNABert",
        lr=1e-4,
        includes_gdsc=False,
        mmd_loss_lambda=1.0,
    ):
        super().__init__()

        self.repo_name = repo_name
        self.lr = lr
        self.embeddings = []
        self.includes_gdsc = includes_gdsc

        self.config = BulkRNACNVBertConfig.from_pretrained(self.repo_name)
        self.config.embeddings_layers_to_save = (4,)
        self.model = BulkRNACNVBert(config=self.config)

        rna_metrics = {
            "F1": F1Score("multiclass", num_classes=66, average="weighted"),
            "Accuracy": Accuracy("multiclass", num_classes=66),
            "Precision": Precision("multiclass", num_classes=66, average="weighted"),
            "Recall": Recall("multiclass", num_classes=66, average="weighted"),
        }

        cnv_metrics = {
            "F1": F1Score("multiclass", num_classes=6, average="weighted"),
            "Accuracy": Accuracy("multiclass", num_classes=6),
            "Precision": Precision("multiclass", num_classes=6, average="weighted"),
            "Recall": Recall("multiclass", num_classes=6, average="weighted"),
        }

        modalities = ["rna", "cnv"]
        if self.includes_gdsc:
            datasets = ["TCGA", "CCLE", "GDSC", "ALL"]
        else:
            datasets = ["TCGA", "CCLE", "ALL"]

        metrics_by_modality = {
            "rna": rna_metrics,
            "cnv": cnv_metrics,
        }

        self.metrics = torch.nn.ModuleDict(
            {
                modality: torch.nn.ModuleDict(
                    {
                        ds: MetricCollection(
                            metrics_by_modality[modality],
                            prefix=f"{modality}_{ds}_",
                        )
                        for ds in datasets
                    }
                )
                for modality in modalities
            }
        )

        self.mmd_loss_lambda = mmd_loss_lambda
        self.save_hyperparameters()

    # ------------------------------------------------
    # Weight loading
    # ------------------------------------------------

    def load_from_bulkrna_checkpoint(self, path):
        ckpt = torch.load(path, map_location="cpu")
        state_dict = ckpt["state_dict"]

        new_state_dict = {}

        for k, v in state_dict.items():
            if k.startswith("model."):
                k = k[len("model.") :]

            if k.startswith("lm_head"):
                k = k.replace("lm_head", "rna_head")

            new_state_dict[k] = v

        missing, unexpected = self.model.load_state_dict(new_state_dict, strict=False)

        print("Loaded BulkRNABert weights")
        print("Missing keys:", missing)
        print("Unexpected keys:", unexpected)

    # ------------------------------------------------
    # Forward
    # ------------------------------------------------

    def forward(self, rna_input_ids, cnv_input_ids):
        return self.model(rna_input_ids, cnv_input_ids)

    def backbone_forward(self, rna_input_ids, cnv_input_ids):
        return self.model.backbone_forward(rna_input_ids, cnv_input_ids)

    # ------------------------------------------------
    # Optimizer
    # ------------------------------------------------

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def _masked_cross_entropy(self, logits, labels, label_smoothing=0.0):
        B, L, C = logits.shape

        logits = logits.reshape(-1, C)
        labels = labels.reshape(-1)

        valid_mask = labels != -100

        if valid_mask.sum() == 0:
            return torch.zeros([], device=logits.device)

        return F.cross_entropy(
            logits[valid_mask],
            labels[valid_mask],
            label_smoothing=label_smoothing,
        )

    # ------------------------------------------------
    # Shared metric computation
    # ------------------------------------------------

    def _compute_and_log_metrics(self, preds, labels, dataset_labels, modality):
        mask = labels != -100
        if mask.sum() == 0:
            return

        preds = preds[mask]
        labels = labels[mask]

        dataset_labels = dataset_labels.expand_as(mask)[mask]

        # dataset specific metrics
        datasets = ["TCGA", "CCLE"]
        if self.includes_gdsc:
            datasets += ["GDSC"]
        for ds_idx, ds_name in enumerate(datasets):
            ds_mask = dataset_labels == ds_idx
            if ds_mask.sum() == 0:
                continue

            ds_preds = preds[ds_mask]
            ds_labels = labels[ds_mask]

            metrics_out = self.metrics[modality][ds_name](ds_preds, ds_labels)
            self.log_dict(metrics_out)

        # global metrics
        metrics_out = self.metrics[modality]["ALL"](preds, labels)
        self.log_dict(metrics_out)

    # ------------------------------------------------
    # Training
    # ------------------------------------------------

    def training_step(self, batch, batch_idx):
        batch_mlm = batch["mlm"]
        rna_input_ids = batch_mlm["rna_input_ids"]
        cnv_input_ids = batch_mlm["cnv_input_ids"]
        rna_labels = batch_mlm["rna_labels"]
        cnv_labels = batch_mlm["cnv_labels"]
        # dataset_labels = batch["dataset_labels"]

        out = self.forward(rna_input_ids, cnv_input_ids)

        mlm_loss = 0
        # RNA loss
        rna_logits = out["rna_logits"]
        B, L, C = rna_logits.shape

        rna_loss = self._masked_cross_entropy(
            rna_logits,
            rna_labels,
            label_smoothing=0.1,
        )

        if (rna_labels != -100).any():
            self.log("train_rna_loss", rna_loss, prog_bar=True, on_step=True)
            mlm_loss += rna_loss

        # CNV loss
        cnv_logits = out["cnv_logits"]
        B, L, C = cnv_logits.shape

        cnv_loss = self._masked_cross_entropy(
            cnv_logits,
            cnv_labels,
            label_smoothing=0.1,
        )

        if (cnv_labels != -100).any():
            self.log("train_cnv_loss", cnv_loss, prog_bar=True, on_step=True)
            mlm_loss += cnv_loss

        self.log("train_mlm_loss", mlm_loss, prog_bar=True)

        # MMD Loss
        batch_mmd = batch["mmd"]
        rna_input_ids = batch_mmd["rna_input_ids"]
        cnv_input_ids = batch_mmd["cnv_input_ids"]

        embeddings = self.backbone_forward(rna_input_ids, cnv_input_ids).mean(dim=1)

        B = embeddings.shape[0]

        if B % 2 != 0:
            raise RuntimeError(f"MMD batch size must be even, got {B}")

        tcga_embeddings = embeddings[: B // 2, :]
        gdsc_embeddings = embeddings[B // 2 :, :]

        tcga_gdsc_mmd_loss = mmd_loss(tcga_embeddings, gdsc_embeddings)
        loss = mlm_loss + self.mmd_loss_lambda * tcga_gdsc_mmd_loss

        self.log("train_mmd_loss", tcga_gdsc_mmd_loss, prog_bar=True)
        self.log("train_loss", loss, prog_bar=True)

        return loss

    # ------------------------------------------------
    # Validation
    # ------------------------------------------------

    def validation_step(self, batch, batch_idx):
        rna_input_ids = batch["rna_input_ids"]
        cnv_input_ids = batch["cnv_input_ids"]
        rna_labels = batch["rna_labels"]
        cnv_labels = batch["cnv_labels"]
        dataset_labels = batch["dataset_labels"]

        out = self.forward(rna_input_ids, cnv_input_ids)

        # RNA
        rna_logits = out["rna_logits"]
        _, _, C = rna_logits.shape

        rna_preds = rna_logits.argmax(dim=-1)

        rna_loss = self._masked_cross_entropy(
            rna_logits,
            rna_labels,
        )

        if (rna_labels != -100).any():
            self.log("val_rna_loss", rna_loss, prog_bar=True)

        self._compute_and_log_metrics(
            rna_preds,
            rna_labels,
            dataset_labels,
            modality="rna",
        )

        # CNV
        cnv_logits = out["cnv_logits"]
        _, _, C = cnv_logits.shape

        cnv_preds = cnv_logits.argmax(dim=-1)

        cnv_loss = self._masked_cross_entropy(
            cnv_logits,
            cnv_labels,
        )

        if (cnv_labels != -100).any():
            self.log("val_cnv_loss", cnv_loss, prog_bar=True)

        self._compute_and_log_metrics(
            cnv_preds,
            cnv_labels,
            dataset_labels,
            modality="cnv",
        )

        return rna_loss + cnv_loss

    # ------------------------------------------------
    # Test
    # ------------------------------------------------

    def test_step(self, batch, batch_idx):
        rna_input_ids = batch["rna_input_ids"]
        cnv_input_ids = batch["cnv_input_ids"]
        rna_labels = batch["rna_labels"]
        cnv_labels = batch["cnv_labels"]
        dataset_labels = batch["dataset_labels"]

        out = self.forward(rna_input_ids, cnv_input_ids)

        # save embeddings
        embeddings = out["embeddings_4"].mean(dim=1)
        self.embeddings.append(embeddings.detach().cpu())

        # RNA
        rna_preds = out["rna_logits"].argmax(dim=-1)

        self._compute_and_log_metrics(
            rna_preds,
            rna_labels,
            dataset_labels,
            modality="rna",
        )

        # CNV
        cnv_preds = out["cnv_logits"].argmax(dim=-1)

        self._compute_and_log_metrics(
            cnv_preds,
            cnv_labels,
            dataset_labels,
            modality="cnv",
        )

    # ------------------------------------------------
    # Save embeddings
    # ------------------------------------------------

    def on_test_epoch_end(self):
        all_embeddings = torch.concat(self.embeddings, dim=0)
        torch.save(all_embeddings, "test_embeddings.pt")

        self.embeddings.clear()

    def predict_step(self, batch, batch_idx):
        rna_input_ids = batch["rna_input_ids"]
        cnv_input_ids = batch["cnv_input_ids"]

        out = self.forward(rna_input_ids, cnv_input_ids)

        rna_logits = out["rna_logits"]
        cnv_logits = out["cnv_logits"]

        embeddings = out["embeddings_4"].mean(dim=1)

        rna_preds = rna_logits.argmax(dim=-1)
        cnv_preds = cnv_logits.argmax(dim=-1)

        return {
            "rna_preds": rna_preds,
            "cnv_preds": cnv_preds,
            "embeddings": embeddings,
        }
