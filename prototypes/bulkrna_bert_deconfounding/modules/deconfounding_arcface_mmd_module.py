from torch.utils.data import dataset
from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_model import (
    BulkRNACNVBertConfig,
    BulkRNACNVBert,
)
from torchmetrics import MetricCollection, F1Score, Accuracy, Precision, Recall
import lightning as L
import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from prototypes.bulkrna_bert_deconfounding.modules.losses import mmd_loss
import torch.nn as nn
import math

ALLOWED_CANCER_TYPES = [
    "BLCA",
    "BRCA",
    "CESC",
    "COREAD",
    "ESCA",
    "GBM",
    "KIRC",
    "LAML",
    "LGG",
    "LIHC",
    "LUAD",
    "LUSC",
    "OV",
    "PAAD",
    "SKCM",
    "STAD",
    "THCA",
    "UCEC",
]


class ArcFaceHead(nn.Module):
    """
    Additive Angular Margin (ArcFace) classification head.

    Input embeddings must preferably be L2-normalized, although this module
    also normalizes them internally for safety.
    """

    def __init__(self, embedding_dim, num_classes, scale=30.0, margin=0.50):
        super().__init__()

        self.scale = scale
        self.margin = margin

        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels=None):
        """
        Parameters
        ----------
        embeddings : Tensor [B, D]
        labels : LongTensor [B], optional
            Class indices. If None, returns scaled cosine logits without margin.
        """
        embeddings = F.normalize(embeddings, p=2, dim=1)
        normalized_weight = F.normalize(self.weight, p=2, dim=1)

        cosine = F.linear(embeddings, normalized_weight)
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        if labels is None:
            return cosine * self.scale

        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp_min(1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m

        # Keep ArcFace numerically stable around theta + m > pi.
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(
            labels,
            num_classes=cosine.size(1),
        ).to(dtype=cosine.dtype)

        logits = one_hot * phi + (1.0 - one_hot) * cosine

        return logits * self.scale


class BulkRNACNVBertDeconfoundingArcFaceMMDCancerTypeAwareModel(L.LightningModule):
    def __init__(
        self,
        repo_name="InstaDeepAI/BulkRNABert",
        lr=1e-4,
        includes_gdsc=True,
        mmd_loss_lambda=1.0,
        arcface_loss_lambda=1.0,
        allowed_cancer_types=ALLOWED_CANCER_TYPES,
        arcface_scale=30.0,
        arcface_margin=0.50,
    ):
        super().__init__()

        self.repo_name = repo_name
        self.lr = lr
        self.embeddings = []
        self.includes_gdsc = includes_gdsc
        self.allowed_cancer_types = allowed_cancer_types

        self.config = BulkRNACNVBertConfig.from_pretrained(self.repo_name)
        self.config.embeddings_layers_to_save = (4,)
        self.model = BulkRNACNVBert(config=self.config)
        self.allowed_cancer_types = list(allowed_cancer_types)
        self.cancer_type_to_idx = {
            cancer_type: idx
            for idx, cancer_type in enumerate(self.allowed_cancer_types)
        }

        embedding_dim = self.config.embed_dim

        self.arcface_head = ArcFaceHead(
            embedding_dim=embedding_dim,
            num_classes=len(self.allowed_cancer_types),
            scale=arcface_scale,
            margin=arcface_margin,
        )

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
        self.arcface_loss_lambda = arcface_loss_lambda
        self.save_hyperparameters()

    # ------------------------------------------------
    # Weight loading
    # ------------------------------------------------

    def _pool_and_normalize_embeddings(self, backbone_outputs):
        """
        Converts token-level backbone output [B, L, D] into normalized
        sample-level embedding [B, D].

        Assumes backbone_forward returns a Tensor [B, L, D].
        """
        embeddings = backbone_outputs.mean(dim=1)
        return F.normalize(embeddings, p=2, dim=1)

    def _cancer_types_to_labels(self, cancer_types, device):
        """
        Converts a list of cancer type strings into ArcFace class labels.

        Cancer types not included in self.allowed_cancer_types receive -100
        and will be excluded from ArcFace loss.
        """
        labels = [
            self.cancer_type_to_idx.get(cancer_type, -100)
            for cancer_type in cancer_types
        ]

        return torch.tensor(
            labels,
            dtype=torch.long,
            device=device,
        )

    def _compute_domain_mmd_loss(self, normalized_embeddings, dataset_labels):
        """
        Computes mean pairwise MMD between available domains:

        TCGA <-> CCLE
        TCGA <-> GDSC
        CCLE <-> GDSC

        dataset_labels convention:
        0 -> TCGA
        1 -> CCLE
        2 -> GDSC
        """
        dataset_labels = dataset_labels.reshape(-1)

        domain_names = ["TCGA", "CCLE"]
        if self.includes_gdsc:
            domain_names.append("GDSC")

        domain_embeddings = {}

        for domain_idx, domain_name in enumerate(domain_names):
            mask = dataset_labels == domain_idx

            if mask.any():
                domain_embeddings[domain_name] = normalized_embeddings[mask]

        pair_losses = []

        if "TCGA" in domain_embeddings and "CCLE" in domain_embeddings:
            pair_losses.append(
                mmd_loss(
                    domain_embeddings["TCGA"],
                    domain_embeddings["CCLE"],
                )
            )

        if "TCGA" in domain_embeddings and "GDSC" in domain_embeddings:
            pair_losses.append(
                mmd_loss(
                    domain_embeddings["TCGA"],
                    domain_embeddings["GDSC"],
                )
            )

        if "CCLE" in domain_embeddings and "GDSC" in domain_embeddings:
            pair_losses.append(
                mmd_loss(
                    domain_embeddings["CCLE"],
                    domain_embeddings["GDSC"],
                )
            )

        if len(pair_losses) == 0:
            return torch.zeros(
                (),
                device=normalized_embeddings.device,
                dtype=normalized_embeddings.dtype,
            )

        return torch.stack(pair_losses).mean()

    def _compute_arcface_loss(self, normalized_embeddings, cancer_types):
        """
        Computes ArcFace loss only for samples whose cancer type belongs to
        allowed_cancer_types.
        """
        cancer_labels = self._cancer_types_to_labels(
            cancer_types=cancer_types,
            device=normalized_embeddings.device,
        )

        valid_mask = cancer_labels != -100

        if not valid_mask.any():
            zero_loss = torch.zeros(
                (),
                device=normalized_embeddings.device,
                dtype=normalized_embeddings.dtype,
            )
            return zero_loss, None, None

        valid_embeddings = normalized_embeddings[valid_mask]
        valid_labels = cancer_labels[valid_mask]

        arcface_logits = self.arcface_head(
            valid_embeddings,
            valid_labels,
        )

        arcface_loss = F.cross_entropy(
            arcface_logits,
            valid_labels,
        )

        return arcface_loss, arcface_logits, valid_labels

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
        # ==========================================================
        # 1. MLM ON MASKED RNA/CNV INPUTS
        # ==========================================================
        masked_rna_input_ids = batch["rna_input_ids"]
        masked_cnv_input_ids = batch["cnv_input_ids"]

        rna_labels = batch["rna_labels"]
        cnv_labels = batch["cnv_labels"]

        masked_out = self.forward(
            masked_rna_input_ids,
            masked_cnv_input_ids,
        )

        # RNA MLM loss
        rna_logits = masked_out["rna_logits"]

        rna_loss = self._masked_cross_entropy(
            rna_logits,
            rna_labels,
            label_smoothing=0.1,
        )

        # CNV MLM loss
        cnv_logits = masked_out["cnv_logits"]

        cnv_loss = self._masked_cross_entropy(
            cnv_logits,
            cnv_labels,
            label_smoothing=0.1,
        )

        mlm_loss = rna_loss + cnv_loss

        self.log(
            "train_rna_loss",
            rna_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=masked_rna_input_ids.size(0),
        )

        self.log(
            "train_cnv_loss",
            cnv_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=masked_rna_input_ids.size(0),
        )

        self.log(
            "train_mlm_loss",
            mlm_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=masked_rna_input_ids.size(0),
        )

        # ==========================================================
        # 2. UNMASKED INPUTS FOR DOMAIN ALIGNMENT AND CANCER TYPE
        # ==========================================================
        rna_input_ids_no_mask = batch["rna_input_ids_no_mask"]
        cnv_input_ids_no_mask = batch["cnv_input_ids_no_mask"]

        dataset_labels = batch["dataset_labels"].long()
        cancer_types = batch["cancer_types"]

        token_embeddings = self.backbone_forward(
            rna_input_ids_no_mask,
            cnv_input_ids_no_mask,
        )

        normalized_embeddings = self._pool_and_normalize_embeddings(
            token_embeddings,
        )

        # ==========================================================
        # 3. MMD AMONG TCGA, CCLE, AND GDSC
        # ==========================================================
        domain_mmd_loss = self._compute_domain_mmd_loss(
            normalized_embeddings=normalized_embeddings,
            dataset_labels=dataset_labels,
        )

        # ==========================================================
        # 4. ARCFACE CANCER-TYPE SUPERVISION
        # ==========================================================
        arcface_loss, arcface_logits, cancer_labels = self._compute_arcface_loss(
            normalized_embeddings=normalized_embeddings,
            cancer_types=cancer_types,
        )

        # ==========================================================
        # 5. TOTAL LOSS
        # ==========================================================
        loss = (
            mlm_loss
            + self.mmd_loss_lambda * domain_mmd_loss
            + self.arcface_loss_lambda * arcface_loss
        )

        self.log(
            "train_mmd_loss",
            domain_mmd_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=masked_rna_input_ids.size(0),
        )

        self.log(
            "train_arcface_loss",
            arcface_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=masked_rna_input_ids.size(0),
        )

        self.log(
            "train_loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=masked_rna_input_ids.size(0),
        )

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
