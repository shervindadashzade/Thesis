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


import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L

from torchmetrics import Accuracy, F1Score, Precision, Recall
from torchmetrics import MetricCollection


class BulkRNACNVBertDeconfoundingArcFaceMMDCancerTypeAwareModel(L.LightningModule):
    def __init__(
        self,
        repo_name="InstaDeepAI/BulkRNABert",
        lr=1e-4,
        includes_gdsc=True,
        mmd_loss_lambda=1.0,
        arcface_loss_lambda=1.0,
        reconstruction_loss_lambda=1.0,
        allowed_cancer_types=ALLOWED_CANCER_TYPES,
        arcface_scale=30.0,
        arcface_margin=0.50,
        latent_dim=128,
    ):
        super().__init__()

        self.repo_name = repo_name
        self.lr = lr
        self.includes_gdsc = includes_gdsc

        self.mmd_loss_lambda = mmd_loss_lambda
        self.arcface_loss_lambda = arcface_loss_lambda
        self.reconstruction_loss_lambda = reconstruction_loss_lambda

        self.allowed_cancer_types = list(allowed_cancer_types)

        # ============================================================
        # Backbone
        # ============================================================

        self.config = BulkRNACNVBertConfig.from_pretrained(self.repo_name)

        # We need the intermediate backbone representation.
        self.config.embeddings_layers_to_save = (4,)

        self.model = BulkRNACNVBert(config=self.config)

        embedding_dim = self.config.embed_dim

        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim

        # ============================================================
        # Cancer-type mapping
        # ============================================================

        self.cancer_type_to_idx = {
            cancer_type: idx
            for idx, cancer_type in enumerate(self.allowed_cancer_types)
        }

        # ============================================================
        # Domain adaptation encoder
        #
        # pooled backbone feature:
        #
        #       [B, D]
        #         ↓
        #      LayerNorm
        #         ↓
        #      Linear
        #         ↓
        #        GELU
        #         ↓
        #      LayerNorm
        #         ↓
        #      Linear
        #         ↓
        #       latent
        #
        # ============================================================

        self.encoder = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(
                embedding_dim,
                embedding_dim * 2,
            ),
            nn.GELU(),
            nn.LayerNorm(embedding_dim * 2),
            nn.Linear(
                embedding_dim * 2,
                latent_dim,
            ),
        )

        # ============================================================
        # Domain adaptation decoder
        #
        # latent [B, latent_dim]
        #       ↓
        #       D
        #
        # reconstructs the pooled backbone feature [B, embedding_dim]
        # ============================================================

        self.decoder = nn.Sequential(
            nn.Linear(
                latent_dim,
                embedding_dim * 2,
            ),
            nn.GELU(),
            nn.LayerNorm(embedding_dim * 2),
            nn.Linear(
                embedding_dim * 2,
                embedding_dim,
            ),
        )

        # ============================================================
        # ArcFace
        #
        # IMPORTANT:
        # ArcFace operates on the latent representation, not the
        # original backbone embedding.
        # ============================================================

        self.arcface_head = ArcFaceHead(
            embedding_dim=latent_dim,
            num_classes=len(self.allowed_cancer_types),
            scale=arcface_scale,
            margin=arcface_margin,
        )

        # ============================================================
        # MLM metrics
        # ============================================================

        rna_metrics = {
            "F1": F1Score(
                "multiclass",
                num_classes=66,
                average="weighted",
            ),
            "Accuracy": Accuracy(
                "multiclass",
                num_classes=66,
            ),
            "Precision": Precision(
                "multiclass",
                num_classes=66,
                average="weighted",
            ),
            "Recall": Recall(
                "multiclass",
                num_classes=66,
                average="weighted",
            ),
        }

        cnv_metrics = {
            "F1": F1Score(
                "multiclass",
                num_classes=6,
                average="weighted",
            ),
            "Accuracy": Accuracy(
                "multiclass",
                num_classes=6,
            ),
            "Precision": Precision(
                "multiclass",
                num_classes=6,
                average="weighted",
            ),
            "Recall": Recall(
                "multiclass",
                num_classes=6,
                average="weighted",
            ),
        }

        if self.includes_gdsc:
            datasets = [
                "TCGA",
                "CCLE",
                "GDSC",
                "ALL",
            ]
        else:
            datasets = [
                "TCGA",
                "CCLE",
                "ALL",
            ]

        metrics_by_modality = {
            "rna": rna_metrics,
            "cnv": cnv_metrics,
        }

        self.metrics = nn.ModuleDict(
            {
                modality: nn.ModuleDict(
                    {
                        dataset: MetricCollection(
                            metrics_by_modality[modality],
                            prefix=f"{modality}_{dataset}_",
                        )
                        for dataset in datasets
                    }
                )
                for modality in ["rna", "cnv"]
            }
        )

        self.save_hyperparameters()

    # ================================================================
    # Backbone
    # ================================================================

    def forward(
        self,
        rna_input_ids,
        cnv_input_ids,
    ):
        return self.model(
            rna_input_ids,
            cnv_input_ids,
        )

    def backbone_forward(
        self,
        rna_input_ids,
        cnv_input_ids,
    ):
        return self.model.backbone_forward(
            rna_input_ids,
            cnv_input_ids,
        )

    # ================================================================
    # Extract backbone features
    # ================================================================

    def _extract_backbone_features(
        self,
        backbone_outputs,
    ):
        """
        Returns token-level features with shape:

            [B, L, D]

        Depending on the implementation of BulkRNACNVBert.backbone_forward,
        the output may already be a Tensor or may be a dictionary containing
        embeddings_4.
        """

        if isinstance(backbone_outputs, torch.Tensor):
            return backbone_outputs

        if isinstance(backbone_outputs, dict):
            if "embeddings_4" in backbone_outputs:
                return backbone_outputs["embeddings_4"]

        if hasattr(backbone_outputs, "embeddings_4"):
            return backbone_outputs.embeddings_4

        raise TypeError(
            "Could not extract token-level backbone features. "
            "Expected Tensor or an object/dict containing 'embeddings_4'."
        )

    # ================================================================
    # Sample representation
    # ================================================================

    def _mean_pool_backbone_features(
        self,
        token_features,
    ):
        """
        token_features:
            [B, L, D]

        returns:
            [B, D]
        """

        return token_features.mean(dim=1)

    # ================================================================
    # Domain representation
    # ================================================================

    def _encode_sample_features(
        self,
        sample_features,
    ):
        """
        Maps pooled backbone representations:

            [B, D]

        to latent representations:

            [B, latent_dim]

        The latent representation is L2-normalized before being used
        by MMD and ArcFace.
        """

        latent = self.encoder(sample_features)

        normalized_latent = F.normalize(
            latent,
            p=2,
            dim=1,
        )

        return normalized_latent

    # ================================================================
    # Decoder
    # ================================================================

    def _decode_latent(
        self,
        normalized_latent,
    ):
        """
        Reconstructs the pooled backbone representation.
        """

        return self.decoder(normalized_latent)

    # ================================================================
    # Cancer type labels
    # ================================================================

    def _cancer_types_to_labels(
        self,
        cancer_types,
        device,
    ):
        labels = [
            self.cancer_type_to_idx.get(
                cancer_type,
                -100,
            )
            for cancer_type in cancer_types
        ]

        return torch.tensor(
            labels,
            dtype=torch.long,
            device=device,
        )

    # ================================================================
    # MMD
    # ================================================================

    def _compute_domain_mmd_loss(
        self,
        normalized_embeddings,
        dataset_labels,
    ):
        """
        Computes the mean pairwise MMD between available domains.

        Domain labels:

            0 -> TCGA
            1 -> CCLE
            2 -> GDSC
        """

        dataset_labels = dataset_labels.reshape(-1)

        domain_names = [
            "TCGA",
            "CCLE",
        ]

        if self.includes_gdsc:
            domain_names.append("GDSC")

        domain_embeddings = {}

        for domain_idx, domain_name in enumerate(domain_names):
            mask = dataset_labels == domain_idx

            if mask.any():
                domain_embeddings[domain_name] = normalized_embeddings[mask]

        pair_losses = []

        # TCGA <-> CCLE
        if "TCGA" in domain_embeddings and "CCLE" in domain_embeddings:
            pair_losses.append(
                mmd_loss(
                    domain_embeddings["TCGA"],
                    domain_embeddings["CCLE"],
                )
            )

        # TCGA <-> GDSC
        if "TCGA" in domain_embeddings and "GDSC" in domain_embeddings:
            pair_losses.append(
                mmd_loss(
                    domain_embeddings["TCGA"],
                    domain_embeddings["GDSC"],
                )
            )

        # CCLE <-> GDSC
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

    # ================================================================
    # ArcFace
    # ================================================================

    def _compute_arcface_loss(
        self,
        normalized_embeddings,
        cancer_types,
    ):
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

            return (
                zero_loss,
                None,
                None,
            )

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

        return (
            arcface_loss,
            arcface_logits,
            valid_labels,
        )

    # ================================================================
    # Reconstruction
    # ================================================================

    def _compute_reconstruction_loss(
        self,
        original_features,
        reconstructed_features,
    ):
        """
        Reconstruction is performed in the original backbone feature
        space rather than the normalized latent space.
        """

        return F.mse_loss(
            reconstructed_features,
            original_features,
        )

    # ================================================================
    # MLM loss
    # ================================================================

    def _masked_cross_entropy(
        self,
        logits,
        labels,
        label_smoothing=0.0,
    ):
        B, L, C = logits.shape

        logits = logits.reshape(
            -1,
            C,
        )

        labels = labels.reshape(
            -1,
        )

        valid_mask = labels != -100

        if valid_mask.sum() == 0:
            return torch.zeros(
                (),
                device=logits.device,
                dtype=logits.dtype,
            )

        return F.cross_entropy(
            logits[valid_mask],
            labels[valid_mask],
            label_smoothing=label_smoothing,
        )

    # ================================================================
    # Load pretrained BulkRNABert weights
    # ================================================================

    def load_from_bulkrna_checkpoint(
        self,
        path,
    ):
        ckpt = torch.load(
            path,
            map_location="cpu",
        )

        state_dict = ckpt["state_dict"]

        new_state_dict = {}

        for key, value in state_dict.items():
            if key.startswith("model."):
                key = key[len("model.") :]

            if key.startswith("lm_head"):
                key = key.replace(
                    "lm_head",
                    "rna_head",
                )

            new_state_dict[key] = value

        missing, unexpected = self.model.load_state_dict(
            new_state_dict,
            strict=False,
        )

        print("Loaded BulkRNABert weights")
        print("Missing keys:", missing)
        print("Unexpected keys:", unexpected)

    # ================================================================
    # Optimizer
    # ================================================================

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
        )

    # ================================================================
    # Metrics
    # ================================================================

    def _compute_and_log_metrics(
        self,
        preds,
        labels,
        dataset_labels,
        modality,
    ):
        mask = labels != -100

        if mask.sum() == 0:
            return

        preds = preds[mask]
        labels = labels[mask]

        dataset_labels = dataset_labels.expand_as(mask)[mask]

        datasets = [
            "TCGA",
            "CCLE",
        ]

        if self.includes_gdsc:
            datasets.append("GDSC")

        # ------------------------------------------------------------
        # Dataset-specific metrics
        # ------------------------------------------------------------

        for ds_idx, ds_name in enumerate(datasets):
            ds_mask = dataset_labels == ds_idx

            if ds_mask.sum() == 0:
                continue

            ds_preds = preds[ds_mask]
            ds_labels = labels[ds_mask]

            metrics_out = self.metrics[modality][ds_name](
                ds_preds,
                ds_labels,
            )

            self.log_dict(
                metrics_out,
                on_step=False,
                on_epoch=True,
            )

        # ------------------------------------------------------------
        # Global metrics
        # ------------------------------------------------------------

        metrics_out = self.metrics[modality]["ALL"](
            preds,
            labels,
        )

        self.log_dict(
            metrics_out,
            on_step=False,
            on_epoch=True,
        )

    # ================================================================
    # Training
    # ================================================================

    def training_step(
        self,
        batch,
        batch_idx,
    ):
        # ============================================================
        # 1. MLM BRANCH
        # ============================================================

        masked_rna_input_ids = batch["rna_input_ids"]

        masked_cnv_input_ids = batch["cnv_input_ids"]

        rna_labels = batch["rna_labels"]

        cnv_labels = batch["cnv_labels"]

        masked_out = self.forward(
            masked_rna_input_ids,
            masked_cnv_input_ids,
        )

        # ------------------------------------------------------------
        # RNA MLM
        # ------------------------------------------------------------

        rna_logits = masked_out["rna_logits"]

        rna_loss = self._masked_cross_entropy(
            rna_logits,
            rna_labels,
            label_smoothing=0.1,
        )

        # ------------------------------------------------------------
        # CNV MLM
        # ------------------------------------------------------------

        cnv_logits = masked_out["cnv_logits"]

        cnv_loss = self._masked_cross_entropy(
            cnv_logits,
            cnv_labels,
            label_smoothing=0.1,
        )

        mlm_loss = rna_loss + cnv_loss

        # ============================================================
        # 2. UNMASKED BACKBONE
        #
        # This is intentionally a separate forward pass because
        # domain adaptation must operate on the unmasked biological
        # input.
        # ============================================================

        rna_input_ids_no_mask = batch["rna_input_ids_no_mask"]

        cnv_input_ids_no_mask = batch["cnv_input_ids_no_mask"]

        dataset_labels = batch["dataset_labels"].long()

        cancer_types = batch["cancer_types"]

        backbone_outputs = self.backbone_forward(
            rna_input_ids_no_mask,
            cnv_input_ids_no_mask,
        )

        token_features = self._extract_backbone_features(backbone_outputs)

        # ============================================================
        # 3. MEAN POOLING
        # ============================================================

        sample_features = self._mean_pool_backbone_features(token_features)

        # ============================================================
        # 4. ENCODER
        # ============================================================

        normalized_latent = self._encode_sample_features(sample_features)

        # ============================================================
        # 5. MMD
        # ============================================================

        domain_mmd_loss = self._compute_domain_mmd_loss(
            normalized_embeddings=normalized_latent,
            dataset_labels=dataset_labels,
        )

        # ============================================================
        # 6. ARCFACE
        # ============================================================

        (
            arcface_loss,
            _,
            _,
        ) = self._compute_arcface_loss(
            normalized_embeddings=normalized_latent,
            cancer_types=cancer_types,
        )

        # ============================================================
        # 7. DECODER / RECONSTRUCTION
        # ============================================================

        reconstructed_features = self._decode_latent(normalized_latent)

        reconstruction_loss = self._compute_reconstruction_loss(
            original_features=sample_features,
            reconstructed_features=reconstructed_features,
        )

        # ============================================================
        # 8. TOTAL LOSS
        # ============================================================

        loss = (
            mlm_loss
            + self.mmd_loss_lambda * domain_mmd_loss
            + self.arcface_loss_lambda * arcface_loss
            + self.reconstruction_loss_lambda * reconstruction_loss
        )

        # ============================================================
        # 9. LOGGING
        # ============================================================

        batch_size = masked_rna_input_ids.size(0)

        self.log(
            "train_rna_loss",
            rna_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

        self.log(
            "train_cnv_loss",
            cnv_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

        self.log(
            "train_mlm_loss",
            mlm_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

        self.log(
            "train_mmd_loss",
            domain_mmd_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

        self.log(
            "train_arcface_loss",
            arcface_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

        self.log(
            "train_reconstruction_loss",
            reconstruction_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

        self.log(
            "train_loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

        return loss

    # ================================================================
    # Validation
    # ================================================================

    def validation_step(
        self,
        batch,
        batch_idx,
    ):
        rna_input_ids = batch["rna_input_ids"]

        cnv_input_ids = batch["cnv_input_ids"]

        rna_labels = batch["rna_labels"]

        cnv_labels = batch["cnv_labels"]

        dataset_labels = batch["dataset_labels"]

        out = self.forward(
            rna_input_ids,
            cnv_input_ids,
        )

        # ============================================================
        # RNA
        # ============================================================

        rna_logits = out["rna_logits"]

        rna_preds = rna_logits.argmax(dim=-1)

        rna_loss = self._masked_cross_entropy(
            rna_logits,
            rna_labels,
        )

        if (rna_labels != -100).any():
            self.log(
                "val_rna_loss",
                rna_loss,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
            )

        self._compute_and_log_metrics(
            rna_preds,
            rna_labels,
            dataset_labels,
            modality="rna",
        )

        # ============================================================
        # CNV
        # ============================================================

        cnv_logits = out["cnv_logits"]

        cnv_preds = cnv_logits.argmax(dim=-1)

        cnv_loss = self._masked_cross_entropy(
            cnv_logits,
            cnv_labels,
        )

        if (cnv_labels != -100).any():
            self.log(
                "val_cnv_loss",
                cnv_loss,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
            )

        self._compute_and_log_metrics(
            cnv_preds,
            cnv_labels,
            dataset_labels,
            modality="cnv",
        )

        val_loss = rna_loss + cnv_loss

        self.log(
            "val_loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )

        return val_loss

    # ================================================================
    # Test
    # ================================================================

    def test_step(
        self,
        batch,
        batch_idx,
    ):
        rna_input_ids = batch["rna_input_ids"]

        cnv_input_ids = batch["cnv_input_ids"]

        rna_labels = batch["rna_labels"]

        cnv_labels = batch["cnv_labels"]

        dataset_labels = batch["dataset_labels"]

        out = self.forward(
            rna_input_ids,
            cnv_input_ids,
        )

        # ============================================================
        # Save sample-level backbone embeddings
        # ============================================================

        token_features = self._extract_backbone_features(
            out["embeddings_4"] if "embeddings_4" in out else out
        )

        sample_embeddings = self._mean_pool_backbone_features(token_features)

        self.embeddings.append(sample_embeddings.detach().cpu())

        # ============================================================
        # RNA
        # ============================================================

        rna_preds = out["rna_logits"].argmax(dim=-1)

        self._compute_and_log_metrics(
            rna_preds,
            rna_labels,
            dataset_labels,
            modality="rna",
        )

        # ============================================================
        # CNV
        # ============================================================

        cnv_preds = out["cnv_logits"].argmax(dim=-1)

        self._compute_and_log_metrics(
            cnv_preds,
            cnv_labels,
            dataset_labels,
            modality="cnv",
        )

    # ================================================================
    # Test epoch end
    # ================================================================

    def on_test_epoch_start(self):
        self.embeddings = []

    def on_test_epoch_end(self):
        if len(self.embeddings) == 0:
            return

        all_embeddings = torch.cat(
            self.embeddings,
            dim=0,
        )

        torch.save(
            all_embeddings,
            "test_embeddings.pt",
        )

        self.embeddings.clear()

    # ================================================================
    # Prediction
    # ================================================================

    def predict_step(
        self,
        batch,
        batch_idx,
    ):
        rna_input_ids = batch["rna_input_ids"]

        cnv_input_ids = batch["cnv_input_ids"]

        out = self.forward(
            rna_input_ids,
            cnv_input_ids,
        )

        rna_logits = out["rna_logits"]

        cnv_logits = out["cnv_logits"]

        # ------------------------------------------------------------
        # Backbone sample embedding
        # ------------------------------------------------------------

        if isinstance(out, dict):
            if "embeddings_4" in out:
                token_features = out["embeddings_4"]
            else:
                token_features = self._extract_backbone_features(out)
        else:
            token_features = self._extract_backbone_features(out)

        sample_embeddings = self._mean_pool_backbone_features(token_features)

        # ------------------------------------------------------------
        # Domain-adapted latent
        # ------------------------------------------------------------

        normalized_latent = self._encode_sample_features(sample_embeddings)

        # ------------------------------------------------------------
        # Predictions
        # ------------------------------------------------------------

        rna_preds = rna_logits.argmax(dim=-1)

        cnv_preds = cnv_logits.argmax(dim=-1)

        return {
            "rna_preds": rna_preds,
            "cnv_preds": cnv_preds,
            "embeddings": sample_embeddings,
            "latent_embeddings": normalized_latent,
        }
