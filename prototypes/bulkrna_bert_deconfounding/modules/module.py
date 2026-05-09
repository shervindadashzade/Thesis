from prototypes.bulkrna_bert_deconfounding.modules.model import (
    BulkRNABert,
    BulkRNABertConfig,
)
from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_model import (
    BulkRNACNVBertConfig,
    BulkRNACNVBert,
)
from prototypes.bulkrna_bert_deconfounding.modules.cross_attention import (
    CrossAttentionBlock,
)
from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_deconfounding_model import (
    BulkRNACNVBertDeconfoundingBase,
)
from torchmetrics import MetricCollection, F1Score, Accuracy, Precision, Recall
from torchmetrics.classification import BinaryAUROC
import lightning as L
import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


class BulkRNABertModel(L.LightningModule):
    def __init__(self, repo_name="InstaDeepAI/BulkRNABert", lr=1e-4):
        super().__init__()
        self.repo_name = repo_name
        self.lr = lr
        self.embeddings = []
        self.config = BulkRNABertConfig.from_pretrained(self.repo_name)
        self.config.embeddings_layers_to_save = (4,)
        self.model = BulkRNABert.from_pretrained(repo_name, config=self.config)

        base_metrics = {
            "F1": F1Score("multiclass", num_classes=66, average="weighted"),
            "Accuracy": Accuracy("multiclass", num_classes=66),
            "Precision": Precision("multiclass", num_classes=66, average="weighted"),
            "Recall": Recall("multiclass", num_classes=66, average="weighted"),
        }
        self.dataset_metrics = torch.nn.ModuleDict(
            {
                "TCGA": MetricCollection(base_metrics, prefix="TCGA_"),
                "CCLE": MetricCollection(base_metrics, prefix="CCLE_"),
                "ALL": MetricCollection(base_metrics, prefix="ALL_"),
            }
        )

        self.save_hyperparameters()

    def forward(self, input_ids):
        return self.model(input_ids)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def training_step(self, batch, batch_idx):
        input_ids, labels, dataset_labels = (
            batch["input_ids"],
            batch["labels"],
            batch["dataset_labels"],
        )
        out = self.forward(input_ids)
        _, _, C = out["logits"].shape
        logits = out["logits"]

        B, L, C = logits.shape

        logits = logits.reshape(-1, C)
        labels = labels.flatten()
        loss = F.cross_entropy(logits, labels, ignore_index=-100, label_smoothing=0.1)

        self.log("train_loss", loss, prog_bar=True, on_step=True)

        dataset_labels_expanded = dataset_labels.unsqueeze(1).expand(-1, L).reshape(-1)
        valid_mask = labels != -100

        with torch.no_grad():
            tcga_mask = (dataset_labels_expanded == 0) & valid_mask
            if tcga_mask.any():
                tcga_loss = F.cross_entropy(logits[tcga_mask], labels[tcga_mask])
                self.log("train_tcga_loss", tcga_loss, on_step=True, prog_bar=True)

            ccle_mask = (dataset_labels_expanded == 1) & valid_mask
            if ccle_mask.any():
                ccle_loss = F.cross_entropy(
                    logits[ccle_mask],
                    labels[ccle_mask],
                )
                self.log("train_ccle_loss", ccle_loss, on_step=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        input_ids, labels, dataset_labels = (
            batch["input_ids"],
            batch["labels"],
            batch["dataset_labels"],
        )
        out = self.forward(input_ids)
        _, _, C = out["logits"].shape
        preds = out["logits"].argmax(dim=-1)
        _out = out["logits"].reshape(-1, C)
        _labels = labels.flatten()
        loss = F.cross_entropy(_out, _labels, ignore_index=-100)
        mask = labels != -100

        for ds_idx, ds_name in enumerate(["TCGA", "CCLE"]):
            ds_mask = (dataset_labels == ds_idx)[:, None] & mask
            if ds_mask.sum() == 0:
                continue

            ds_preds = preds[ds_mask]
            ds_labels = labels[ds_mask]

            metrics_out = self.dataset_metrics[ds_name](ds_preds, ds_labels)
            self.log_dict(metrics_out)

        # ----- global metrics on all valid tokens -----
        all_preds = preds[mask]
        all_labels = labels[mask]
        metrics_out = self.dataset_metrics["ALL"](all_preds, all_labels)
        self.log_dict(metrics_out)
        self.log("val_loss", loss)

        return loss

    def test_step(self, batch, batch_idx):
        input_ids, labels, dataset_labels = (
            batch["input_ids"],
            batch["labels"],
            batch["dataset_labels"],
        )
        mask = labels != -100
        out = self.forward(input_ids)

        embeddings = out["embeddings_4"].mean(dim=1)
        self.embeddings.append(embeddings.detach().cpu())

        if mask.sum() == 0:
            return

        preds = out["logits"].argmax(dim=-1)

        for ds_idx, ds_name in enumerate(["TCGA", "CCLE"]):
            ds_mask = (dataset_labels == ds_idx)[:, None] & mask
            if ds_mask.sum() == 0:
                continue

            ds_preds = preds[ds_mask]
            ds_labels = labels[ds_mask]

            metrics_out = self.dataset_metrics[ds_name](ds_preds, ds_labels)
            self.log_dict(metrics_out)

        # ----- global metrics on all valid tokens -----
        all_preds = preds[mask]
        all_labels = labels[mask]
        metrics_out = self.dataset_metrics["ALL"](all_preds, all_labels)
        self.log_dict(metrics_out)

    def on_test_epoch_end(self):
        all_embeddings = torch.concat(self.embeddings, dim=0)
        torch.save(all_embeddings, "test_embeddings.pt")
        self.embeddings.clear()


class BulkRNACNVBertModel(L.LightningModule):
    def __init__(self, repo_name="InstaDeepAI/BulkRNABert", lr=1e-4):
        super().__init__()

        self.repo_name = repo_name
        self.lr = lr
        self.embeddings = []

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

        dataset_labels = dataset_labels.unsqueeze(1).expand_as(mask)[mask]

        # dataset specific metrics
        for ds_idx, ds_name in enumerate(["TCGA", "CCLE"]):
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
        rna_input_ids = batch["rna_input_ids"]
        cnv_input_ids = batch["cnv_input_ids"]
        rna_labels = batch["rna_labels"]
        cnv_labels = batch["cnv_labels"]
        dataset_labels = batch["dataset_labels"]

        out = self.forward(rna_input_ids, cnv_input_ids)

        loss = 0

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
            loss += rna_loss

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
            loss += cnv_loss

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


class BulkRNACNVBertDeconfoundingModel(L.LightningModule):
    def __init__(
        self, repo_name="InstaDeepAI/BulkRNABert", lr=1e-4, backbone_checkpoint=None
    ):
        super().__init__()

        self.repo_name = repo_name
        self.lr = lr
        self.model = BulkRNACNVBertDeconfoundingBase(repo_name)
        if backbone_checkpoint is not None:
            self.model.load_backbone_from_checkpoint(backbone_checkpoint)
            print(f"loaded backbone weights from checkpoint: {backbone_checkpoint}")

        self.val_auc_shared = BinaryAUROC()
        self.val_auc_private = BinaryAUROC()

        self.val_shared_features = []
        self.val_dataset_labels = []

    def forward(self, rna_input_ids, cnv_input_ids):
        return self.model(rna_input_ids, cnv_input_ids)

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def training_step(self, batch, batch_idx):
        rna_input_ids = batch["rna_input_ids"]
        cnv_input_ids = batch["cnv_input_ids"]
        dataset_labels = batch["dataset_labels"]

        out = self.model(rna_input_ids, cnv_input_ids)

        ortho_loss = self.model.loss_orthogonality(out)
        recon_loss = self.model.reconstruction_loss(out)
        domain_loss = self.model.domain_classification_loss(out, dataset_labels)

        loss = (
            ortho_loss
            + recon_loss
            + domain_loss["loss_shared"]
            + domain_loss["loss_private"]
        )

        self.log("train_ortho_loss", ortho_loss, prog_bar=True)
        self.log("train_recon_loss", recon_loss, prog_bar=True)
        self.log("train_shared_domain_loss", domain_loss["loss_shared"], prog_bar=True)
        self.log(
            "train_private_domain_loss", domain_loss["loss_private"], prog_bar=True
        )
        self.log("train_total_loss", loss, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        rna_input_ids = batch["rna_input_ids"]
        cnv_input_ids = batch["cnv_input_ids"]
        dataset_labels = batch["dataset_labels"]

        out = self.model(rna_input_ids, cnv_input_ids)

        ortho_loss = self.model.loss_orthogonality(out)
        recon_loss = self.model.reconstruction_loss(out)
        domain_loss = self.model.domain_classification_loss(out, dataset_labels)

        loss = (
            ortho_loss
            + recon_loss
            + domain_loss["loss_shared"]
            + domain_loss["loss_private"]
        )

        self.log("val_ortho_loss", ortho_loss, prog_bar=True)
        self.log("val_recon_loss", recon_loss, prog_bar=True)
        self.log("val_shared_domain_loss", domain_loss["loss_shared"], prog_bar=True)
        self.log("val_private_domain_loss", domain_loss["loss_private"], prog_bar=True)
        self.log("val_total_loss", loss, prog_bar=True)

        self.val_auc_shared.update(
            domain_loss["logits_shared"].view(-1), dataset_labels.int().view(-1)
        )

        self.val_auc_private.update(
            domain_loss["logits_private"].view(-1), dataset_labels.int().view(-1)
        )

        self.val_shared_features.append(
            out["shared_features"].detach().cpu().to(torch.float32)
        )
        self.val_dataset_labels.append(dataset_labels.detach().cpu().to(torch.float32))

        return loss

    def on_validation_epoch_end(self):
        auc_shared = self.val_auc_shared.compute()
        auc_private = self.val_auc_private.compute()

        self.log("val_auc_shared", auc_shared, prog_bar=True)
        self.log("val_auc_private", auc_private, prog_bar=True)

        if len(self.val_shared_features) == 0:
            return

        shared_features = torch.cat(self.val_shared_features, dim=0).numpy()
        dataset_labels = torch.cat(self.val_dataset_labels, dim=0).numpy().reshape(-1)

        tsne = TSNE(
            n_components=2,
            perplexity=30,
            random_state=0,
            init="pca",
            n_jobs=1,
        )

        tsne_embeddings = tsne.fit_transform(shared_features)

        fig, ax = plt.subplots(figsize=(6, 6))

        tcga_indices = np.where(dataset_labels == 0)[0]
        ccle_indices = np.where(dataset_labels == 1)[0]

        ax.scatter(
            tsne_embeddings[tcga_indices, 0],
            tsne_embeddings[tcga_indices, 1],
            alpha=0.5,
            s=8,
            label="TCGA",
        )
        ax.scatter(
            tsne_embeddings[ccle_indices, 0],
            tsne_embeddings[ccle_indices, 1],
            alpha=0.5,
            s=8,
            label="CCLE",
        )
        ax.legend()
        ax.set_title(f"t-SNE of shared features (epoch {self.current_epoch})")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")

        ax.grid(True, alpha=0.2)

        self.logger.experiment.add_figure(
            tag="tsne/shared_features",
            figure=fig,
            global_step=self.global_step,
        )

        plt.close()

        self.val_shared_features.clear()
        self.val_dataset_labels.clear()

        self.val_auc_shared.reset()
        self.val_auc_private.reset()

    def predict_step(self, batch, batch_idx):
        rna_input_ids = batch["rna_input_ids"]
        cnv_input_ids = batch["cnv_input_ids"]
        dataset_labels = batch["dataset_labels"]

        out = self.model(rna_input_ids, cnv_input_ids)

        out["dataset_labels"] = dataset_labels

        return out
