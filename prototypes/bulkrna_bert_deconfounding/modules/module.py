from bulkrna_bert.model import BulkRNABertConfig
from prototypes.bulkrna_bert_deconfounding.modules.model import BulkRNABert
from torchmetrics import MetricCollection, F1Score, Accuracy, Precision, Recall
import lightning as L
import torch.nn.functional as F
import torch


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
