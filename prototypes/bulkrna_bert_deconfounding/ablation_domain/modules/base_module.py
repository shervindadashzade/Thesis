import matplotlib.pyplot as plt
import numpy as np
import torch
from lightning import LightningModule
from sklearn.manifold import TSNE


class DomainExperimentsModel(LightningModule):
    def __init__(
        self,
        model_class,
        model_args,
        just_use_domain_loss=False,
        cancer_type_as_lable=False,
        domain_loss_weight=1.0,
        reconstruction_loss_weight=1.0,
        learning_rate=1e-4,
        tsne_perplexity=30,
        tsne_random_state=42,
        tsne_max_samples=5000,
    ):
        super().__init__()

        self.save_hyperparameters(
            {
                "model_class": model_class.__name__,
                "model_args": model_args,
                "just_use_domain_loss": just_use_domain_loss,
                "cancer_type_as_lable": cancer_type_as_lable,
                "domain_loss_weight": domain_loss_weight,
                "reconstruction_loss_weight": reconstruction_loss_weight,
                "learning_rate": learning_rate,
                "tsne_perplexity": tsne_perplexity,
                "tsne_random_state": tsne_random_state,
                "tsne_max_samples": tsne_max_samples,
            }
        )

        self.just_use_domain_loss = just_use_domain_loss
        self.cancer_type_as_lable = cancer_type_as_lable
        self.domain_loss_weight = domain_loss_weight
        self.reconstruction_loss_weight = reconstruction_loss_weight
        self.learning_rate = learning_rate

        self.tsne_perplexity = tsne_perplexity
        self.tsne_random_state = tsne_random_state
        self.tsne_max_samples = tsne_max_samples

        self.model = model_class(**model_args)

        self.validation_embeddings = []
        self.validation_domain_labels = []

    def forward(self, x, labels=None):
        if self.cancer_type_as_lable:
            return self.model(x, cancer_type_labels=labels)
        else:
            return self.model(x, dataset_labels=labels)

    def compute_loss(self, output):
        reconstruction_loss = output["reconstruction_loss"]
        domain_loss = output["domain_loss"]

        if self.just_use_domain_loss:
            loss = self.domain_loss_weight * domain_loss
        else:
            loss = (
                self.reconstruction_loss_weight * reconstruction_loss
                + self.domain_loss_weight * domain_loss
            )

        return loss

    def training_step(self, batch, batch_idx):
        x = batch["embeddings"]

        # لیبل برای آموزش بر اساس استراتژی انتخاب می‌شود
        if self.cancer_type_as_lable:
            train_labels = batch.get("cancer_types")
        else:
            train_labels = batch.get("dataset_labels") or batch.get("domains")

        output = self(x, labels=train_labels)
        loss = self.compute_loss(output)

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=x.size(0),
        )
        self.log(
            "train_reconstruction_loss",
            output["reconstruction_loss"],
            on_step=False,
            on_epoch=True,
            batch_size=x.size(0),
        )
        self.log(
            "train_domain_loss",
            output["domain_loss"],
            on_step=False,
            on_epoch=True,
            batch_size=x.size(0),
        )

        return loss

    def on_validation_epoch_start(self):
        self.validation_embeddings = []
        self.validation_domain_labels = []

    def validation_step(self, batch, batch_idx):
        x = batch["embeddings"]

        output = self(x, labels=None)

        if self.cancer_type_as_lable:
            self.validation_embeddings.append(
                output["normalized_embedding"].detach().cpu()
            )
        else:
            self.validation_embeddings.append(output["embedding"].detach().cpu())

        domain_labels = batch.get("dataset_labels")
        if domain_labels is None:
            domain_labels = batch.get("domains")

        if domain_labels is not None:
            if isinstance(domain_labels, torch.Tensor):
                self.validation_domain_labels.extend(
                    domain_labels.detach().cpu().numpy().tolist()
                )
            else:
                self.validation_domain_labels.extend(list(domain_labels))

    def on_validation_epoch_end(self):
        if not self.validation_embeddings:
            return

        embeddings = (
            torch.cat(self.validation_embeddings, dim=0).to(torch.float32).numpy()
        )

        domain_labels = (
            np.array(self.validation_domain_labels)
            if self.validation_domain_labels
            else None
        )

        # زیرنمونه‌گیری تصادفی در صورت بزرگ بودن دیتاست اعتبارسنجی
        if (
            self.tsne_max_samples is not None
            and len(embeddings) > self.tsne_max_samples
        ):
            rng = np.random.default_rng(self.tsne_random_state)
            indices = rng.choice(
                len(embeddings), size=self.tsne_max_samples, replace=False
            )

            embeddings = embeddings[indices]
            if domain_labels is not None:
                domain_labels = domain_labels[indices]

        perplexity = min(self.tsne_perplexity, len(embeddings) - 1)
        if perplexity < 1:
            return

        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=self.tsne_random_state,
            init="pca",
            learning_rate="auto",
        )

        tsne_embeddings = tsne.fit_transform(embeddings)

        fig, ax = plt.subplots(figsize=(10, 8))

        if domain_labels is None:
            ax.scatter(
                tsne_embeddings[:, 0],
                tsne_embeddings[:, 1],
                s=20,
                alpha=0.65,
                linewidths=0.5,
                edgecolors="black",
            )
        else:
            unique_domains = np.unique(domain_labels)
            for domain in unique_domains:
                mask = domain_labels == domain
                ax.scatter(
                    tsne_embeddings[mask, 0],
                    tsne_embeddings[mask, 1],
                    label=str(domain),
                    s=22,
                    alpha=0.7,
                    linewidths=0.5,
                    edgecolors="none",
                )

            ax.legend(
                title="Domain",
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                frameon=True,
            )

        ax.set_title(
            f"Validation Latent Space (Domain Separation) - Epoch {self.current_epoch}"
        )
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        fig.tight_layout()

        # ثبت شکل در TensorBoard
        if self.logger is not None:
            self.logger.experiment.add_figure(
                "validation/tSNE_domains",
                fig,
                global_step=self.current_epoch,
            )

        plt.close(fig)
        self.validation_embeddings.clear()
        self.validation_domain_labels.clear()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)


class DomainExperimentsModelCombined(LightningModule):
    def __init__(
        self,
        model_class,
        model_args,
        mmd_loss_weight=1.0,
        arcface_loss_weight=1.0,
        reconstruction_loss_weight=1.0,
        learning_rate=1e-4,
        tsne_perplexity=30,
        tsne_random_state=42,
        tsne_max_samples=5000,
    ):
        super().__init__()

        self.save_hyperparameters(
            {
                "model_class": model_class.__name__,
                "model_args": model_args,
                "mmd_loss_weight": mmd_loss_weight,
                "arcface_loss_weight": arcface_loss_weight,
                "reconstruction_loss_weight": reconstruction_loss_weight,
                "learning_rate": learning_rate,
                "tsne_perplexity": tsne_perplexity,
                "tsne_random_state": tsne_random_state,
                "tsne_max_samples": tsne_max_samples,
            }
        )

        self.mmd_loss_weight = mmd_loss_weight

        self.arcface_loss_weight = arcface_loss_weight

        self.reconstruction_loss_weight = reconstruction_loss_weight

        self.learning_rate = learning_rate

        self.tsne_perplexity = tsne_perplexity

        self.tsne_random_state = tsne_random_state

        self.tsne_max_samples = tsne_max_samples

        self.model = model_class(**model_args)

        self.validation_embeddings = []
        self.validation_domain_labels = []

    # ======================================================
    # Forward
    # ======================================================

    def forward(
        self,
        x,
        dataset_labels=None,
        cancer_type_labels=None,
    ):
        return self.model(
            x,
            dataset_labels=dataset_labels,
            cancer_type_labels=cancer_type_labels,
        )

    # ======================================================
    # Loss
    # ======================================================

    def compute_loss(self, output):
        reconstruction_loss = output["reconstruction_loss"]

        mmd_loss = output["mmd_loss"]

        arcface_loss = output["arcface_loss"]

        loss = (
            self.reconstruction_loss_weight * reconstruction_loss
            + self.mmd_loss_weight * mmd_loss
            + self.arcface_loss_weight * arcface_loss
        )

        return loss

    # ======================================================
    # Training
    # ======================================================

    def training_step(
        self,
        batch,
        batch_idx,
    ):
        x = batch["embeddings"]

        dataset_labels = batch.get("dataset_labels")

        if dataset_labels is None:
            dataset_labels = batch.get("domains")

        cancer_type_labels = batch.get("cancer_types")

        output = self(
            x,
            dataset_labels=dataset_labels,
            cancer_type_labels=cancer_type_labels,
        )

        loss = self.compute_loss(output)

        batch_size = x.size(0)

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        self.log(
            "train_reconstruction_loss",
            output["reconstruction_loss"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )

        self.log(
            "train_mmd_loss",
            output["mmd_loss"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )

        self.log(
            "train_arcface_loss",
            output["arcface_loss"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )

        return loss

    # ======================================================
    # Validation
    # ======================================================

    def on_validation_epoch_start(self):
        self.validation_embeddings = []
        self.validation_domain_labels = []

    def validation_step(
        self,
        batch,
        batch_idx,
    ):
        x = batch["embeddings"]

        output = self(
            x,
            dataset_labels=None,
            cancer_type_labels=None,
        )

        # Always visualize the final normalized space.
        self.validation_embeddings.append(output["normalized_embedding"].detach().cpu())

        domain_labels = batch.get("dataset_labels")

        if domain_labels is None:
            domain_labels = batch.get("domains")

        if domain_labels is not None:
            if isinstance(
                domain_labels,
                torch.Tensor,
            ):
                self.validation_domain_labels.extend(
                    domain_labels.detach().cpu().numpy().tolist()
                )
            else:
                self.validation_domain_labels.extend(list(domain_labels))

    # ======================================================
    # t-SNE
    # ======================================================

    def on_validation_epoch_end(self):
        if not self.validation_embeddings:
            return

        embeddings = (
            torch.cat(
                self.validation_embeddings,
                dim=0,
            )
            .to(torch.float32)
            .numpy()
        )

        domain_labels = (
            np.array(self.validation_domain_labels)
            if self.validation_domain_labels
            else None
        )

        if (
            self.tsne_max_samples is not None
            and len(embeddings) > self.tsne_max_samples
        ):
            rng = np.random.default_rng(self.tsne_random_state)

            indices = rng.choice(
                len(embeddings),
                size=self.tsne_max_samples,
                replace=False,
            )

            embeddings = embeddings[indices]

            if domain_labels is not None:
                domain_labels = domain_labels[indices]

        perplexity = min(
            self.tsne_perplexity,
            len(embeddings) - 1,
        )

        if perplexity < 1:
            return

        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=self.tsne_random_state,
            init="pca",
            learning_rate="auto",
        )

        tsne_embeddings = tsne.fit_transform(embeddings)

        fig, ax = plt.subplots(figsize=(10, 8))

        if domain_labels is None:
            ax.scatter(
                tsne_embeddings[:, 0],
                tsne_embeddings[:, 1],
                s=20,
                alpha=0.65,
                linewidths=0.5,
                edgecolors="black",
            )

        else:
            unique_domains = np.unique(domain_labels)

            for domain in unique_domains:
                mask = domain_labels == domain

                ax.scatter(
                    tsne_embeddings[mask, 0],
                    tsne_embeddings[mask, 1],
                    label=str(domain),
                    s=22,
                    alpha=0.7,
                    linewidths=0.5,
                    edgecolors="none",
                )

            ax.legend(
                title="Domain",
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                frameon=True,
            )

        ax.set_title(
            f"Validation Latent Space (Domain Separation) - Epoch {self.current_epoch}"
        )

        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")

        fig.tight_layout()

        if self.logger is not None:
            self.logger.experiment.add_figure(
                "validation/tSNE_domains",
                fig,
                global_step=self.current_epoch,
            )

        plt.close(fig)

        self.validation_embeddings.clear()
        self.validation_domain_labels.clear()

    # ======================================================
    # Optimizer
    # ======================================================

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
        )
