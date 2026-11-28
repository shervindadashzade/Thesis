import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from prototypes.bulkrna_bert_deconfounding.ablation_domain.constants import (
    ALLOWED_CANCER_TYPES,
)


class ArcFace(nn.Module):
    """
    ArcFace classification head.

    The input embeddings are normalized internally.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 30.0,
        margin: float = 0.5,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin

        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor = None,
    ):
        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1,
        )

        weight = F.normalize(
            self.weight,
            p=2,
            dim=1,
        )

        cosine = F.linear(
            embeddings,
            weight,
        )

        cosine = cosine.clamp(
            -1.0 + 1e-7,
            1.0 - 1e-7,
        )

        # Inference
        if labels is None or not self.training:
            return cosine * self.scale

        sine = torch.sqrt(1.0 - cosine.pow(2))

        phi = cosine * self.cos_m - sine * self.sin_m

        phi = torch.where(
            cosine > self.th,
            phi,
            cosine - self.mm,
        )

        one_hot = torch.zeros_like(cosine)

        one_hot.scatter_(
            1,
            labels.view(-1, 1),
            1.0,
        )

        logits = one_hot * phi + (1.0 - one_hot) * cosine

        logits *= self.scale

        return logits


class MMDArcFaceNetwork(nn.Module):
    """
    Joint reconstruction + MMD + ArcFace network.

    Losses:
        - reconstruction_loss
        - mmd_loss
        - arcface_loss

    Representation used by MMD and ArcFace:
        normalized_embedding
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        latent_dim: int = None,
        mmd_sigma: float = 1.0,
        arcface_scale: float = 30.0,
        arcface_margin: float = 0.5,
        allowed_cancer_types: list = ALLOWED_CANCER_TYPES,
    ):
        super().__init__()

        assert embedding_dim % 2 == 0

        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim or embedding_dim // 2

        self.mmd_sigma = mmd_sigma
        self.allowed_cancer_types = allowed_cancer_types

        self.cancer_mapping = {
            cancer_type: idx
            for idx, cancer_type in enumerate(self.allowed_cancer_types)
        }

        # --------------------------------------------------
        # Encoder
        # --------------------------------------------------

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
                self.latent_dim,
            ),
        )

        # --------------------------------------------------
        # Decoder
        # --------------------------------------------------

        self.decoder = nn.Sequential(
            nn.Linear(
                self.latent_dim,
                embedding_dim * 2,
            ),
            nn.GELU(),
            nn.LayerNorm(embedding_dim * 2),
            nn.Linear(
                embedding_dim * 2,
                embedding_dim,
            ),
        )

        # --------------------------------------------------
        # ArcFace
        # --------------------------------------------------

        self.arcface = ArcFace(
            embedding_dim=self.latent_dim,
            num_classes=len(self.allowed_cancer_types),
            scale=arcface_scale,
            margin=arcface_margin,
        )

    # ======================================================
    # Encoder / Decoder
    # ======================================================

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    # ======================================================
    # MMD
    # ======================================================

    def rbf_kernel(self, x, y):
        distances = torch.cdist(
            x,
            y,
        ).pow(2)

        return torch.exp(-distances / (2.0 * self.mmd_sigma**2))

    def mmd_loss(self, x, y):
        if x.size(0) < 2 or y.size(0) < 2:
            return x.new_zeros(())

        k_xx = self.rbf_kernel(x, x)
        k_yy = self.rbf_kernel(y, y)
        k_xy = self.rbf_kernel(x, y)

        n = x.size(0)
        m = y.size(0)

        k_xx = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (n * (n - 1))

        k_yy = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (m * (m - 1))

        k_xy = k_xy.mean()

        return k_xx + k_yy - 2.0 * k_xy

    def domain_mmd_loss(
        self,
        z,
        dataset_labels,
    ):
        unique_domains = torch.unique(dataset_labels)

        if unique_domains.numel() < 2:
            return z.new_zeros(())

        losses = []

        for i in range(len(unique_domains)):
            for j in range(
                i + 1,
                len(unique_domains),
            ):
                domain_i = unique_domains[i]
                domain_j = unique_domains[j]

                z_i = z[dataset_labels == domain_i]

                z_j = z[dataset_labels == domain_j]

                if z_i.size(0) < 2 or z_j.size(0) < 2:
                    continue

                losses.append(
                    self.mmd_loss(
                        z_i,
                        z_j,
                    )
                )

        if not losses:
            return z.new_zeros(())

        return torch.stack(losses).mean()

    # ======================================================
    # ArcFace
    # ======================================================

    def cancer_type_loss(
        self,
        z,
        cancer_type_labels,
    ):
        if cancer_type_labels is None:
            return (
                z.new_zeros(()),
                None,
            )

        mapped_labels = [
            self.cancer_mapping.get(
                cancer_type,
                -1,
            )
            for cancer_type in cancer_type_labels
        ]

        valid_indices = [i for i, label in enumerate(mapped_labels) if label >= 0]

        if not valid_indices:
            return (
                z.new_zeros(()),
                None,
            )

        valid_indices = torch.tensor(
            valid_indices,
            dtype=torch.long,
            device=z.device,
        )

        valid_labels = torch.tensor(
            [mapped_labels[i] for i in valid_indices.tolist()],
            dtype=torch.long,
            device=z.device,
        )

        valid_z = z.index_select(
            0,
            valid_indices,
        )

        logits = self.arcface(
            valid_z,
            valid_labels,
        )

        loss = F.cross_entropy(
            logits,
            valid_labels,
        )

        return loss, logits

    # ======================================================
    # Forward
    # ======================================================

    def forward(
        self,
        x,
        dataset_labels=None,
        cancer_type_labels=None,
    ):
        # --------------------------------------------------
        # Encode
        # --------------------------------------------------

        z = self.encode(x)

        # --------------------------------------------------
        # IMPORTANT:
        # One normalized representation is used by both
        # MMD and ArcFace.
        # --------------------------------------------------

        normalized_z = F.normalize(
            z,
            p=2,
            dim=1,
        )

        # --------------------------------------------------
        # Decode normalized representation
        # --------------------------------------------------

        reconstruction = self.decode(normalized_z)

        reconstruction_loss = F.mse_loss(
            reconstruction,
            x,
        )

        # --------------------------------------------------
        # MMD on normalized embeddings
        # --------------------------------------------------

        if dataset_labels is not None:
            mmd_loss = self.domain_mmd_loss(
                normalized_z,
                dataset_labels,
            )
        else:
            mmd_loss = x.new_zeros(())

        # --------------------------------------------------
        # ArcFace on normalized embeddings
        # --------------------------------------------------

        arcface_loss, logits = self.cancer_type_loss(
            normalized_z,
            cancer_type_labels,
        )

        return {
            "reconstruction": reconstruction,
            # Raw encoder output
            "embedding": z,
            # Final representation
            "normalized_embedding": normalized_z,
            "logits": logits,
            "reconstruction_loss": reconstruction_loss,
            "mmd_loss": mmd_loss,
            "arcface_loss": arcface_loss,
        }
