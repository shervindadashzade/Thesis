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

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor = None):
        # Normalize embeddings and class weights
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)

        # cos(theta) with stability clamp
        cosine = F.linear(embeddings, weight)
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        # In inference mode or when labels are not provided, return scaled cosine
        if labels is None or not self.training:
            return cosine * self.scale

        # sin(theta) = sqrt(1 - cos^2(theta))
        sine = torch.sqrt(1.0 - cosine.pow(2))

        # cos(theta + m)
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # Scatter margin to target classes
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        logits = one_hot * phi + (1.0 - one_hot) * cosine
        logits *= self.scale

        return logits


class CancerTypeNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 256,
        latent_dim: int = None,
        arcface_scale: float = 30.0,
        arcface_margin: float = 0.5,
        allowed_cancer_types: list = ALLOWED_CANCER_TYPES,
    ):
        super().__init__()

        assert embedding_dim % 2 == 0

        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim or embedding_dim // 2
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
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embedding_dim * 2),
            nn.Linear(embedding_dim * 2, self.latent_dim),
        )

        # --------------------------------------------------
        # Decoder
        # --------------------------------------------------
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, embedding_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embedding_dim * 2),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )

        # --------------------------------------------------
        # ArcFace cancer-type head
        # --------------------------------------------------
        self.arcface = ArcFace(
            embedding_dim=self.latent_dim,
            num_classes=len(self.allowed_cancer_types),
            scale=arcface_scale,
            margin=arcface_margin,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor, cancer_type_labels: list = None):
        # --------------------------------------------------
        # Encode & Decode
        # --------------------------------------------------
        z = self.encode(x)
        reconstruction = self.decode(z)
        reconstruction_loss = F.mse_loss(reconstruction, x)

        # --------------------------------------------------
        # ArcFace Loss
        # --------------------------------------------------
        if cancer_type_labels is not None:
            mapped_labels = [
                self.cancer_mapping.get(cancer_type, -1)
                for cancer_type in cancer_type_labels
            ]
            valid_indices = [i for i, label in enumerate(mapped_labels) if label != -1]

            if len(valid_indices) > 0:
                valid_idx_tensor = torch.tensor(
                    valid_indices, dtype=torch.long, device=x.device
                )
                valid_labels = torch.tensor(
                    [mapped_labels[i] for i in valid_indices],
                    dtype=torch.long,
                    device=x.device,
                )

                valid_z = z.index_select(0, valid_idx_tensor)
                logits = self.arcface(valid_z, valid_labels)
                cancer_type_loss = F.cross_entropy(logits, valid_labels)
            else:
                logits = None
                cancer_type_loss = x.new_zeros(())
        else:
            logits = self.arcface(z, labels=None)
            cancer_type_loss = x.new_zeros(())

        return {
            "reconstruction": reconstruction,
            "embedding": z,
            "normalized_embedding": F.normalize(z, p=2, dim=1),
            "logits": logits,
            "reconstruction_loss": reconstruction_loss,
            "domain_loss": cancer_type_loss,
        }
