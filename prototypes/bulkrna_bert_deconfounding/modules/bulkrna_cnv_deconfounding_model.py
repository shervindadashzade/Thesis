import logging
from typing import Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torchmetrics.classification import BinaryF1Score
from transformers import PretrainedConfig, PreTrainedModel
from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_model import (
    BulkRNACNVBertConfig,
)
from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_model import (
    BulkRNACNVBert,
    SelfAttentionBlock,
)
from prototypes.bulkrna_bert_deconfounding.modules.cross_attention import (
    CrossAttentionBlock,
)
from prototypes.bulkrna_bert_deconfounding.modules.gradient_reversal_layer import GRL


class BulkRNACNVBertDeconfoundingBase(nn.Module):
    def __init__(self, repo_name="InstaDeepAI/BulkRNABert", k=8):
        super().__init__()
        self.config = BulkRNACNVBertConfig.from_pretrained(repo_name)
        self.config.embeddings_layers_to_save = (4,)
        self.backbone = BulkRNACNVBert(self.config)
        self.backbone.eval()
        self.k = k

        for p in self.backbone.parameters():
            p.requires_grad = False

        for p in self.backbone.transformer_layers[-1].parameters():
            p.requires_grad = True

        self.query_vector = nn.Parameter(torch.randn(1, k, self.config.embed_dim))

        self.cross_attention_layer = CrossAttentionBlock(
            num_heads=self.config.num_attention_heads,
            embed_dim=self.config.embed_dim,
            key_size=self.config.key_size,
            ffn_embed_dim=self.config.ffn_embed_dim,
        )

        self.projection_layer = nn.Linear(
            self.config.embed_dim, self.config.embed_dim // 2
        )

        self.self_attention_layer = SelfAttentionBlock(
            num_heads=self.config.num_attention_heads,
            embed_dim=self.config.embed_dim // 2,
            ffn_embed_dim=self.config.embed_dim * 2,
        )

        self.reconstruction_network = nn.Linear(
            self.config.embed_dim, self.config.embed_dim
        )

        self.domain_classifier_shared = nn.Linear(self.config.embed_dim // 2, 1)
        self.domain_classifier_private = nn.Linear(self.config.embed_dim // 2, 1)

        self.grl = GRL()

        self.bce = nn.BCEWithLogitsLoss()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # always keep frozen backbone in eval
        return self

    def load_backbone_from_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"]
        new_state_dict = {}
        for key in state_dict:
            if key.startswith("model."):
                new_key = key[len("model.") :]
            else:
                new_key = key
            new_state_dict[new_key] = state_dict[key]

        self.backbone.load_state_dict(new_state_dict)

    def forward(self, rna_input_ids, cnv_input_ids):
        embeddings = self.backbone(rna_input_ids, cnv_input_ids)["embeddings_4"]

        B = embeddings.shape[0]
        query = self.query_vector.expand(B, -1, -1)

        out = self.cross_attention_layer(query, embeddings)["embeddings"]
        out = self.projection_layer(out)
        out = self.self_attention_layer(out)["embeddings"]

        shared_features = out[:, : self.k // 2, :].mean(dim=1)
        private_features = out[:, self.k // 2 :, :].mean(dim=1)

        embeddings = embeddings.mean(dim=1)

        out = {
            "shared_features": shared_features,
            "private_features": private_features,
            "embeddings": embeddings,
        }

        return out

    def loss_orthogonality(self, x):
        x_s = x["shared_features"]
        x_p = x["private_features"]

        x_s = torch.nn.functional.normalize(x_s, dim=1)
        x_p = torch.nn.functional.normalize(x_p, dim=1)

        corr = x_s.T @ x_p  # [D, D]

        loss = (corr**2).mean()

        return loss

    def reconstruction_loss(self, x):
        x_s = x["shared_features"]
        x_p = x["private_features"]
        target = x["embeddings"]

        x_hat = self.reconstruction_network(torch.cat([x_s, x_p], dim=1))

        per_sample_l2_squared = torch.sum((x_hat - target) ** 2, dim=1)

        loss = per_sample_l2_squared.mean()

        return loss

    def domain_classification_loss(self, x, dataset_labels):
        x_s = x["shared_features"]
        x_p = x["private_features"]

        logits_shared = self.domain_classifier_shared(self.grl(x_s))
        logits_private = self.domain_classifier_private(x_p)

        loss_shared = self.bce(logits_shared, dataset_labels)
        loss_private = self.bce(logits_private, dataset_labels)

        return {
            "loss_shared": loss_shared,
            "loss_private": loss_private,
            "logits_shared": logits_shared,
            "logits_private": logits_private,
        }
