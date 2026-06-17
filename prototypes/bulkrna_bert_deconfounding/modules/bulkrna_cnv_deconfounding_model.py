import logging
from torch.autograd import Variable
from functools import partial
import torch.autograd as autograd
from torch.nn import functional as F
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


class BulkRNACNVBertDeconfoundingADV(nn.Module):
    def __init__(self, repo_name="InstaDeepAI/BulkRNABert", k=8, alpha=1, gp=10):
        super().__init__()
        self.alpha = alpha
        self.config = BulkRNACNVBertConfig.from_pretrained(repo_name)
        self.config.embeddings_layers_to_save = (4,)
        self.backbone = BulkRNACNVBert(self.config)
        self.backbone.eval()
        self.k = k
        self.gp = gp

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

        self.critic_network = nn.Linear(self.config.embed_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # always keep frozen backbone in eval
        self.backbone.transformer_layers[-1].train(mode)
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

        s_l2_norm = torch.norm(x_s, p=2, dim=1, keepdim=True).detach()
        s_l2 = x_s.div(s_l2_norm.expand_as(x_s) + 1e-6)

        p_l2_norm = torch.norm(x_p, p=2, dim=1, keepdim=True).detach()
        p_l2 = x_p.div(p_l2_norm.expand_as(x_p) + 1e-6)

        ortho_loss = torch.mean((s_l2.t().mm(p_l2)).pow(2))

        return ortho_loss

    def reconstruction_loss(self, x):
        x_s = x["shared_features"]
        x_p = x["private_features"]
        target = x["embeddings"]

        x_hat = self.reconstruction_network(torch.cat([x_s, x_p], dim=1))

        loss = F.mse_loss(x_hat, target)

        return loss

    def loss_base(self, x):
        recon_loss = self.reconstruction_loss(x)
        ortho_loss = self.loss_orthogonality(x)

        loss_base = recon_loss + self.alpha * ortho_loss
        return {"loss": loss_base, "recon_loss": recon_loss, "ortho_loss": ortho_loss}

    def loss_gen(self, x, dataset_labels):
        z = torch.cat([x["shared_features"], x["private_features"]], dim=1)
        z_patients = z[torch.where(dataset_labels == 0)[0]]
        critic_out = self.critic_network(z_patients)
        loss_gen = -1 * torch.mean(critic_out)

        return loss_gen

    def compute_gradient_penalty(self, cell_samples, patient_samples):
        """Calculates the gradient penalty loss for WGAN GP"""
        # Random weight term for interpolation between real and fake samples
        alpha = torch.rand((cell_samples.shape[0], 1)).type_as(cell_samples)
        # Get random interpolation between real and fake samples
        interpolates = (
            (alpha * cell_samples + ((1 - alpha) * patient_samples))
            .requires_grad_(True)
            .type_as(cell_samples)
        )
        critic_interpolates = self.critic_network(interpolates)
        fakes = torch.ones((cell_samples.shape[0], 1)).to(cell_samples.device)
        # Get gradient w.r.t. interpolates
        gradients = autograd.grad(
            outputs=critic_interpolates,
            inputs=interpolates,
            grad_outputs=fakes,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        return gradient_penalty

    def loss_critic(self, x, dataset_labels):
        z = torch.cat([x["shared_features"], x["private_features"]], dim=1)
        z_patients = z[torch.where(dataset_labels == 0)[0]]
        z_cells = z[torch.where(dataset_labels == 1)[0]]

        loss_critic = torch.mean(self.critic_network(z_patients)) - torch.mean(
            self.critic_network(z_cells)
        )
        if self.gp is not None:
            gradient_penalty = self.compute_gradient_penalty(z_cells, z_patients)
            loss_critic += self.gp * gradient_penalty

        return loss_critic


class BulkRNACNVBertDeconfoundingMMD(nn.Module):
    def __init__(self, repo_name="InstaDeepAI/BulkRNABert", k=8, alpha=1, beta=1):
        super().__init__()
        self.beta = beta
        self.alpha = alpha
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

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # always keep frozen backbone in eval
        self.backbone.transformer_layers[-1].train(mode)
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

        s_l2_norm = torch.norm(x_s, p=2, dim=1, keepdim=True).detach()
        s_l2 = x_s.div(s_l2_norm.expand_as(x_s) + 1e-6)

        p_l2_norm = torch.norm(x_p, p=2, dim=1, keepdim=True).detach()
        p_l2 = x_p.div(p_l2_norm.expand_as(x_p) + 1e-6)

        ortho_loss = torch.mean((s_l2.t().mm(p_l2)).pow(2))

        return ortho_loss

    def reconstruction_loss(self, x):
        x_s = x["shared_features"]
        x_p = x["private_features"]
        target = x["embeddings"]

        x_hat = self.reconstruction_network(torch.cat([x_s, x_p], dim=1))

        loss = F.mse_loss(x_hat, target)

        return loss

    def loss_base(self, x):
        recon_loss = self.reconstruction_loss(x)
        ortho_loss = self.loss_orthogonality(x)

        loss_base = recon_loss + self.alpha * ortho_loss
        return {"loss": loss_base, "recon_loss": recon_loss, "ortho_loss": ortho_loss}

    def pairwise_distance(self, x, y):
        if not len(x.shape) == len(y.shape) == 2:
            raise ValueError("Both inputs should be matrices.")

        if x.shape[1] != y.shape[1]:
            raise ValueError("The number of features should be the same.")

        x = x.view(x.shape[0], x.shape[1], 1)
        y = torch.transpose(y, 0, 1)
        output = torch.sum((x - y) ** 2, 1)
        output = torch.transpose(output, 0, 1)

        return output

    def gaussian_kernel_matrix(self, x, y, sigmas):
        sigmas = sigmas.view(sigmas.shape[0], 1)
        beta = 1.0 / (2.0 * sigmas)
        dist = self.pairwise_distance(x, y).contiguous()
        dist_ = dist.view(1, -1)
        s = torch.matmul(beta, dist_)

        return torch.sum(torch.exp(-s), 0).view_as(dist)

    def maximum_mean_discrepancy(self, x, y, kernel):
        cost = torch.mean(kernel(x, x))
        cost += torch.mean(kernel(y, y))
        cost -= 2 * torch.mean(kernel(x, y))

        return cost

    def loss_mmd(self, x, dataset_labels):
        sigmas = [
            1e-6,
            1e-5,
            1e-4,
            1e-3,
            1e-2,
            1e-1,
            1,
            5,
            10,
            15,
            20,
            25,
            30,
            35,
            100,
            1e3,
            1e4,
            1e5,
            1e6,
        ]

        shared_features = x["shared_features"]
        private_features = x["private_features"]

        z = torch.cat([shared_features, private_features], dim=-1)

        t_features = z[torch.where(dataset_labels == 0)[0].squeeze(), :]
        c_features = z[torch.where(dataset_labels == 1)[0].squeeze(), :]

        gaussian_kernel = partial(
            self.gaussian_kernel_matrix,
            sigmas=Variable(torch.Tensor(sigmas), requires_grad=False).type_as(
                c_features
            ),
        )

        loss_value = self.maximum_mean_discrepancy(
            c_features, t_features, kernel=gaussian_kernel
        )

        return loss_value
