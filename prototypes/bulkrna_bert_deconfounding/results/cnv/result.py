from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from prototypes.bulkrna_bert_deconfounding.modules import BulkRNACNVBertModel
from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset
from torch.utils.data import DataLoader
import torch
from tqdm import tqdm
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

model = BulkRNACNVBertModel.load_from_checkpoint(
    "checkpoints/phase2-cnv-gdsc/best_rna_all_f1_epoch=48_rna_ALL_F1=0.4020.ckpt"
)

data_path = "prototypes/bulkrna_bert_deconfounding/results/cnv/data/test_dataset.pt"
dataset = RNASeqCNVDataset(data_path)

loader = DataLoader(dataset, batch_size=10)

device = "cuda:0"

# %%

all_rna_preds = []
all_rna_labels = []
all_cnv_preds = []
all_cnv_labels = []
rna_dataset_labels = []
cnv_dataset_labels = []

with torch.no_grad():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in tqdm(loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)
            out = model(rna_input_ids, cnv_input_ids)

            rna_mask = batch["rna_labels"] != -100
            rna_preds = out["rna_logits"].argmax(-1)[rna_mask]
            rna_labels = batch["rna_labels"][rna_mask]
            all_rna_preds.extend(rna_preds.cpu().tolist())
            all_rna_labels.extend(rna_labels.tolist())
            _rna_dataset_labels = []
            for i, n in zip(
                batch["dataset_labels"].tolist(), rna_mask.sum(-1).tolist()
            ):
                _rna_dataset_labels += [i] * n
            rna_dataset_labels.extend(_rna_dataset_labels)

            cnv_mask = batch["cnv_labels"] != -100
            cnv_preds = out["cnv_logits"].argmax(-1)[cnv_mask]
            cnv_labels = batch["cnv_labels"][cnv_mask]
            all_cnv_preds.extend(cnv_preds.cpu().tolist())
            all_cnv_labels.extend(cnv_labels.tolist())
            _cnv_dataset_labels = []
            for i, n in zip(
                batch["dataset_labels"].tolist(), cnv_mask.sum(-1).tolist()
            ):
                _cnv_dataset_labels += [i] * n
            cnv_dataset_labels.extend(_cnv_dataset_labels)

# %%

all_rna_preds = np.array(all_rna_preds)
all_rna_labels = np.array(all_rna_labels)
rna_dataset_labels = np.array(rna_dataset_labels)

all_cnv_preds = np.array(all_cnv_preds)
all_cnv_labels = np.array(all_cnv_labels)
cnv_dataset_labels = np.array(cnv_dataset_labels)

# %%

dataset_names = ["TCGA", "CCLE", "GDSC"]

reports = {}

for dataset_idx, dataset_name in enumerate(dataset_names):
    rna_mask = np.where(rna_dataset_labels == dataset_idx)[0]
    _rna_preds = all_rna_preds[rna_mask]
    _rna_labels = all_rna_labels[rna_mask]

    cnv_mask = np.where(cnv_dataset_labels == dataset_idx)[0]
    _cnv_preds = all_cnv_preds[cnv_mask]
    _cnv_labels = all_cnv_labels[cnv_mask]

    reports[dataset_name] = {
        "rna": {
            "accuracy": accuracy_score(_rna_labels, _rna_preds),
            "precision": precision_score(_rna_labels, _rna_preds, average="weighted"),
            "recall": recall_score(_rna_labels, _rna_preds, average="weighted"),
            "f1": f1_score(_rna_labels, _rna_preds, average="weighted"),
        },
        "cnv": {
            "accuracy": accuracy_score(_cnv_labels, _cnv_preds),
            "precision": precision_score(_cnv_labels, _cnv_preds, average="weighted"),
            "recall": recall_score(_cnv_labels, _cnv_preds, average="weighted"),
            "f1": f1_score(_cnv_labels, _cnv_preds, average="weighted"),
        },
    }


reports["all"] = {
    "rna": {
        "accuracy": accuracy_score(all_rna_labels, all_rna_preds),
        "precision": precision_score(all_rna_labels, all_rna_preds, average="weighted"),
        "recall": recall_score(all_rna_labels, all_rna_preds, average="weighted"),
        "f1": f1_score(all_rna_labels, all_rna_preds, average="weighted"),
    },
    "cnv": {
        "accuracy": accuracy_score(all_cnv_labels, all_cnv_preds),
        "precision": precision_score(all_cnv_labels, all_cnv_preds, average="weighted"),
        "recall": recall_score(all_cnv_labels, all_cnv_preds, average="weighted"),
        "f1": f1_score(all_cnv_labels, all_cnv_preds, average="weighted"),
    },
}

print(json.dumps(reports, indent=2))

# %%


dataset_names = ["TCGA", "CCLE", "GDSC"]

reports = {}

for dataset_idx, dataset_name in enumerate(dataset_names):
    # -------------------------
    # Select dataset
    # -------------------------
    rna_mask = np.where(rna_dataset_labels == dataset_idx)[0]
    _rna_preds = all_rna_preds[rna_mask]
    _rna_labels = all_rna_labels[rna_mask]

    cnv_mask = np.where(cnv_dataset_labels == dataset_idx)[0]
    _cnv_preds = all_cnv_preds[cnv_mask]
    _cnv_labels = all_cnv_labels[cnv_mask]

    # -------------------------
    # Metrics
    # -------------------------
    reports[dataset_name] = {
        "rna": {
            "accuracy": accuracy_score(_rna_labels, _rna_preds),
            "precision": precision_score(_rna_labels, _rna_preds, average="weighted"),
            "recall": recall_score(_rna_labels, _rna_preds, average="weighted"),
            "f1": f1_score(_rna_labels, _rna_preds, average="weighted"),
        },
        "cnv": {
            "accuracy": accuracy_score(_cnv_labels, _cnv_preds),
            "precision": precision_score(_cnv_labels, _cnv_preds, average="weighted"),
            "recall": recall_score(_cnv_labels, _cnv_preds, average="weighted"),
            "f1": f1_score(_cnv_labels, _cnv_preds, average="weighted"),
        },
    }

    # -------------------------
    # RNA distributions
    # -------------------------
    rna_classes = np.arange(max(_rna_labels.max(), _rna_preds.max()) + 1)

    rna_label_counts = np.bincount(
        _rna_labels,
        minlength=len(rna_classes),
    )

    rna_pred_counts = np.bincount(
        _rna_preds,
        minlength=len(rna_classes),
    )

    rna_label_dist = rna_label_counts
    rna_pred_dist = rna_pred_counts

    # -------------------------
    # CNV distributions
    # -------------------------
    cnv_classes = np.arange(max(_cnv_labels.max(), _cnv_preds.max()) + 1)

    cnv_label_counts = np.bincount(
        _cnv_labels,
        minlength=len(cnv_classes),
    )

    cnv_pred_counts = np.bincount(
        _cnv_preds,
        minlength=len(cnv_classes),
    )

    # log1p(count) for visualization
    cnv_label_dist = np.log1p(cnv_label_counts)
    cnv_pred_dist = np.log1p(cnv_pred_counts)

    # -------------------------
    # Plot
    # -------------------------
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 5),
    )

    # =========================
    # RNA
    # =========================
    axes[0].plot(
        rna_classes,
        rna_label_dist,
        linewidth=2,
        label="Labels",
    )

    axes[0].fill_between(
        rna_classes,
        rna_label_dist,
        alpha=0.25,
    )

    axes[0].plot(
        rna_classes,
        rna_pred_dist,
        linewidth=2,
        label="Predictions",
    )

    axes[0].fill_between(
        rna_classes,
        rna_pred_dist,
        alpha=0.25,
    )

    axes[0].set_xlabel("RNA Class")
    axes[0].set_ylabel("RNA Counts")
    axes[0].set_title("RNA Distribution")
    axes[0].legend()

    # =========================
    # CNV
    # =========================
    axes[1].plot(
        cnv_classes,
        cnv_label_dist,
        linewidth=2,
        label="Labels",
    )

    axes[1].fill_between(
        cnv_classes,
        cnv_label_dist,
        alpha=0.25,
    )

    axes[1].plot(
        cnv_classes,
        cnv_pred_dist,
        linewidth=2,
        label="Predictions",
    )

    axes[1].fill_between(
        cnv_classes,
        cnv_pred_dist,
        alpha=0.25,
    )

    axes[1].set_xlabel("CNV Class")
    axes[1].set_ylabel("log(Count + 1)")
    axes[1].set_title("CNV Distribution")
    axes[1].legend()

    fig.suptitle(
        f"{dataset_name}: Label vs Prediction Distribution",
        fontsize=14,
    )

    plt.tight_layout()

    plt.savefig(
        f"prototypes/bulkrna_bert_deconfounding/results/"
        f"cnv/plots/{dataset_name}_rna_cnv_dist.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# -------------------------
# Overall metrics
# -------------------------
reports["all"] = {
    "rna": {
        "accuracy": accuracy_score(all_rna_labels, all_rna_preds),
        "precision": precision_score(all_rna_labels, all_rna_preds, average="weighted"),
        "recall": recall_score(all_rna_labels, all_rna_preds, average="weighted"),
        "f1": f1_score(all_rna_labels, all_rna_preds, average="weighted"),
    },
    "cnv": {
        "accuracy": accuracy_score(all_cnv_labels, all_cnv_preds),
        "precision": precision_score(all_cnv_labels, all_cnv_preds, average="weighted"),
        "recall": recall_score(all_cnv_labels, all_cnv_preds, average="weighted"),
        "f1": f1_score(all_cnv_labels, all_cnv_preds, average="weighted"),
    },
}

print(json.dumps(reports, indent=2))

# %%

all_embeddings = []
dataset_labels_embeddings = []

with torch.no_grad():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in tqdm(loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)
            embeddings = model(rna_input_ids, cnv_input_ids)["embeddings_4"].mean(
                dim=-2
            )
            all_embeddings.append(embeddings.cpu())
            dataset_labels_embeddings.extend(batch["dataset_labels"].tolist())
# %%

all_embeddings = np.vstack(all_embeddings)
dataset_labels_embeddings = np.array(dataset_labels_embeddings)

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
tsne_embeddings = tsne.fit_transform(all_embeddings)

# %%

dataset_names = ["TCGA", "CCLE", "GDSC"]

plt.figure(figsize=(10, 7))
colors = [(105, 116, 250), (239, 91, 66), (50, 198, 179)]
for dataset_idx, dataset_name in enumerate(dataset_names):
    mask = np.where(dataset_labels_embeddings == dataset_idx)[0]
    dataset_tsne = tsne_embeddings[mask, :]
    color = colors[dataset_idx]
    plt.scatter(
        dataset_tsne[:, 0],
        dataset_tsne[:, 1],
        label=dataset_name,
        c=tuple(c / 255 for c in color),
        s=20,
        alpha=0.5,
    )
plt.legend()
plt.xlabel("TSNE-1")
plt.xlabel("TSNE-2")
plt.savefig("prototypes/bulkrna_bert_deconfounding/results/cnv/plots/tsne.png")
