from prototypes.bulkrna_bert_deconfounding.modules import BulkRNACNVBertModel
from tqdm import tqdm
import numpy as np
import torch
from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


device = "cuda:0"


checkpoint_path = (
    "checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt"
    # "checkpoints/phase2-cnv-gdsc/best_rna_all_f1_epoch=48_rna_ALL_F1=0.4020.ckpt"
)

model = BulkRNACNVBertModel.load_from_checkpoint(checkpoint_path)
# model = BulkRNACNVBertModel()

train_dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/transfer_gdsc_to_tcga_5_coherts/gdsc_5_coherts.pt",
    mask_percentage=0,
)

test_dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/transfer_gdsc_to_tcga_5_coherts/tcga_5_coherts_test.pt",
    mask_percentage=0,
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

model.to(device)
model.eval()

train_embeddings = []
test_embeddings = []

with torch.no_grad():
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for batch in tqdm(train_loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)

            _embeddings = model(rna_input_ids, cnv_input_ids)["embeddings_4"].mean(
                dim=1
            )
            train_embeddings.append(_embeddings)

        for batch in tqdm(test_loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)

            _embeddings = model(rna_input_ids, cnv_input_ids)["embeddings_4"].mean(
                dim=1
            )
            test_embeddings.append(_embeddings)

train_embeddings = torch.cat(train_embeddings)
test_embeddings = torch.cat(test_embeddings)

train_cancer_types = torch.load(
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/transfer_gdsc_to_tcga_5_coherts/gdsc_5_coherts.pt"
)["cancer_types"]

test_cancer_types = torch.load(
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/transfer_gdsc_to_tcga_5_coherts/tcga_5_coherts_test.pt"
)["cancer_types"]

# %%

# Convert embeddings to NumPy
X_train = train_embeddings.detach().cpu().numpy()
X_test = test_embeddings.detach().cpu().numpy()

# Convert labels to NumPy
y_train = np.asarray(train_cancer_types)
y_test = np.asarray(test_cancer_types)

print(X_train.shape, X_test.shape)
print(len(y_train), len(y_test))

# SVM pipeline
svm = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"),
)

# Train
svm.fit(X_train, y_train)

# Predict
y_pred = svm.predict(X_test)


# Metrics
def show_results():
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Macro F1:", f1_score(y_test, y_pred, average="macro"))
    print("Weighted F1:", f1_score(y_test, y_pred, average="weighted"))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))


show_results()
