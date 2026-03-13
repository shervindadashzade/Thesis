import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from tqdm import tqdm

tcga_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/rna_bulkrna_bert_data.csv"
)

ccle_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/rna_bulkrna_bert_data.csv"
)

gdsc_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/rna_bulkrna_bert_data.csv"
)
# %%
tcga_sample_sheet = pd.read_csv("storage/TCGA/PAN/sample_sheet.tsv", sep="\t")

tcga_rna_data["identifier"].value_counts()
tcga_sample_sheet.iloc[0, :]

tcga_sample_ids = list(set(tcga_rna_data["identifier"].values))

# %%
cancer_types = []
tumor_descriptors = []
tissue_types = []
for sample_id in tqdm(tcga_sample_ids):
    a = tcga_sample_sheet[tcga_sample_sheet["Sample ID"] == sample_id]
    cancer_type = a["Project ID"].mode().item()
    tumor_descriptor = a["Tumor Descriptor"].mode().item()
    tissue_type = a["Tissue Type"].mode().item()

    cancer_types.append(cancer_type)
    tumor_descriptors.append(tumor_descriptor)
    tissue_types.append(tissue_type)

tcga_meta_data_df = pd.DataFrame(
    {
        "identifier": tcga_sample_ids,
        "cancer_type": cancer_types,
        "tissue_type": tissue_types,
        "tumor_descriptor": tumor_descriptors,
    }
)
tcga_meta_data_df.insert(
    1,
    "patient_id",
    tcga_meta_data_df["identifier"].apply(lambda x: "-".join(x.split("-")[:-1])),
)
tcga_meta_data_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/meta_data.csv", index=False
)
# %%
patients_counts_per_cancer_type = (
    tcga_meta_data_df[["patient_id", "cancer_type"]]
    .groupby(by="cancer_type")
    .nunique()
    .sort_values(by="patient_id")
)
# %%
TEST_RATIO = 0.07
VAL_RATIO = 0.07
RANDOM_STATE = 42
MIN_COUNT_FOR_SPLIT = 200
HELD_OUT_CANCERS = {"TCGA-CHOL", "TCGA-DLBC"}

rng = np.random.default_rng(RANDOM_STATE)
train_patient_ids = []
val_patient_ids = []
test_patient_ids = []

for i, (cancer_type, count) in enumerate(patients_counts_per_cancer_type.iterrows()):
    count = count.item()
    all_patients_with_this_cancer = np.unique(
        tcga_meta_data_df[tcga_meta_data_df["cancer_type"] == cancer_type][
            "patient_id"
        ].values
    )
    if cancer_type in HELD_OUT_CANCERS:
        test_patient_ids.extend(all_patients_with_this_cancer)
        continue
    if count < MIN_COUNT_FOR_SPLIT:
        train_patient_ids.extend(all_patients_with_this_cancer)
        continue

    rng.shuffle(all_patients_with_this_cancer)

    n_test = int(np.round(TEST_RATIO * all_patients_with_this_cancer.shape[0]))
    n_val = int(np.round(VAL_RATIO * all_patients_with_this_cancer.shape[0]))

    test_ids = all_patients_with_this_cancer[:n_test]
    val_ids = all_patients_with_this_cancer[n_test : n_test + n_val]
    train_ids = all_patients_with_this_cancer[n_test + n_val :]

    test_patient_ids.extend(test_ids)
    val_patient_ids.extend(val_ids)
    train_patient_ids.extend(train_ids)

    print(
        f"{cancer_type}: "
        f"train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}"
    )
# %%
assert set(train_patient_ids).isdisjoint(val_patient_ids)
assert set(train_patient_ids).isdisjoint(test_patient_ids)
assert set(val_patient_ids).isdisjoint(test_patient_ids)

print(
    len(set(train_patient_ids)),
    len(set(val_patient_ids)),
    len(set(test_patient_ids)),
)
# %%
tcga_rna_data["patient_id"] = tcga_rna_data["identifier"].apply(
    lambda x: "-".join(x.split("-")[:-1])
)

train_df = tcga_rna_data[tcga_rna_data["patient_id"].isin(train_patient_ids)].copy()
val_df = tcga_rna_data[tcga_rna_data["patient_id"].isin(val_patient_ids)].copy()
test_df = tcga_rna_data[tcga_rna_data["patient_id"].isin(test_patient_ids)].copy()

train_df.drop("patient_id", axis=1, inplace=True)
val_df.drop("patient_id", axis=1, inplace=True)
test_df.drop("patient_id", axis=1, inplace=True)

train_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_rna_data.csv", index=False
)
val_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_rna_data.csv", index=False
)
test_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_rna_data.csv", index=False
)

# %%
pd.isna(ccle_rna_data["identifier"]).sum()
ccle_sanger_ids = set(ccle_rna_data["identifier"])
passport_sanger_ids = set(gdsc_rna_data["identifier"])
gdsc_dataset = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/GDSC2.csv")
gdsc_sanger_ids = gdsc_dataset["SANGER_MODEL_ID"].unique()

ccle_sanger_ids_not_in_gdsc = list(ccle_sanger_ids - set(gdsc_sanger_ids))

gdsc_cell_lines_df = pd.read_excel("storage/GDSC/Cell_Lines_Details.xlsx")
# since the cancer types is low, it is not ideal to be used for stratification like TCGA
gdsc_cell_lines_df["Cancer Type\n(matching TCGA label)"].value_counts()


# first we need to split GDSC train val test
gdsc_dataset[["SANGER_MODEL_ID", "COSMIC_ID"]].groupby(by="SANGER_MODEL_ID").count()
# shows balance between sanger ids expriments


rng = np.random.default_rng(RANDOM_STATE)
rng.shuffle(gdsc_sanger_ids)

num_test = int(np.round(TEST_RATIO * gdsc_sanger_ids.shape[0]))
num_val = int(np.round(VAL_RATIO * gdsc_sanger_ids.shape[0]))

gdsc_train_sanger_ids = gdsc_sanger_ids[:num_test]
gdsc_val_sanger_ids = gdsc_sanger_ids[num_test : num_test + num_val]
gdsc_train_sanger_ids = gdsc_sanger_ids[num_test + num_val :]

gdsc_rna_train_df = gdsc_rna_data[
    gdsc_rna_data["identifier"].isin(gdsc_train_sanger_ids)
]
gdsc_rna_val_df = gdsc_rna_data[gdsc_rna_data["identifier"].isin(gdsc_val_sanger_ids)]
gdsc_rna_test_df = gdsc_rna_data[gdsc_rna_data["identifier"].isin(gdsc_test_sanger_ids)]

gdsc_rna_train_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_rna_data.csv", index=False
)
gdsc_rna_val_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/val_rna_data.csv", index=False
)
gdsc_rna_test_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/test_rna_data.csv", index=False
)

# prepare ccle split which also borrows from passport rna data

allowed_ccle_sanger_ids = (
    ccle_sanger_ids - set(gdsc_val_sanger_ids) - set(gdsc_test_sanger_ids)
)
allowed_passport_sanger_ids = passport_sanger_ids - set(gdsc_sanger_ids)

allowed_sanger_ids = np.array(
    list(allowed_passport_sanger_ids | allowed_ccle_sanger_ids)
)


rng = np.random.default_rng(RANDOM_STATE)
rng.shuffle(allowed_sanger_ids)

num_test = int(np.round(TEST_RATIO * allowed_sanger_ids.shape[0]))
num_val = int(np.round(VAL_RATIO * allowed_sanger_ids.shape[0]))


test_sanger_ids = allowed_sanger_ids[:num_test]
val_sanger_ids = allowed_sanger_ids[num_test : num_test + num_val]
train_sanger_ids = allowed_sanger_ids[num_test + num_val :]

gdsc_allowed_rna_data = gdsc_rna_data[
    gdsc_rna_data["identifier"].isin(allowed_sanger_ids)
]

ccle_allowed_rna_data = ccle_rna_data[
    ccle_rna_data["identifier"].isin(allowed_sanger_ids)
]
allowed_rna_data = pd.concat([gdsc_allowed_rna_data, ccle_allowed_rna_data]).drop(
    "model_id", axis=1
)

ccle_train_rna_data = allowed_rna_data[
    allowed_rna_data["identifier"].isin(train_sanger_ids)
]
ccle_val_rna_data = allowed_rna_data[
    allowed_rna_data["identifier"].isin(val_sanger_ids)
]
ccle_test_rna_data = allowed_rna_data[
    allowed_rna_data["identifier"].isin(test_sanger_ids)
]


ccle_train_rna_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv", index=False
)
ccle_val_rna_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_rna_data.csv", index=False
)
ccle_test_rna_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_rna_data.csv", index=False
)


# I have forgotten to add models without sanger ids in CCLE to the training set of CCLE so:
ccle_train_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv"
)
ccle_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/rna_bulkrna_bert_data.csv"
)

ccle_rna_data_without_sanger_ids = ccle_rna_data[pd.isna(ccle_rna_data["identifier"])]

ccle_rna_data_without_sanger_ids["identifier"] = ccle_rna_data_without_sanger_ids[
    "model_id"
]
ccle_rna_data_without_sanger_ids.drop("model_id", axis=1, inplace=True)

ccle_train_rna_data = pd.concat([ccle_train_rna_data, ccle_rna_data_without_sanger_ids])

ccle_train_rna_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv", index=False
)
