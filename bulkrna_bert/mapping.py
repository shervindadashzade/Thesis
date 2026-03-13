cancer_type_mapping_ccle_to_tcga = {
    # Direct/Close Mappings
    "AML": "LAML",  # Acute Myeloid Leukemia (General)
    "AMLMRC": "LAML",  # AML with Myelodysplasia-Related Changes
    "AMLNOS": "LAML",  # AML Not Otherwise Specified
    "AMOL": "LAML",  # Acute Monocytic Leukemia
    "AMML": "LAML",  # Acute Myelomonocytic Leukemia
    "AMKL": "LAML",  # Acute Megakaryoblastic Leukemia
    "AMLMD": "LAML",  # Acute Myeloid Leukemia (Myelodysplastic)
    "BRCA": "BRCA",  # Breast Cancer (General/Invasive Carcinoma)
    "IDC": "BRCA",  # Invasive Ductal Carcinoma
    "ILC": "BRCA",  # Invasive Lobular Carcinoma
    "DCIS": "BRCA",  # Ductal Carcinoma In Situ
    "BRCNOS": "BRCA",  # Breast Cancer Not Otherwise Specified
    "BRCANOS": "BRCA",  # Breast Cancer Not Otherwise Specified
    "BLCA": "BLCA",  # Bladder Urothelial Carcinoma
    "COAD": "COAD",  # Colon Adenocarcinoma
    "READ": "READ",  # Rectum Adenocarcinoma
    "COADREAD": "COAD",  # Colorectal Adenocarcinoma (Can map to COAD, READ, or both)
    "GB": "GBM",  # Glioblastoma (Multiforme)
    "GBAD": "GBM",  # Glioblastoma (Adult Type)
    "ASTR": "LGG",  # Astrocytoma (Typically Lower Grade Glioma)
    "AASTR": "LGG",  # Anaplastic Astrocytoma (Usually lower grade than GBM)
    "ODG": "LGG",  # Oligodendroglioma
    "HNSC": "HNSC",  # Head and Neck Squamous Cell Carcinoma
    "HGSOC": "OV",  # High Grade Serous Ovarian Cancer
    "SOC": "OV",  # Serous Ovarian Carcinoma
    "EOV": "OV",  # Endometrioid Ovarian Cancer
    "OCSC": "OV",  # Ovarian Clear Cell Carcinoma
    "MOV": "OV",  # Mucinous Ovarian Cancer
    "MXOV": "OV",  # Mixed Ovarian Epithelial Cancer
    "CCOV": "OV",  # Clear Cell Ovarian Cancer
    "OOVC": "OV",  # Ovarian Carcinoma, Other
    "LUAD": "LUAD",  # Lung Adenocarcinoma
    "LUSC": "LUSC",  # Lung Squamous Cell Carcinoma
    "LCLC": "LUAD",  # Large Cell Lung Carcinoma (Often grouped with NSCLC/LUAD)
    "NSCLC": "LUAD",  # Non-Small Cell Lung Cancer (Often uses LUAD/LUSC, setting to LUAD as default)
    "NSCLCPD": "LUAD",  # NSCLC Pleomorphic Differentiation
    "LCSC": "LUSC",  # Lung Carcinoid, Squamous Cell
    "LUAS": "LUAD",  # Lung Adenosquamous Carcinoma
    "SCLC": "SCLC",  # Small Cell Lung Cancer (Not a TCGA study, but a major type. Keeping SCLC if possible or mapping to LUSC/LUAD based on context, here setting $'UNKWN'$)
    "MESO": "MESO",  # Malignant Mesothelioma (General)
    "PLEMESO": "MESO",  # Pleural Mesothelioma
    "PLBMESO": "MESO",  # Pleural Mesothelioma (Biphasic)
    "PLSMESO": "MESO",  # Pleural Mesothelioma (Sarcomatoid)
    "PAAD": "PAAD",  # Pancreatic Adenocarcinoma
    "PRAD": "PRAD",  # Prostate Adenocarcinoma
    "CCRCC": "KIRC",  # Clear Cell Renal Cell Carcinoma
    "PRCC": "KIRP",  # Papillary Renal Cell Carcinoma
    "CRCC": "KICH",  # Chromophobe Renal Cell Carcinoma (Close to KICH)
    "RCC": "KIRC",  # Renal Cell Carcinoma (General, defaults to Clear Cell type)
    "SSRCC": "KIRP",  # Sarcomatoid Renal Cell Carcinoma (Nearest KIPR, or KIRC)
    "SKCM": "SKCM",  # Skin Cutaneous Melanoma
    "UM": "UVM",  # Uveal Melanoma
    "MEL": "SKCM",  # Melanoma (General, defaults to Cutaneous type)
    "STAD": "STAD",  # Stomach Adenocarcinoma (General)
    "TSTAD": "STAD",  # Tubular Stomach Adenocarcinoma
    "DSTAD": "STAD",  # Diffuse Stomach Adenocarcinoma
    "MSTAD": "STAD",  # Mixed Stomach Adenocarcinoma
    "UCEC": "UCEC",  # Uterine Corpus Endometrial Carcinoma
    "UCS": "UCS",  # Uterine Carcinosarcoma
    "UCE": "UCEC",  # Uterine Corpus Endometrial Carcinoma (Alternative code)
    "LIHC": "LIHC",  # Liver Hepatocellular Carcinoma
    "HCC": "LIHC",  # Hepatocellular Carcinoma
    "IHCH": "CHOL",  # Intrahepatic Cholangiocarcinoma (Part of CHOL or LIHC/CHOL)
    "EHCH": "CHOL",  # Extrahepatic Cholangiocarcinoma
    "HCCIHCH": "LIHC",  # HCC & Intrahepatic Cholangiocarcinoma
    "ESCA": "ESCA",  # Esophageal Carcinoma (General)
    "ESCC": "ESCA",  # Esophageal Squamous Cell Carcinoma
    "ES": "ESCA",  # Esophageal Cancer (General)
    "CEAD": "ESCA",  # Cardia Esophageal Adenocarcinoma
    "ACC": "ACC",  # Adrenocortical Carcinoma
    "CESC": "CESC",  # Cervical Squamous Cell Carcinoma
    "CHOL": "CHOL",  # Cholangiocarcinoma
    "DLBCLNOS": "DLBC",  # Diffuse Large B-cell Lymphoma NOS
    "DLBCL": "DLBC",  # Diffuse Large B-cell Lymphoma (General)
    "FL": "DLBC",  # Follicular Lymphoma (Often grouped with DLBC or NHL)
    "HGBCLMYCBCL2": "DLBC",  # High-Grade B-Cell Lymphoma
    "NHL": "DLBC",  # Non-Hodgkin Lymphoma (General, defaulting to DLBC)
    "SARC": "SARC",  # Sarcoma (General)
    "SARCNOS": "SARC",  # Sarcoma Not Otherwise Specified
    "LMS": "SARC",  # Leiomyosarcoma
    "ULMS": "UCS",  # Uterine Leiomyosarcoma (Often grouped with UCS)
    "GSARC": "SARC",  # Gastrointestinal Sarcoma
    "MFS": "SARC",  # Myxofibrosarcoma
    "MPNST": "SARC",  # Malignant Peripheral Nerve Sheath Tumor
    "LIPO": "SARC",  # Liposarcoma
    "WDLS": "SARC",  # Well-Differentiated Liposarcoma
    "DDLS": "SARC",  # Dedifferentiated Liposarcoma
    "THCA": "THCA",  # Thyroid Carcinoma (General)
    "THFO": "THCA",  # Follicular Thyroid Carcinoma
    "THPD": "THCA",  # Poorly Differentiated Thyroid Carcinoma
    "THAP": "THCA",  # Anaplastic Thyroid Carcinoma (A subtype of THCA)
    "THME": "THCA",  # Medullary Thyroid Carcinoma
    "TGCT": "TGCT",  # Testicular Germ Cell Tumor (General)
    "CMLBCRABL1": "LAML",  # Chronic Myelogenous Leukemia in Blast Crisis (Map to nearest acute leukemia)
    "MBL": "LGG",  # Medulloblastoma (Often included in Pediatric or LGG)
    "ATRT": "LGG",  # Atypical Teratoid Rhabdoid Tumor (Often included in Pediatric or LGG)
    # Orphaned/More Granular Mappings (Map to broader type or 'UNKWN')
    "nan": "UNKWN",  # Not available
    "PCM": "UNKWN",  # Plasma Cell Myeloma (TCGA focuses on solid tumors, but is a major cancer type)
    "MNG": "UNKWN",  # Meningioma (Not a TCGA study)
    "ES": "SARC",  # Ewing Sarcoma (Part of SARC)
    "RMS": "SARC",  # Rhabdomyosarcoma (Part of SARC)
    "ARMS": "SARC",  # Alveolar Rhabdomyosarcoma
    "ERMS": "SARC",  # Embryonal Rhabdomyosarcoma
    "ALCLALKP": "UNKWN",  # Anaplastic Large Cell Lymphoma ALK+
    "ALCLALKN": "UNKWN",  # Anaplastic Large Cell Lymphoma ALK-
    "FIBS": "SARC",  # Fibrosarcoma
    "DLBCLNOS": "DLBC",  # Diffuse Large B-cell Lymphoma NOS
    "MTNN": "UNKWN",  # Melanoma, Nutritional
    "MCL": "UNKWN",  # Mantle Cell Lymphoma
    "HL": "UNKWN",  # Hodgkin Lymphoma
    "NBL": "UNKWN",  # Neuroblastoma
    "OS": "SARC",  # Osteosarcoma
    "MRT": "UNKWN",  # Malignant Rhabdoid Tumor
    "PAASC": "PAAD",  # Pancreatic Acinar Adenosquamous Carcinoma
    "SCCO": "UNKWN",  # Small Cell Carcinoma of the Ovary
    "NUTCL": "UNKWN",  # NUT Carcinoma
    "ABC": "UNKWN",  # Ameloblastoma
    "BL": "UNKWN",  # Burkitt Lymphoma
    "UCEC": "UCEC",  # Uterine Corpus Endometrial Carcinoma
    "PRSCC": "PRAD",  # Prostatic Squamous Cell Carcinoma
    "OCSC": "OV",  # Ovarian Clear Cell Carcinoma
    "AMPCA": "UNKWN",  # Ampullary Carcinoma
    "OPHSC": "UNKWN",  # Oropharyngeal Squamous Cell Carcinoma
    "STSC": "SARC",  # Soft Tissue Sarcoma
    "BTMOV": "UNKWN",  # Borderline Tumor, Ovarian
    "UCCC": "UCEC",  # Uterine Corpus Clear Cell Carcinoma
    "SKCM": "SKCM",  # Skin Cutaneous Melanoma
    "CLLSLL": "UNKWN",  # Chronic Lymphocytic Leukemia/Small Lymphocytic Lymphoma
    "HPHSC": "LIHC",  # Hepatoblastoma (Hepatocellular/Pediatric, mapping to LIHC)
    "CHS": "SARC",  # Chondrosarcoma
    "GCLC": "LGG",  # Ganglioglioma
    "USARC": "SARC",  # Undifferentiated Sarcoma
    "CESC": "CESC",  # Cervical Squamous Cell Carcinoma
    "LXSC": "HNSC",  # Laryngeal Squamous Cell Carcinoma
    "SS": "SARC",  # Synovial Sarcoma
    "DDCHS": "SARC",  # Dedifferentiated Chondrosarcoma
    "DA": "UNKWN",  # Desmoplastic Astrocytoma
    "MBN": "UNKWN",  # Malignant Brain Neoplasm (NOS)
    "MYCF": "UNKWN",  # Mycosis Fungoides
    "MLADS": "UNKWN",  # Myeloid and Lymphoid Neoplasms with MDS
    "LIHB": "LIHC",  # Liver Hemangioblastoma (Map to LIHC)
    "BLSC": "BLCA",  # Bladder Small Cell Carcinoma
    "ESS": "SARC",  # Endometrial Stromal Sarcoma
    "PEL": "UNKWN",  # Primary Effusion Lymphoma
    "UASC": "UCEC",  # Uterine Adenosquamous Carcinoma
    "UCU": "BLCA",  # Urothelial Carcinoma of the Ureter (Map to BLCA)
    "MACR": "COAD",  # Mucinous Colon Adenocarcinoma
    "ECAD": "UCEC",  # Endometrioid Carcinoma (Uterus)
    "MCC": "SKCM",  # Merkel Cell Carcinoma (Skin, map to SKCM)
    "PNET": "PCPG",  # Pancreatic Neuroendocrine Tumor (or other NET, mapping to PCPG)
    "HSTCL": "UNKWN",  # Hepatosplenic T-Cell Lymphoma
    "LUMEC": "LUAD",  # Lung Mucoepidermoid Carcinoma
    "NKCLL": "UNKWN",  # NK Cell Leukemia/Lymphoma
    "TLGL": "UNKWN",  # T-cell Lymphoproliferative Disorder (Large Granular Lymphocyte)
    "FTCL": "UNKWN",  # Follicular T-cell Lymphoma
    "MRC": "KIRC",  # Metanephric Renal Carcinoma
    "SYNS": "SARC",  # Synovial Sarcoma
    "RBL": "UNKWN",  # Retinoblastoma
    "CSCC": "HNSC",  # Cutaneous Squamous Cell Carcinoma (H&N or SKCM, mapping to HNSC)
    "MCCE": "SKCM",  # Merkel Cell Carcinoma of the Eye (Map to SKCM)
    "OMGCT": "TGCT",  # Ovarian Mixed Germ Cell Tumor (Map to TGCT)
    "NMCHN": "UNKWN",  # Nodular Malignant Mesothelioma
    "VSC": "UNKWN",  # Vascular Sarcoma
    "WT": "UNKWN",  # Wilms Tumor (Nephroblastoma)
    "EPIS": "UNKWN",  # Epithelioid Sarcoma
    "EMBCA": "BRCA",  # Embryonal Breast Carcinoma
    "TYST": "THYM",  # Thymoma (Type B3/C)
    "HCL": "UNKWN",  # Hairy Cell Leukemia
    "GEJ": "STAD",  # Gastroesophageal Junction Adenocarcinoma (Map to STAD/ESCA)
    "GCB": "DLBC",  # Germinal Center B-cell-like DLBCL
    "TT": "THYM",  # Thymoma (General)
    "EMCHS": "UNKWN",  # Epithelioid Myofibroblastic Hyperplasia
    "THPA": "THCA",  # Follicular Thyroid Carcinoma (Another code for follicular)
    "UCCA": "UCEC",  # Uterine Corpus Clear Cell Adenocarcinoma
    "SMZL": "UNKWN",  # Splenic Marginal Zone Lymphoma
    "CCS": "SARC",  # Clear Cell Sarcoma
    "BNNOS": "UNKWN",  # Brain Neoplasm Not Otherwise Specified
    "GBC": "CHOL",  # Gallbladder Carcinoma (Map to CHOL)
    "CEGCC": "CESC",  # Cervical Glandular Cell Carcinoma
    "VMM": "UVM",  # Vulvar Melanoma (Map to UVM/SKCM)
    "SNSC": "HNSC",  # Salivary Gland Cancer
    "EGCT": "TGCT",  # Extragonadal Germ Cell Tumor (Map to TGCT)
    "ALAL": "LAML",  # Acute Lymphoid Leukemia (Map to nearest acute leukemia)
    "PLMESO": "MESO",  # Peritoneal Mesothelioma (Part of MESO)
    "GRCT": "TGCT",  # Granulosa Cell Tumor (Map to TGCT)
    "SCCE": "ESCA",  # Squamous Cell Carcinoma of the Esophagus
    "CHDM": "UNKWN",  # Chondroid Mesenchymoma
    "OHNCA": "HNSC",  # Oral Cavity Cancer (Map to HNSC)
    "MUCC": "BLCA",  # Mucinous Urothelial Carcinoma
    "PMBL": "DLBC",  # Primary Mediastinal B-Cell Lymphoma
    "GIST": "SARC",  # Gastrointestinal Stromal Tumor (Part of SARC)
    "DIPG": "LGG",  # Diffuse Intrinsic Pontine Glioma (Pediatric, map to LGG)
    "ACRM": "SKCM",  # Acral Melanoma (Map to SKCM)
    "HGNEC": "UNKWN",  # High-Grade Neuroendocrine Carcinoma
    "MRLS": "SARC",  # Myxoid/Round Cell Liposarcoma
    "ACYC": "SARC",  # Alveolar Soft Part Sarcoma
    "DES": "UNKWN",  # Desmoid Tumor
    "PLRMS": "SARC",  # Pleomorphic Rhabdomyosarcoma
    "DFSP": "SARC",  # Dermatofibrosarcoma Protuberans
    "PRNE": "UNKWN",  # Pancreatic Neuroendocrine Neoplasm (Another PNET)
    "ASPS": "SARC",  # Alveolar Soft Part Sarcoma
    "GCTB": "UNKWN",  # Giant Cell Tumor of Bone
    "TPLL": "UNKWN",  # T-cell Prolymphocytic Leukemia
    "PANET": "PCPG",  # Pancreatic Neuroendocrine Tumor
    "BPLL": "DLBC",
    "LUCA": "LUAD",
    "MFH": "SARC",
    "STAS": "STAD",
}
