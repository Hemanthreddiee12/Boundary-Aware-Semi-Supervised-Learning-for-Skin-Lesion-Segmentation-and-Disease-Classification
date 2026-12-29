# Dataset Provenance and Leakage Audit Report

**Dataset Referenced:** HAM10000 (*Human Against Machine with 10,000 training images*)  
**Primary Source:** Tschandl, Rosendahl & Kittler (2018), *Scientific Data* 5:180161 (`doi:10.1038/sdata.2018.161`, Harvard Dataverse `doi:10.7910/DVN/DBW86T`, CC BY-NC 4.0).  
**Audit Status:** **INCORRECT (split-leakage claim unsupported) / PARTIALLY_COMPLETE (full images absent locally).**

---

## 1. Local File Inventory

| Asset | Expected | Found Locally | Status |
|---|---:|---:|---|
| `GroundTruth.csv` | 10,015 rows | **10,015 rows** (8 cols: `image, MEL, NV, BCC, AKIEC, BKL, DF, VASC`) | Present (NO `lesion_id`, NO patient ID) |
| `HAM10000_metadata.csv` | 10,015 rows (with `lesion_id`, `dx_type`, `age`, `sex`, `localization`) | **MISSING** | Cannot verify lesion-level separation |
| `semiSeg/data/master_dataset.csv` | 10,015 rows | **10,015 rows** (18 cols, Windows paths `C:\Users\kandi\Downloads\FDM\...`) | Present (0 label mismatches vs `GroundTruth.csv`) |
| `images/*.jpg` | 10,015 RGB images (`600×450`) | **7 demo images** (`ISIC_0024306, 24310, 24312, 24318, 24329, 24331, 24370`) | **Missing 10,008 images** |
| `masks/*_segmentation.png` | 10,015 binary masks (`600×450`) | **7 demo masks** (all unique values `{0, 255}`; 3 mode `L`, 4 mode `P`) | **Missing 10,008 masks** |

**Mask Provenance Note:** The segmentation mask naming pattern `ISIC_XXXXXXX_segmentation.png` corresponds to the binary lesion masks distributed alongside HAM10000 on Harvard Dataverse (`HAM10000_segmentations_lesion_tschandl.zip`, `doi:10.7910/DVN/DBW86T`). Because the full 10,015 mask files are not present locally, their exact version/checksum and completeness cannot be independently re-verified here. Two rows in `master_dataset.csv` report **100% full-image foreground masks** (`mask_area = 270,000 px`, `ratio = 1.0`):
- `ISIC_0026042` (`BKL`, ratio `1.0000`)
- `ISIC_0029819` (`MEL`, ratio `1.0000`)
- Plus `ISIC_0024975` (`NV`, ratio `0.9915`).
Minimum mask area is `1,041 px` (`ISIC_0030639`, `NV`, ratio `0.00386`); zero empty masks are recorded in `master_dataset.csv`.

---

## 2. Diagnostic Class Distribution & Mapping Audit

Verified from `GroundTruth.csv` and `semiSeg/data/master_dataset.csv` (0 mismatches, 0 multi-label rows, 0 missing rows):

| Class Code | `class_id` (alphabetical) | Total (`N=10,015`) | Share (%) | Train (`n=7,010`) | Val (`n=1,502`) | Test (`n=1,503`) | Imbalance vs NV |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AKIEC` | 0 | 327 | 3.27% | 229 | 49 | 49 | 20.50 : 1 |
| `BCC` | 1 | 514 | 5.13% | 360 | 77 | 77 | 13.04 : 1 |
| `BKL` | 2 | 1,099 | 10.97% | 769 | 165 | 165 | 6.10 : 1 |
| `DF` | 3 | 115 | 1.15% | 81 | 17 | 17 | **58.30 : 1** |
| `MEL` | 4 | 1,113 | 11.11% | 779 | 167 | 167 | 6.02 : 1 |
| `NV` | 5 | 6,705 | 66.95% | 4,693 | 1,006 | 1,006 | 1.00 : 1 |
| `VASC` | 6 | 142 | 1.42% | 99 | 21 | 22 | 47.22 : 1 |
| **Total** | — | **10,015** | **100.00%** | **7,010** | **1,502** | **1,503** | **58.30 : 1** |

*Note:* The original PDF Table 10 incorrectly listed test support as `DF = 18` and `VASC = 21`; the actual `test.csv` and `phase8_test_multitask_disease_metrics.json` confirm **`DF = 17` and `VASC = 22`**.

---

## 3. Data Leakage Audit

### 3.1 Image-ID Overlap (PASS)
- `train ∩ val = 0`
- `train ∩ test = 0`
- `val ∩ test = 0`
- Union = all 10,015 unique `image_id` entries.

### 3.2 Lesion-Level / Patient-Level Separation (**FAIL — Critical Finding**)
- **Manuscript Claim (Sec IV, Table 2, README):** *"strictest patient-level stratification guidelines: No patient and no multi-image lesion allowed to be distributed across splits."*
- **Actual Implementation (`semiSeg/notebooks/02_phase2_dataset_preparation.ipynb`, Cell 6):**
  ```python
  train_df, temp_df = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df['class'])
  val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df['class'])
  ```
- **Risk Assessment:** HAM10000 contains **10,015 images representing only 7,470 unique lesions** (approx. 2,545 repeat/multiple-view images of the same lesion; Tschandl et al., 2018). Performing random **image-level** splitting allows different views of the same lesion to appear simultaneously in training, validation, and test cohorts, inflating both segmentation and classification metrics.
- **Note on Patient IDs:** HAM10000 provides `lesion_id` (not `patient_id`). Therefore, even after obtaining `HAM10000_metadata.csv`, separation can be guaranteed at the **lesion level** (via `semiSeg/src/prepare_lesion_splits.py`), but true **patient-level** separation cannot be verified from public HAM10000 metadata alone.

### 3.3 SSL Subset Nesting Audit
| Split | Labeled | Unlabeled | `L ∩ U` | `L ∪ U == train` | Val/Test Leak | Nested with Previous? |
|---|---:|---:|---:|:---:|---:|:---:|
| 10% / 90% | 701 | 6,309 | 0 | Yes | 0 | N/A (base) |
| 20% / 80% | 1,402 | 5,608 | 0 | Yes | 0 | **Yes** (701/701) |
| 30% / 70% | 2,103 | 4,907 | 0 | Yes | 0 | **Yes** (1,402/1,402) |
| 50% / 50% | 3,505 | 3,505 | 0 | Yes | 0 | **No** (2,038/2,103; 65 dropped) |

### 3.4 Unlabeled Pool Annotation Isolation (PASS in code)
- `UnlabeledDataset` (`semiSeg/src/dataset.py:138–153`) sets `load_masks=False` and returns only `(weak_image, strong_image, image_id)`. Ground-truth masks and diagnostic labels are not passed into SSL training loops.

### 3.5 Test-Set Exposure Assessment
- In `FDM_JOURNAL.pdf` Sec X-D, the melanoma triage threshold (`τ_mel = 0.15`) was explicitly selected after inspecting test-set errors (`MEL` misclassifications as `NV`). That threshold **must** be treated as exploratory/post-hoc, and the historical test set can no longer be described as untouched/quarantined for any subsequent threshold or architecture tuning.

### 3.6 Ethics Declaration Correction
- Original manuscript & README cited **University of Queensland Protocol `2009001579`**.
- Primary HAM10000 publication (Tschandl et al., 2018, *Scientific Data* 5:180161, `PMC6091241`) states:
  - **Medical University of Vienna:** Protocol No. `1804/2017`
  - **University of Queensland:** Protocol No. **`2017001223`**
- Corrected in the revised manuscript declarations.
