# Reproducibility Instructions — MT-BA-SSL (Audit-Corrected v2)

## 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision numpy pandas scipy scikit-learn matplotlib seaborn pillow pypdf streamlit opencv-python
```
(Verified in this audit on Python `3.12.16`, PyTorch `2.16.0+cpu`, 4 vCPU, 15 GiB RAM.)

## 2. Dataset Access & Lesion-Level Split Preparation
Download the official HAM10000 archive (`doi:10.7910/DVN/DBW86T`, CC BY-NC 4.0) containing:
- `HAM10000_images_part_1/` and `HAM10000_images_part_2/` (10,015 JPGs → place in `images/`)
- `HAM10000_segmentations_lesion_tschandl/` (10,015 PNG masks → place in `masks/`)
- `HAM10000_metadata.csv` (contains `image_id`, `lesion_id`, `dx`)

Then generate **strictly lesion-grouped**, **nested** splits (fixes the historical image-level split issue):
```bash
python3 semiSeg/src/prepare_lesion_splits.py \
  --metadata path/to/HAM10000_metadata.csv \
  --out_dir data/splits \
  --seed 42
```

## 3. Run Automated Unit & Audit Verification (No Full Dataset Required)
```bash
# 1. Verify bug fixes, loss math, boundary operators, transform alignment, metrics, EMA teacher, splits
python3 tests/test_audit_fixes.py

# 2. Recompute complexity, TOPSIS, classification Wilson CIs, LR audit, and 7-sample smoke test
python3 results/audit/run_comprehensive_audit.py

# 3. Regenerate all 8 verified publication figures (PDF + 300 DPI PNG)
python3 results/audit/generate_verified_figures.py

# 4. Rebuild EXPERIMENT_REGISTRY, MASTER_EXPERIMENT_RESULTS, and CLAIM_TO_EVIDENCE_MATRIX
python3 results/audit/build_registries.py
```

## 4. Launch Updated Research Prototype (Non-Clinical)
```bash
streamlit run app.py
```
Note: Displays outputs from the legacy `proposed_10pct_mt_ba_ssl` checkpoint with a prominent **not clinically validated** banner, pixel-only morphometrics, and uncalibrated softmax scores.

## 5. Compile Revised Springer-Format Manuscript
```bash
pdflatex -interaction=nonstopmode -output-directory=manuscript/revised manuscript/revised/main.tex
bibtex manuscript/revised/main
pdflatex -interaction=nonstopmode -output-directory=manuscript/revised manuscript/revised/main.tex
pdflatex -interaction=nonstopmode -output-directory=manuscript/revised manuscript/revised/main.tex
```
(Or run with `\thebibliography` inline so two `pdflatex` passes produce a clean zero-warning PDF.)
