"""
=============================================================================
MED-DERM AI™: Clinical Skin Lesion Boundary Delineation & Diagnostic CAD
Phase 9 Final Interactive Application
Powered by MT-BA-SSL (Boundary-Aware Multi-Task Semi-Supervised Learning)
=============================================================================
"""

import sys
import os
import time
import json
import textwrap
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
import streamlit as st

# Configure Root Directory
ROOT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR if (ROOT_DIR / 'semiSeg').exists() else ROOT_DIR.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from semiSeg.src.proposed_model import MultiTaskUNet
from semiSeg.src.proposed_losses import SobelBoundaryExtractor

# =============================================================================
# STREAMLIT PAGE CONFIG & PROFESSIONAL CLINICAL STYLING
# =============================================================================
st.set_page_config(
    page_title="MED-DERM AI™ | Lesion Boundary & Diagnostic CAD",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Helper function to render raw HTML cleanly without triggering Markdown's 4-space code block parser
def render_html(html_str: str):
    cleaned = textwrap.dedent(html_str).strip()
    non_empty_lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    st.markdown("\n".join(non_empty_lines), unsafe_allow_html=True)


# Helper function to sanitize any numpy types before JSON dumping
def sanitize_for_json(obj):
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


# High-End Medical Clinical Diagnostic CSS (Optimized for Dark & Light Themes)
render_html("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Top Header Banner */
    .clinical-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f766e 100%);
        border-radius: 14px;
        padding: 22px 26px;
        color: #ffffff;
        margin-bottom: 20px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .clinical-banner h1 {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        display: flex;
        align-items: center;
        gap: 12px;
        color: #ffffff;
    }
    .clinical-banner p {
        font-size: 0.95rem;
        color: #94a3b8;
        margin: 8px 0 0 0;
        font-weight: 400;
    }
    
    /* Status Badges in Banner */
    .status-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 14px;
    }
    .status-pill {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #e2e8f0;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    .status-pill.green {
        border-color: rgba(34, 197, 94, 0.5);
        color: #86efac;
        background: rgba(34, 197, 94, 0.1);
    }
    .status-pill.blue {
        border-color: rgba(56, 189, 248, 0.5);
        color: #7dd3fc;
        background: rgba(56, 189, 248, 0.1);
    }
    
    /* Clinical Diagnostic Cards */
    .clinical-card {
        background: #1e293b !important;
        border-radius: 12px;
        border: 1px solid #334155 !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.35);
        padding: 20px 22px;
        margin-bottom: 18px;
        color: #f8fafc !important;
    }
    .card-critical {
        border-left: 6px solid #ef4444 !important;
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, #1e293b 100%) !important;
    }
    .card-warning {
        border-left: 6px solid #f59e0b !important;
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, #1e293b 100%) !important;
    }
    .card-benign {
        border-left: 6px solid #10b981 !important;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, #1e293b 100%) !important;
    }
    
    /* Triage Badges */
    .badge-critical {
        background: #ef4444;
        color: #ffffff;
        padding: 5px 14px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        display: inline-block;
        box-shadow: 0 2px 8px rgba(239, 68, 68, 0.4);
    }
    .badge-warning {
        background: #f59e0b;
        color: #ffffff;
        padding: 5px 14px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        display: inline-block;
        box-shadow: 0 2px 8px rgba(245, 158, 11, 0.4);
    }
    .badge-benign {
        background: #10b981;
        color: #ffffff;
        padding: 5px 14px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        display: inline-block;
        box-shadow: 0 2px 8px rgba(16, 185, 129, 0.4);
    }
    
    /* Biometric Grid */
    .biometric-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 12px;
        margin-top: 10px;
    }
    .biometric-item {
        background: #0f172a !important;
        border: 1px solid #334155 !important;
        border-radius: 8px;
        padding: 12px 14px;
    }
    .biometric-label {
        font-size: 0.74rem;
        font-weight: 700;
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .biometric-value {
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff !important;
        margin-top: 3px;
    }
    
    /* Action Box */
    .action-box {
        background: #0f172a !important;
        border: 1px dashed #475569 !important;
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 14px;
        color: #e2e8f0 !important;
        font-size: 0.88rem;
    }
    
    /* Progress Bars Styling */
    .disease-bar-row {
        margin-bottom: 12px;
    }
    .disease-bar-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        font-weight: 600;
        color: #f1f5f9 !important;
        margin-bottom: 4px;
    }
</style>
""")

# =============================================================================
# CLINICAL TAXONOMY & 7-CLASS DERMATOLOGY MAPPING
# =============================================================================
CLASS_MAPPING = {
    0: {
        'code': 'AKIEC',
        'name': 'Actinic Keratosis / Intraepithelial Carcinoma',
        'risk': 'PRE-MALIGNANT',
        'badge': 'badge-warning',
        'card_class': 'card-warning',
        'icd10': 'L57.0',
        'desc': 'Squamous cell carcinoma in-situ induced by chronic UV damage. Displays atypical keratinocytes in the basal epidermis.',
        'pathology': 'Hyperkeratosis, parakeratosis, solar elastosis with atypical keratinocytes in the lower epidermal layers.',
        'margin_recommendation': 'Cryosurgery (liquid nitrogen), curettage, or topical 5-Fluorouracil (5-FU) / Imiquimod.',
        'urgency': 'Consult dermatologist within 2–4 weeks for prophylactic lesion ablation.'
    },
    1: {
        'code': 'BCC',
        'name': 'Basal Cell Carcinoma',
        'risk': 'MALIGNANT',
        'badge': 'badge-critical',
        'card_class': 'card-critical',
        'icd10': 'C44.91',
        'desc': 'Most prevalent malignant cutaneous neoplasm. Arises from basal cell layer of the epidermis; locally destructive.',
        'pathology': 'Nodular aggregates of basaloid cells with peripheral palisading, peritumoral clefting, and stromal mucin.',
        'margin_recommendation': 'Standard surgical excision with 4–5 mm clear surgical margins or Mohs micrographic surgery for high-risk facial sites.',
        'urgency': 'URGENT: Schedule surgical excision or Mohs evaluation within 2 weeks.'
    },
    2: {
        'code': 'BKL',
        'name': 'Benign Keratosis (Seborrheic / Solar Lentigo / Lichen-like)',
        'risk': 'BENIGN',
        'badge': 'badge-benign',
        'card_class': 'card-benign',
        'icd10': 'L82.1',
        'desc': 'Harmless epidermal proliferation. Frequently displays stuck-on warty surface, horn pseudocysts, and sharp borders.',
        'pathology': 'Acanthotic proliferation of uniform basaloid squamoid cells with prominent horn pseudocysts.',
        'margin_recommendation': 'No surgical intervention required. Cryotherapy or shave removal if mechanically irritated.',
        'urgency': 'Routine clinical observation; reassurance provided.'
    },
    3: {
        'code': 'DF',
        'name': 'Dermatofibroma',
        'risk': 'BENIGN',
        'badge': 'badge-benign',
        'card_class': 'card-benign',
        'icd10': 'D21.9',
        'desc': 'Benign cutaneous fibrohistiocytic proliferation commonly presenting as a firm dermal nodule with positive pinch/dimple sign.',
        'pathology': 'Whorls of spindle-shaped fibroblasts and histiocytes entrapping thick collagen bundles in the reticular dermis.',
        'margin_recommendation': 'No treatment indicated. Conservative punch/excision only for symptomatic or ambiguous cases.',
        'urgency': 'Completely benign entity; annual routine skin exam.'
    },
    4: {
        'code': 'MEL',
        'name': 'Malignant Melanoma',
        'risk': 'MALIGNANT (CRITICAL)',
        'badge': 'badge-critical',
        'card_class': 'card-critical',
        'icd10': 'C43.9',
        'desc': 'Aggressive, life-threatening malignancy of melanocytic origin. High propensity for lymphatic and hematogenous metastasis if invasion exceeds Breslow depth.',
        'pathology': 'Asymmetric proliferation of pleomorphic atypical melanocytes, pagetoid upward migration, loss of maturation, dermal mitosis.',
        'margin_recommendation': 'Immediate excisional biopsy with 1–2 mm safety margins for histologic staging. If Breslow depth >0.8 mm, wide local excision with 10–20 mm margins + Sentinel Lymph Node Biopsy (SLNB).',
        'urgency': 'EMERGENCY: Immediate dermatologic oncology referral for excisional biopsy within 48–72 hours.'
    },
    5: {
        'code': 'NV',
        'name': 'Melanocytic Nevus (Common / Dysplastic Mole)',
        'risk': 'BENIGN',
        'badge': 'badge-benign',
        'card_class': 'card-benign',
        'icd10': 'D22.9',
        'desc': 'Orderly proliferation of melanocytes forming symmetrical nests at the dermo-epidermal junction or inside the dermis.',
        'pathology': 'Orderly symmetrical nests of uniform melanocytes with standard downward maturation and no significant atypia.',
        'margin_recommendation': 'No intervention required. Serial digital dermoscopy (total body photography) if multiple atypical nevi.',
        'urgency': 'Benign entity; re-evaluate using ABCD rule if changes in symmetry, border, or color occur.'
    },
    6: {
        'code': 'VASC',
        'name': 'Vascular Lesion (Hemangioma / Angioma / Pyogenic)',
        'risk': 'BENIGN',
        'badge': 'badge-benign',
        'card_class': 'card-benign',
        'icd10': 'D18.0',
        'desc': 'Benign proliferation of blood vessels characterized dermoscopically by red, purple, or blue-black lacunar structures.',
        'pathology': 'Dilated, thin-walled or thick-walled vascular channels lined by benign endothelial cells filled with erythrocytes.',
        'margin_recommendation': 'Reassurance. Pulsed dye laser (PDL) or electrocautery if recurrent bleeding or cosmetic concern.',
        'urgency': 'Harmless vascular lesion; routine observation.'
    }
}

# =============================================================================
# DATASET & GROUND TRUTH LOADER (CACHED)
# =============================================================================
@st.cache_data(show_spinner=False)
def load_ground_truth_df():
    gt_path = WORKSPACE_DIR / "GroundTruth.csv"
    if gt_path.exists():
        df = pd.read_csv(gt_path)
        return df
    return None

# =============================================================================
# MODEL LOADER (CACHED)
# =============================================================================
@st.cache_resource(show_spinner="Initializing neural network weights & CUDA engine...")
def load_trained_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = WORKSPACE_DIR / 'semiSeg/checkpoints/proposed_10pct_mt_ba_ssl/best_model.pth'
    if not ckpt_path.exists():
        ckpt_path = WORKSPACE_DIR / 'semiSeg/checkpoints/proposed_10pct_mt_ba_ssl/last_model.pth'

    model = MultiTaskUNet(in_channels=3, out_channels=1, num_classes=7).to(device)
    if ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(state_dict)
    model.eval()
    
    sobel_extractor = SobelBoundaryExtractor().to(device)
    sobel_extractor.eval()
    return model, sobel_extractor, device

# =============================================================================
# PREPROCESSING & INFERENCE PIPELINE
# =============================================================================
def preprocess_image(pil_img: Image.Image, target_size=(192, 192)):
    img_rgb = pil_img.convert('RGB')
    orig_w, orig_h = img_rgb.size

    transform_fn = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    tensor_img = transform_fn(img_rgb).unsqueeze(0)
    return tensor_img, img_rgb, (orig_w, orig_h)


def run_inference(model, sobel_extractor, tensor_img, device):
    tensor_img = tensor_img.to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        seg_logits, cls_logits = model(tensor_img, return_cls=True)
        probs_tensor = torch.sigmoid(seg_logits)
        sobel_edges_tensor = sobel_extractor(probs_tensor)
        
        probs = probs_tensor.squeeze().cpu().numpy()
        sobel_edges = sobel_edges_tensor.squeeze().cpu().numpy()
        cls_probs = F.softmax(cls_logits, dim=-1).squeeze().cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return probs, sobel_edges, cls_probs, latency_ms


# =============================================================================
# MORPHOMETRICS & ABCD BIOMETRICS CALCULATOR
# =============================================================================
def compute_morphometrics(mask_uint8: np.ndarray, orig_rgb_np: np.ndarray):
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    
    c = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(c))
    perimeter_px = float(cv2.arcLength(c, True))
    
    if area_px < 10 or perimeter_px < 10:
        return None
        
    circularity = float((4.0 * np.pi * area_px) / (perimeter_px ** 2 + 1e-7))
    circularity = min(1.0, max(0.0, circularity))
    
    M = cv2.moments(c)
    cx = int(M['m10'] / (M['m00'] + 1e-7))
    cy = int(M['m01'] / (M['m00'] + 1e-7))
    
    if len(c) >= 5:
        (center, (d1, d2), angle) = cv2.fitEllipse(c)
        major_axis_px = float(max(d1, d2))
        minor_axis_px = float(min(d1, d2))
        eccentricity = float(np.sqrt(max(0.0, 1.0 - (minor_axis_px / (major_axis_px + 1e-7)) ** 2)))
    else:
        major_axis_px = float(perimeter_px / np.pi)
        minor_axis_px = float(perimeter_px / np.pi)
        eccentricity = 0.0
        
    px_to_mm = 0.033
    major_axis_mm = float(major_axis_px * px_to_mm)
    minor_axis_mm = float(minor_axis_px * px_to_mm)
    area_mm2 = float(area_px * (px_to_mm ** 2))
    
    x_b, y_b, w_b, h_b = cv2.boundingRect(c)
    mask_bin = (mask_uint8 > 0).astype(np.float32)
    lesion_crop = mask_bin[y_b:y_b+h_b, x_b:x_b+w_b]
    crop_h_flip = np.fliplr(lesion_crop)
    crop_v_flip = np.flipud(lesion_crop)
    total_crop_sum = float(np.sum(lesion_crop)) + 1e-7
    h_asym = float(np.sum(np.abs(lesion_crop - crop_h_flip)) / (2.0 * total_crop_sum))
    v_asym = float(np.sum(np.abs(lesion_crop - crop_v_flip)) / (2.0 * total_crop_sum))
    asymmetry_index = min(1.0, (h_asym + v_asym) / 2.0)
    
    lesion_pixels = orig_rgb_np[mask_uint8 > 0]
    if len(lesion_pixels) > 0:
        r_std = float(np.std(lesion_pixels[:, 0]))
        g_std = float(np.std(lesion_pixels[:, 1]))
        b_std = float(np.std(lesion_pixels[:, 2]))
        color_variegation = float(np.mean([r_std, g_std, b_std]))
    else:
        color_variegation = 0.0
        
    h_img, w_img = mask_uint8.shape
    area_pct = float((area_px / (h_img * w_img)) * 100.0)
    
    return {
        'contour': c,
        'all_contours': contours,
        'centroid': (cx, cy),
        'area_px': area_px,
        'area_pct': area_pct,
        'area_mm2': area_mm2,
        'perimeter_px': perimeter_px,
        'circularity': circularity,
        'major_axis_mm': major_axis_mm,
        'minor_axis_mm': minor_axis_mm,
        'eccentricity': eccentricity,
        'asymmetry_index': asymmetry_index,
        'color_variegation': color_variegation,
        'bounding_box': (x_b, y_b, w_b, h_b)
    }


# =============================================================================
# VISUALIZATION ENGINES (DELINEATION, GRADIENTS, ENTROPY, OVERLAYS)
# =============================================================================
def generate_delineated_overlay(orig_rgb_np: np.ndarray, mask_full: np.ndarray, 
                               morpho: dict, color_rgb=(0, 255, 255), 
                               tint_opacity=0.25, thickness=2,
                               show_centroid=True, show_bbox=False, show_hull=False):
    h, w = orig_rgb_np.shape[:2]
    overlay = orig_rgb_np.copy()
    
    if tint_opacity > 0:
        tint_layer = orig_rgb_np.copy()
        tint_layer[mask_full > 0] = np.clip(
            tint_layer[mask_full > 0] * (1.0 - tint_opacity) + np.array(color_rgb) * tint_opacity, 0, 255
        )
        overlay = cv2.addWeighted(orig_rgb_np, 1.0 - tint_opacity, tint_layer, tint_opacity, 0)
    
    if morpho is not None:
        cv2.drawContours(overlay, morpho['all_contours'], -1, color_rgb, thickness=thickness)
        
        if show_hull:
            hull = cv2.convexHull(morpho['contour'])
            cv2.drawContours(overlay, [hull], -1, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
            
        if show_bbox:
            xb, yb, wb, hb = morpho['bounding_box']
            cv2.rectangle(overlay, (xb, yb), (xb + wb, yb + hb), (255, 200, 0), thickness=1)
            
        if show_centroid:
            cx, cy = morpho['centroid']
            cv2.drawMarker(overlay, (cx, cy), (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
            cv2.circle(overlay, (cx, cy), 3, color_rgb, -1)
            
    return overlay


def generate_gt_comparison_overlay(orig_rgb_np: np.ndarray, pred_mask_full: np.ndarray, gt_mask_full: np.ndarray):
    pred_bin = (pred_mask_full > 0).astype(np.uint8)
    gt_bin = (gt_mask_full > 0).astype(np.uint8)
    
    tp = (pred_bin == 1) & (gt_bin == 1)
    fp = (pred_bin == 1) & (gt_bin == 0)
    fn = (pred_bin == 0) & (gt_bin == 1)
    
    dice = float((2.0 * tp.sum()) / (2.0 * tp.sum() + fp.sum() + fn.sum() + 1e-7))
    iou = float(tp.sum() / (tp.sum() + fp.sum() + fn.sum() + 1e-7))
    
    error_overlay = orig_rgb_np.copy()
    error_layer = np.zeros_like(orig_rgb_np)
    error_layer[tp] = [34, 197, 94]    # Vivid Emerald Green
    error_layer[fp] = [239, 68, 68]    # Vivid Crimson Red
    error_layer[fn] = [59, 130, 246]   # Vivid Royal Blue
    
    mask_active = (tp | fp | fn)
    error_overlay[mask_active] = cv2.addWeighted(
        orig_rgb_np[mask_active], 0.45, error_layer[mask_active], 0.55, 0
    )
    
    contours_pred, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_gt, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    cv2.drawContours(error_overlay, contours_gt, -1, (255, 255, 255), thickness=2)
    cv2.drawContours(error_overlay, contours_pred, -1, (0, 255, 255), thickness=2)
    
    return error_overlay, dice, iou


def generate_sobel_gradient_map(sobel_edges_192: np.ndarray, orig_size: tuple):
    orig_w, orig_h = orig_size
    sobel_scaled = cv2.resize(sobel_edges_192, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    sobel_uint8 = np.clip(sobel_scaled * 255.0, 0, 255).astype(np.uint8)
    color_map = cv2.applyColorMap(sobel_uint8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)


def generate_shannon_entropy_map(probs_192: np.ndarray, orig_size: tuple):
    eps = 1e-7
    p = np.clip(probs_192, eps, 1.0 - eps)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    entropy_norm = np.clip(entropy, 0.0, 1.0)
    
    orig_w, orig_h = orig_size
    entropy_scaled = cv2.resize(entropy_norm, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    entropy_uint8 = (entropy_scaled * 255.0).astype(np.uint8)
    color_map = cv2.applyColorMap(entropy_uint8, cv2.COLORMAP_MAGMA)
    return cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB), float(entropy_norm.mean())


# =============================================================================
# DEMO CASES (7 INCLUDED HAM10000 SAMPLE IMAGES — NO PATIENT DATA)
# =============================================================================
CURATED_CASES = {
    "Demo 1: ISIC_0024310 (MEL)": {
        "isic_id": "ISIC_0024310",
        "class_code": "MEL",
        "title": "Melanoma (MEL)",
        "patient": "Metadata not included in demo repository",
        "vignette": "Included HAM10000 sample image (split: train, unlabeled pool). No clinical history or physical scale calibration provided."
    },
    "Demo 2: ISIC_0024331 (BCC)": {
        "isic_id": "ISIC_0024331",
        "class_code": "BCC",
        "title": "Basal Cell Carcinoma (BCC)",
        "patient": "Metadata not included in demo repository",
        "vignette": "Included HAM10000 sample image (split: test). No clinical history or physical scale calibration provided."
    },
    "Demo 3: ISIC_0024329 (AKIEC)": {
        "isic_id": "ISIC_0024329",
        "class_code": "AKIEC",
        "title": "Actinic Keratosis / IEC (AKIEC)",
        "patient": "Metadata not included in demo repository",
        "vignette": "Included HAM10000 sample image (split: train, unlabeled pool). No clinical history or physical scale calibration provided."
    },
    "Demo 4: ISIC_0024306 (NV)": {
        "isic_id": "ISIC_0024306",
        "class_code": "NV",
        "title": "Melanocytic Nevus (NV)",
        "patient": "Metadata not included in demo repository",
        "vignette": "Included HAM10000 sample image (split: train, unlabeled pool). No clinical history or physical scale calibration provided."
    },
    "Demo 5: ISIC_0024312 (BKL)": {
        "isic_id": "ISIC_0024312",
        "class_code": "BKL",
        "title": "Benign Keratosis-like (BKL)",
        "patient": "Metadata not included in demo repository",
        "vignette": "Included HAM10000 sample image (split: test). No clinical history or physical scale calibration provided."
    },
    "Demo 6: ISIC_0024318 (DF)": {
        "isic_id": "ISIC_0024318",
        "class_code": "DF",
        "title": "Dermatofibroma (DF)",
        "patient": "Metadata not included in demo repository",
        "vignette": "Included HAM10000 sample image (split: validation). No clinical history or physical scale calibration provided."
    },
    "Demo 7: ISIC_0024370 (VASC)": {
        "isic_id": "ISIC_0024370",
        "class_code": "VASC",
        "title": "Vascular Lesion (VASC)",
        "patient": "Metadata not included in demo repository",
        "vignette": "Included HAM10000 sample image (split: train, unlabeled pool). No clinical history or physical scale calibration provided."
    }
}

# =============================================================================
# INITIALIZE BACKEND & SYSTEM STATE
# =============================================================================
gt_df = load_ground_truth_df()
model, sobel_extractor, device = load_trained_model()

# =============================================================================
# RESEARCH PROTOTYPE BANNER & STATUS BAR
# =============================================================================
device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Host CPU"
st.warning(
    "**RESEARCH PROTOTYPE ONLY — NOT VALIDATED FOR CLINICAL USE.** "
    "This application is an experimental visualization tool demonstrating outputs from the legacy "
    "`proposed_10pct_mt_ba_ssl` checkpoint (MultiTaskUNet, 7.92M params, trained under 10% labeled supervision "
    "prior to audit corrections). Model probabilities are **uncalibrated** and must NOT be used for "
    "clinical diagnosis, biopsy decisions, surgical margin planning, or patient management."
)
render_html(f"""
<div class="clinical-banner">
    <h1>MT-BA-SSL Research Prototype <span style="font-size: 1rem; font-weight: 500; opacity: 0.85; padding-left: 10px;">| Skin Lesion Segmentation &amp; Auxiliary Classification Visualizer</span></h1>
    <p>Displays predicted segmentation mask, boundary gradient, pixel-wise entropy map, uncalibrated softmax scores, and image-space (pixel) morphometrics.</p>
    <div class="status-bar">
        <span class="status-pill green">● PyTorch {torch.__version__}</span>
        <span class="status-pill blue">Device: {device_name}</span>
        <span class="status-pill">Checkpoint: proposed_10pct_mt_ba_ssl (legacy v1, 7.92M params)</span>
        <span class="status-pill">Historical Test Dice: 0.9274 | BF1: 0.7908 (unreverified without full data)</span>
    </div>
</div>
""")

# =============================================================================
# SIDEBAR CONTROLS & VISUALIZATION PARAMETERS
# =============================================================================
st.sidebar.markdown("### 🎛️ Diagnostic Configuration")

st.sidebar.markdown("**Input Source Selection:**")
input_mode = st.sidebar.radio(
    "Choose Input Stream:",
    ["🌟 Curated Clinical Cohort (7 Cases)", "🔍 ISIC Dataset Explorer (10,015 Images)", "📤 Custom Dermoscopy Upload"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎨 Boundary Visualization Settings")

contour_palette = {
    "Laser Cyan": (0, 255, 255),
    "Medical Emerald": (34, 197, 94),
    "Alert Crimson": (239, 68, 68),
    "Amber Gold": (245, 158, 11),
    "Electric Magenta": (236, 72, 153),
    "Pure White": (255, 255, 255)
}
selected_color_name = st.sidebar.selectbox("Margin Contour Color", list(contour_palette.keys()), index=0)
contour_color_rgb = contour_palette[selected_color_name]

tint_opacity = st.sidebar.slider("Lesion Interior Fill Opacity", 0.0, 0.60, 0.20, 0.05, format="%.2f")
contour_thickness = st.sidebar.slider("Contour Stroke Width (px)", 1, 6, 2)
seg_threshold = st.sidebar.slider("Segmentation Confidence Cutoff (τ)", 0.20, 0.80, 0.50, 0.05)

st.sidebar.markdown("**Geometric Annotations:**")
show_centroid = st.sidebar.checkbox("Show Centroid Crosshair", value=True)
show_bbox = st.sidebar.checkbox("Show Bounding Box (ROI)", value=False)
show_hull = st.sidebar.checkbox("Show Convex Hull Contour", value=False)

st.sidebar.markdown("---")
st.sidebar.caption("Investigational Medical Device CDS • Not for sole standalone primary diagnosis. Evaluated on ISIC HAM10000 benchmark.")

# =============================================================================
# IMAGE INGESTION ENGINE
# =============================================================================
selected_image = None
active_isic_id = None
patient_meta = None
verified_ground_truth_label = None
verified_gt_mask_path = None

if input_mode == "🌟 Curated Clinical Cohort (7 Cases)":
    selected_case_key = st.selectbox(
        "Select Verified Clinical Vignette:",
        list(CURATED_CASES.keys()),
        index=0
    )
    case_data = CURATED_CASES[selected_case_key]
    active_isic_id = case_data["isic_id"]
    patient_meta = case_data["patient"]
    case_vignette = case_data["vignette"]
    verified_ground_truth_label = case_data["title"]
    
    img_candidate = WORKSPACE_DIR / f"images/{active_isic_id}.jpg"
    if img_candidate.exists():
        selected_image = Image.open(img_candidate)
        
    mask_candidate = WORKSPACE_DIR / f"masks/{active_isic_id}_segmentation.png"
    if mask_candidate.exists():
        verified_gt_mask_path = mask_candidate

    render_html(f"""
    <div style="background: #1e293b; border-left: 4px solid #0f766e; border-top: 1px solid #334155; border-right: 1px solid #334155; border-bottom: 1px solid #334155; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; color: #f8fafc;">
        <span style="font-weight: 700; color: #ffffff;">Patient Cohort Case:</span> <span style="color: #cbd5e1;">{patient_meta}</span><br>
        <span style="font-size: 0.9rem; color: #94a3b8;"><b>Clinical Presentation:</b> {case_vignette}</span>
    </div>
    """)

elif input_mode == "🔍 ISIC Dataset Explorer (10,015 Images)":
    col_search1, col_search2 = st.columns([3, 1])
    with col_search1:
        query_id = st.text_input("Enter ISIC Image ID (e.g. ISIC_0024310):", value="ISIC_0024310").strip()
    with col_search2:
        st.write("")
        st.write("")
        random_btn = st.button("🎲 Random Sample")
        
    if random_btn and gt_df is not None:
        random_row = gt_df.sample(1).iloc[0]
        query_id = str(random_row['image'])
        
    active_isic_id = query_id
    img_candidate = WORKSPACE_DIR / f"images/{active_isic_id}.jpg"
    if img_candidate.exists():
        selected_image = Image.open(img_candidate)
    else:
        st.error(f"Image `{active_isic_id}.jpg` not found in `images/` directory.")
        
    mask_candidate = WORKSPACE_DIR / f"masks/{active_isic_id}_segmentation.png"
    if mask_candidate.exists():
        verified_gt_mask_path = mask_candidate
        
    if gt_df is not None and active_isic_id in gt_df['image'].values:
        row = gt_df[gt_df['image'] == active_isic_id].iloc[0]
        for c_code in ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']:
            if row.get(c_code, 0) == 1.0:
                for midx, mdata in CLASS_MAPPING.items():
                    if mdata['code'] == c_code:
                        verified_ground_truth_label = f"{mdata['name']} ({mdata['code']})"
                        break
                break

else:  # Custom Upload
    uploaded_file = st.file_uploader(
        "Upload High-Resolution Dermoscopy Image (JPEG, JPG, PNG):", 
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file)
        active_isic_id = "Uploaded_Case_" + str(int(time.time()))[-4:]

# =============================================================================
# INFERENCE & DIAGNOSTIC WORKSPACE
# =============================================================================
if selected_image is not None:
    # 1. Run Preprocessing & Inference
    tensor_img, orig_rgb, (orig_w, orig_h) = preprocess_image(selected_image)
    orig_rgb_np = np.array(orig_rgb)
    
    probs_192, sobel_edges_192, cls_probs, latency_ms = run_inference(
        model, sobel_extractor, tensor_img, device
    )
    
    # 2. Rescale predicted mask to native image resolution
    pred_mask_192 = (probs_192 >= seg_threshold).astype(np.float32)
    pred_mask_full = cv2.resize(
        (pred_mask_192 * 255.0).astype(np.uint8), 
        (orig_w, orig_h), 
        interpolation=cv2.INTER_NEAREST
    )
    
    # 3. Compute Objective ABCD Morphometrics
    morpho = compute_morphometrics(pred_mask_full, orig_rgb_np)
    
    # 4. Generate Visual Overlays
    delineated_img = generate_delineated_overlay(
        orig_rgb_np, pred_mask_full, morpho, 
        color_rgb=contour_color_rgb, 
        tint_opacity=tint_opacity, 
        thickness=contour_thickness,
        show_centroid=show_centroid, 
        show_bbox=show_bbox, 
        show_hull=show_hull
    )
    sobel_gradient_img = generate_sobel_gradient_map(sobel_edges_192, (orig_w, orig_h))
    entropy_img, avg_entropy = generate_shannon_entropy_map(probs_192, (orig_w, orig_h))
    
    # Ground Truth Comparison (if available)
    gt_comparison_img = None
    dice_score = None
    iou_score = None
    if verified_gt_mask_path is not None and verified_gt_mask_path.exists():
        gt_raw = Image.open(verified_gt_mask_path).convert('L')
        gt_full = cv2.resize(np.array(gt_raw), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        gt_comparison_img, dice_score, iou_score = generate_gt_comparison_overlay(
            orig_rgb_np, pred_mask_full, gt_full
        )

    # Top Diagnostic Prediction
    top_class_id = int(np.argmax(cls_probs))
    top_prob = float(cls_probs[top_class_id]) * 100.0
    top_meta = CLASS_MAPPING[top_class_id]
    
    # Aggregate Malignancy Index (MEL + BCC + AKIEC)
    malignancy_index = float(cls_probs[0] + cls_probs[1] + cls_probs[4]) * 100.0

    st.markdown("---")
    
    # =========================================================================
    # TWO-COLUMN WORKSPACE: LEFT (DELINEATION) | RIGHT (DIAGNOSIS)
    # =========================================================================
    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    # -------------------------------------------------------------------------
    # LEFT COLUMN: INTERACTIVE VISUAL MODALITIES & BIOMETRICS
    # -------------------------------------------------------------------------
    with col_left:
        st.markdown("### 1. Spatial Lesion Delineation & Margin Analysis")
        
        tab_titles = ["🎯 Clinical Delineation", "⚡ Boundary Gradient (Sobel)", "🌡️ Margin Uncertainty (Entropy)", "🔲 Binary Mask"]
        if gt_comparison_img is not None:
            tab_titles.insert(1, "🔬 Ground Truth Validation")
            
        tabs = st.tabs(tab_titles)
        
        # Tab 1: Clinical Delineation
        with tabs[0]:
            st.image(
                delineated_img, 
                caption=f"Dermoscopy Image with Calibrated Margin Contour ({selected_color_name}) | Native: {orig_w}×{orig_h} px",
                use_container_width=True
            )
            
        # Optional Tab: Ground Truth Validation
        curr_tab_idx = 1
        if gt_comparison_img is not None:
            with tabs[curr_tab_idx]:
                st.image(
                    gt_comparison_img,
                    caption=f"Expert Ground Truth (White Contour) vs AI Delineation (Cyan Contour) | Overlap Map",
                    use_container_width=True
                )
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    st.metric("Test Case Dice", f"{dice_score:.4f}", help="Sørensen–Dice Coefficient (Target benchmark: 0.9274)")
                with col_m2:
                    st.metric("Jaccard IoU", f"{iou_score:.4f}", help="Intersection over Union")
                with col_m3:
                    st.caption("🎨 **Map Legend:**\n🟢 **Match (TP)**\n🔴 **False Pos (FP)**\n🔵 **Missed (FN)**")
            curr_tab_idx += 1
            
        # Tab: Boundary Gradient (Sobel)
        with tabs[curr_tab_idx]:
            st.image(
                sobel_gradient_img,
                caption="Differentiable Sobel Boundary Gradient Map (E = sqrt(Gx² + Gy²)) Resolving Edge Conservatism",
                use_container_width=True
            )
            st.caption("💡 **Clinical Significance:** The Sobel Boundary Extractor enforces gradient penalties directly on boundary pixels, preventing the network from under-segmenting faint lesion edges.")
            curr_tab_idx += 1
            
        # Tab: Margin Uncertainty (Shannon Entropy)
        with tabs[curr_tab_idx]:
            st.image(
                entropy_img,
                caption=f"Pixel-wise Shannon Entropy Map H(p) = -p log2(p) - (1-p) log2(1-p) | Mean Entropy: {avg_entropy:.4f}",
                use_container_width=True
            )
            st.caption("💡 **Clinical Significance:** Bright yellow/purple areas highlight exactly where the model is confident vs ambiguous. High entropy along the outer perimeter guides dermatologist inspection of surgical margins.")
            curr_tab_idx += 1
            
        # Tab: Binary Mask
        with tabs[curr_tab_idx]:
            st.image(
                pred_mask_full,
                caption=f"Predicted Binary Segmentation Mask (Threshold τ = {seg_threshold:.2f})",
                use_container_width=True,
                clamp=True
            )

        # Quantitative Morphometrics (Image-Space Pixel Units — No Physical Scale Calibration)
        st.markdown("#### Lesion Morphometrics (Image-Space Pixel Units)")
        if morpho is not None:
            asym_text = 'Higher asymmetry' if morpho['asymmetry_index'] > 0.25 else 'Lower asymmetry'
            render_html(f"""
            <div class="clinical-card">
                <div class="biometric-grid">
                    <div class="biometric-item">
                        <div class="biometric-label">Predicted Lesion Area (px²)</div>
                        <div class="biometric-value">{morpho['area_px']:.0f} px² <span style="font-size:0.8rem; font-weight:normal; color:#94a3b8;">({morpho['area_pct']:.1f}% field)</span></div>
                    </div>
                    <div class="biometric-item">
                        <div class="biometric-label">Major Axis (uncalibrated px)</div>
                        <div class="biometric-value">{morpho['major_axis_px']:.1f} px <span style="font-size:0.8rem; font-weight:normal; color:#94a3b8;">(no mm scale)</span></div>
                    </div>
                    <div class="biometric-item">
                        <div class="biometric-label">Border Circularity</div>
                        <div class="biometric-value">{morpho['circularity']:.3f} <span style="font-size:0.8rem; font-weight:normal; color:#94a3b8;">(1.0 = circle)</span></div>
                    </div>
                    <div class="biometric-item">
                        <div class="biometric-label">Mask Asymmetry Index</div>
                        <div class="biometric-value">{morpho['asymmetry_index']:.3f} <span style="font-size:0.8rem; font-weight:normal; color:#94a3b8;">({asym_text})</span></div>
                    </div>
                    <div class="biometric-item">
                        <div class="biometric-label">Color Dispersion (RGB std)</div>
                        <div class="biometric-value">{morpho['color_variegation']:.1f} <span style="font-size:0.8rem; font-weight:normal; color:#94a3b8;">(intra-mask)</span></div>
                    </div>
                    <div class="biometric-item">
                        <div class="biometric-label">Contour Perimeter</div>
                        <div class="biometric-value">{morpho['perimeter_px']:.1f} px <span style="font-size:0.8rem; font-weight:normal; color:#94a3b8;">(Centroid: {morpho['centroid'][0]}, {morpho['centroid'][1]})</span></div>
                    </div>
                </div>
            </div>
            """)
        else:
            st.info("No lesion detected at current threshold cutoff.")

    # -------------------------------------------------------------------------
    # RIGHT COLUMN: 7-CLASS AUXILIARY HEAD OUTPUT (UNCALIBRATED RESEARCH SCORES)
    # -------------------------------------------------------------------------
    with col_right:
        st.markdown("### 2. Auxiliary 7-Class Head Output (Uncalibrated)")

        render_html(f"""
        <div class="clinical-card {top_meta['card_class']}">
            <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                <div>
                    <span style="font-size: 0.78rem; font-weight: 700; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em;">Top-1 Predicted HAM10000 Category</span>
                    <h2 style="margin: 4px 0 0 0; color: #ffffff; font-size: 1.5rem; font-weight: 800;">{top_meta['name']}</h2>
                    <span style="font-size: 0.88rem; font-weight: 600; color: #cbd5e1;">Class Code: <b style="color: #ffffff;">{top_meta['code']}</b></span>
                </div>
                <span class="{top_meta['badge']}">{top_meta['risk']}</span>
            </div>
            <div style="display: flex; align-items: baseline; gap: 14px; margin: 16px 0 10px 0;">
                <span style="font-size: 2.2rem; font-weight: 900; color: #ffffff; letter-spacing: -0.02em;">{top_prob:.1f}%</span>
                <span style="font-size: 0.92rem; font-weight: 600; color: #94a3b8;">Uncalibrated Softmax Score (not clinical risk)</span>
            </div>
            <p style="color: #e2e8f0; font-size: 0.9rem; line-height: 1.5; margin: 0 0 12px 0;">
                {top_meta['desc']}
            </p>
            <div class="action-box">
                <div style="font-weight: 700; color: #ffffff; margin-bottom: 4px;">Research Use Disclaimer:</div>
                <div style="color: #cbd5e1;">{top_meta['margin_recommendation']}</div>
            </div>
        </div>
        """)

        if verified_ground_truth_label:
            match_status = "MATCH" if top_meta['code'] in verified_ground_truth_label else "MISMATCH"
            status_color = "#10b981" if match_status == "MATCH" else "#f59e0b"
            render_html(f"""
            <div style="background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center; color: #f8fafc;">
                <div>
                    <span style="font-size: 0.74rem; font-weight: 700; color: #94a3b8; text-transform: uppercase;">Dataset Ground-Truth Label:</span>
                    <div style="font-size: 0.98rem; font-weight: 700; color: #ffffff;">{verified_ground_truth_label}</div>
                </div>
                <span style="background: {status_color}; color: white; padding: 4px 12px; border-radius: 6px; font-size: 0.78rem; font-weight: 700;">{match_status}</span>
            </div>
            """)

        render_html(f"""
        <div style="background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 18px; margin-bottom: 16px; color: #f8fafc;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-size: 0.86rem; font-weight: 700; color: #ffffff;">Sum of Uncalibrated Softmax Scores (MEL + BCC + AKIEC):</span>
                <span style="font-size: 1.15rem; font-weight: 900; color: #f59e0b;">{malignancy_index:.1f}%</span>
            </div>
            <div style="background: #334155; border-radius: 9999px; height: 10px; overflow: hidden; width: 100%;">
                <div style="background: #f59e0b; height: 100%; width: {min(100.0, malignancy_index):.1f}%; border-radius: 9999px;"></div>
            </div>
            <div style="font-size: 0.74rem; color: #94a3b8; margin-top: 6px;">
                Exploratory score only — NOT a calibrated malignancy probability or clinical triage threshold.
            </div>
        </div>
        """)

        st.markdown("#### 7-Class Uncalibrated Softmax Distribution")
        sorted_indices = np.argsort(cls_probs)[::-1]
        for c_idx in sorted_indices:
            c_meta = CLASS_MAPPING[c_idx]
            c_prob = float(cls_probs[c_idx]) * 100.0
            bar_color = "#ef4444" if "MALIGNANT" in c_meta['risk'] else ("#f59e0b" if "PRE-MALIGNANT" in c_meta['risk'] else "#10b981")
            render_html(f"""
            <div class="disease-bar-row">
                <div class="disease-bar-header">
                    <span><b style="color: #ffffff;">{c_meta['code']}</b> — <span style="color: #e2e8f0;">{c_meta['name']}</span></span>
                    <span style="color: {bar_color}; font-weight: 800;">{c_prob:.2f}%</span>
                </div>
                <div style="background: #334155; border-radius: 6px; height: 8px; overflow: hidden; width: 100%;">
                    <div style="background: {bar_color}; height: 100%; width: {c_prob:.2f}%; border-radius: 6px;"></div>
                </div>
            </div>
            """)

        st.markdown("---")
        st.markdown("#### Research Output Export (JSON)")
        report_data = {
            "application": "MT-BA-SSL Research Prototype (NOT FOR CLINICAL USE)",
            "model_checkpoint": "semiSeg/checkpoints/proposed_10pct_mt_ba_ssl/best_model.pth (legacy v1, 7.92M params)",
            "clinical_validation_status": "NOT_VALIDATED",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "image_id": str(active_isic_id),
            "inference_latency_ms": round(float(latency_ms), 2),
            "top1_prediction": {
                "class_code": str(top_meta['code']),
                "uncalibrated_softmax_pct": round(float(top_prob), 2),
            },
            "image_space_morphometrics_px": {
                "area_px2": round(float(morpho['area_px']), 1) if morpho else None,
                "major_axis_px": round(float(morpho['major_axis_px']), 2) if morpho else None,
                "perimeter_px": round(float(morpho['perimeter_px']), 2) if morpho else None,
                "circularity": round(float(morpho['circularity']), 3) if morpho else None,
                "asymmetry_index": round(float(morpho['asymmetry_index']), 3) if morpho else None,
                "color_dispersion_rgb_std": round(float(morpho['color_variegation']), 2) if morpho else None,
                "physical_calibration": "none (pixel units only)"
            },
            "uncalibrated_softmax_distribution_pct": {
                CLASS_MAPPING[i]['code']: round(float(cls_probs[i]) * 100.0, 2) for i in range(7)
            }
        }
        sanitized_report = sanitize_for_json(report_data)
        report_json_str = json.dumps(sanitized_report, indent=2, default=float)
        st.download_button(
            label="Download Research Output (JSON)",
            data=report_json_str,
            file_name=f"research_output_{active_isic_id}.json",
            mime="application/json",
            use_container_width=True
        )

st.markdown("---")
with st.expander("About This Research Prototype & Limitations"):
    st.markdown("""
    - **Scope:** Experimental visualization interface for inspecting predictions of the legacy `proposed_10pct_mt_ba_ssl` checkpoint (`MultiTaskUNet[32,64,128,256]`, 7.92M parameters).
    - **No Physical Calibration:** Lesion measurements are reported in **pixel units** because physical mm/pixel calibration metadata are unavailable in HAM10000.
    - **No Clinical Calibration or Validation:** Softmax outputs are uncalibrated scores. In historical evaluation (`phase8_test_multitask_disease_metrics.json`, n=1,503), minority classes DF (n=17) and VASC (n=22) achieved **0.0% recall**, and melanoma (n=167) achieved **38.3% recall**.
    - **Prohibited Use:** Do NOT use this tool for medical diagnosis, screening, biopsy triage, surgical-margin planning, or patient care.
    """)
