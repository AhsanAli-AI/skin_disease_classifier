"""
================================================================================
  Skin Disease Classifier — Streamlit Web App
  Run: streamlit run app.py
================================================================================
"""

import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io

# ── Streamlit
import streamlit as st

# ── Local imports
sys.path.insert(0, str(Path(__file__).parent / "src"))
from dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from model   import get_model, UNKNOWN_THRESHOLD
from torchvision import transforms

# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pth"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DISEASE_INFO = {
    "Chickenpox": {
        "emoji"      : "🔴",
        "color"      : "#E63946",
        "description": "A highly contagious viral infection caused by the Varicella-zoster virus.",
        "symptoms"   : "Itchy blisters, fever, fatigue",
        "action"     : "Rest and take antihistamines. Consult a doctor if symptoms are severe.",
        "contagious" : "Yes — very high",
    },
    "Measles": {
        "emoji"      : "🟠",
        "color"      : "#F4A261",
        "description": "A respiratory infection caused by Paramyxovirus — one of the most contagious diseases in the world.",
        "symptoms"   : "Rash, high fever, cough, runny nose",
        "action"     : "Isolate immediately, rest, and seek medical attention.",
        "contagious" : "Yes — extremely contagious",
    },
    "Monkeypox": {
        "emoji"      : "🟡",
        "color"      : "#E9C46A",
        "description": "A zoonotic disease caused by Orthopoxvirus — similar to smallpox but less severe.",
        "symptoms"   : "Rash, fever, swollen lymph nodes",
        "action"     : "Isolate immediately and contact a healthcare provider.",
        "contagious" : "Yes — through close contact",
    },
    "Normal": {
        "emoji"      : "✅",
        "color"      : "#2A9D8F",
        "description": "No disease detected. The skin appears healthy.",
        "symptoms"   : "No symptoms",
        "action"     : "No action required.",
        "contagious" : "No",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Disease Classifier",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0F172A; color: #E2E8F0; }
    [data-testid="stSidebar"] {
        background-color: #1E293B;
        border-right: 1px solid #334155;
    }
    .result-card {
        background: #1E293B;
        border-radius: 16px;
        padding: 24px;
        border: 1px solid #334155;
        margin: 10px 0;
    }
    .metric-card {
        background: #0F172A;
        border-radius: 12px;
        padding: 16px;
        border: 1px solid #334155;
        text-align: center;
    }
    .unknown-card {
        background: #1E293B;
        border-radius: 16px;
        padding: 24px;
        border: 2px solid #EF4444;
        margin: 10px 0;
    }
    .header-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60A5FA, #A78BFA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .header-sub {
        color: #94A3B8;
        font-size: 1rem;
        margin-top: 4px;
    }
    .disclaimer {
        background: #1E293B;
        border-left: 4px solid #EF4444;
        border-radius: 8px;
        padding: 12px 16px;
        color: #94A3B8;
        font-size: 0.85rem;
        margin-top: 16px;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display:none;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model loader (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = get_model(freeze_backbone=False).to(DEVICE)
    if not MODEL_PATH.exists():
        return None
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def preprocess(img: Image.Image) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transform(img.convert("RGB")).unsqueeze(0)


def make_prob_chart(probs: dict, predicted: str) -> bytes:
    """Horizontal bar chart as PNG bytes."""
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor("#1E293B")
    ax.set_facecolor("#1E293B")

    labels  = list(probs.keys())
    values  = [probs[l] * 100 for l in labels]
    colors  = ["#2A9D8F" if l == "Normal"
               else "#60A5FA" if l == predicted
               else "#475569"
               for l in labels]

    bars = ax.barh(labels, values, color=colors,
                   edgecolor="#0F172A", linewidth=1.5, height=0.55)

    for bar, val in zip(bars, values):
        ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", color="#E2E8F0",
                fontsize=10, fontweight="bold")

    ax.axvline(x=UNKNOWN_THRESHOLD * 100, color="#EF4444",
               linestyle="--", alpha=0.7, linewidth=1.5,
               label=f"Unknown threshold ({int(UNKNOWN_THRESHOLD*100)}%)")

    ax.set_xlim(0, 118)
    ax.set_xlabel("Confidence (%)", color="#94A3B8", fontsize=9)
    ax.tick_params(colors="#E2E8F0")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(fontsize=8, facecolor="#1E293B",
              labelcolor="#94A3B8", edgecolor="#334155")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150,
                bbox_inches="tight", facecolor="#1E293B")
    plt.close()
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 Skin Disease Classifier")
    st.markdown("---")

    st.markdown("### ⚙️ Settings")
    threshold = st.slider(
        "Unknown Threshold",
        min_value=0.40, max_value=0.95,
        value=float(UNKNOWN_THRESHOLD),
        step=0.05,
        help="If confidence is below this value, the result will be marked as 'Unknown'"
    )

    st.markdown("---")
    st.markdown("### 📋 Supported Diseases")
    for cls, info in DISEASE_INFO.items():
        if cls != "Normal":
            st.markdown(f"{info['emoji']} **{cls}**")
    st.markdown("✅ **Normal Skin**")

    st.markdown("---")
    st.markdown("### ℹ️ Model Info")
    st.markdown("""
    - **Architecture:** ResNet50
    - **Transfer Learning:** ImageNet
    - **Classes:** 4
    - **Input Size:** 224×224
    """)

    st.markdown("---")
    st.markdown("""
    <div style='color:#64748B; font-size:0.75rem;'>
    ⚠️ For educational purposes only.<br>
    Please consult a doctor for medical diagnosis.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────────────

# Header
st.markdown("""
<div style='text-align:center; padding: 20px 0 10px 0;'>
    <div class='header-title'>🏥 Skin Disease Classifier</div>
    <div class='header-sub'>ResNet50 Transfer Learning — Chickenpox · Measles · Monkeypox · Normal</div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Load model
model = load_model()
if model is None:
    st.error("❌ **Model not found!** Please train first: `python src/train.py`")
    st.stop()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍 Single Image Predict", "📂 Batch Predict (Multiple Images)"])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Image
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Upload Skin Image")

    uploaded = st.file_uploader(
        "Supported formats: JPG, PNG, JPEG, BMP",
        type=["jpg", "jpeg", "png", "bmp"],
        key="single"
    )

    if uploaded:
        img = Image.open(uploaded).convert("RGB")

        col1, col2 = st.columns([1, 1.4], gap="large")

        with col1:
            st.image(img, caption=uploaded.name,
                     use_container_width=True)

        with col2:
            with st.spinner("🔍 Analyzing image..."):
                tensor = preprocess(img).to(DEVICE)
                result = model.predict_with_unknown(
                    tensor, CLASSES, threshold
                )

            pred       = result["predicted_class"]
            conf       = result["confidence"] * 100
            is_unknown = result["is_unknown"]
            all_probs  = result["all_probs"]

            # ── Result card ────────────────────────────────────────────────
            if is_unknown:
                st.markdown(f"""
                <div class='unknown-card'>
                    <h2 style='color:#EF4444; margin:0'>⚠️ Unknown Disease Detected</h2>
                    <p style='color:#94A3B8; margin:8px 0 0 0'>
                        The model could not identify this skin condition.<br>
                        <strong style='color:#F87171'>Please consult a dermatologist immediately.</strong>
                    </p>
                    <p style='color:#64748B; font-size:0.85rem; margin-top:12px'>
                        Confidence: {conf:.1f}% (threshold: {int(threshold*100)}%)
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                info  = DISEASE_INFO.get(pred, {})
                color = info.get("color", "#60A5FA")
                emoji = info.get("emoji", "🔍")
                st.markdown(f"""
                <div class='result-card'>
                    <h2 style='color:{color}; margin:0'>{emoji} {pred}</h2>
                    <p style='color:#94A3B8; margin:8px 0 16px 0; font-size:0.9rem'>
                        {info.get('description','—')}
                    </p>
                    <div style='display:flex; gap:20px; flex-wrap:wrap;'>
                        <div class='metric-card' style='flex:1'>
                            <div style='color:#94A3B8; font-size:0.75rem'>CONFIDENCE</div>
                            <div style='color:{color}; font-size:1.6rem; font-weight:800'>{conf:.1f}%</div>
                        </div>
                        <div class='metric-card' style='flex:1'>
                            <div style='color:#94A3B8; font-size:0.75rem'>CONTAGIOUS</div>
                            <div style='color:#E2E8F0; font-size:1rem; font-weight:600'>{info.get('contagious','—')}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Symptoms & Action
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <div style='color:#94A3B8; font-size:0.75rem; margin-bottom:6px'>🤒 SYMPTOMS</div>
                        <div style='color:#E2E8F0; font-size:0.9rem'>{info.get('symptoms','—')}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <div style='color:#94A3B8; font-size:0.75rem; margin-bottom:6px'>💊 RECOMMENDED ACTION</div>
                        <div style='color:#E2E8F0; font-size:0.9rem'>{info.get('action','—')}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Probability chart ──────────────────────────────────────────
            st.markdown("#### 📊 Class Probabilities")
            chart_bytes = make_prob_chart(all_probs, pred)
            st.image(chart_bytes, use_container_width=True)

        # Disclaimer
        st.markdown("""
        <div class='disclaimer'>
            ⚠️ <strong>Disclaimer:</strong> This tool is for educational purposes only.
            Please consult a qualified dermatologist for any skin condition diagnosis.
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch Predict
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Upload Multiple Images")

    uploaded_batch = st.file_uploader(
        "Select multiple images (hold Ctrl to select more than one)",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        key="batch"
    )

    if uploaded_batch:
        st.markdown(f"**{len(uploaded_batch)} images** uploaded ✅")
        st.markdown("---")

        results_all = []

        with st.spinner(f"🔍 Analyzing {len(uploaded_batch)} images..."):
            for f in uploaded_batch:
                img    = Image.open(f).convert("RGB")
                tensor = preprocess(img).to(DEVICE)
                result = model.predict_with_unknown(tensor, CLASSES, threshold)
                results_all.append((f.name, img, result))

        # ── Summary table ─────────────────────────────────────────────────
        st.markdown("### 📋 Results Summary")

        header_cols = st.columns([2, 2, 1.5, 1.5])
        header_cols[0].markdown("**Image**")
        header_cols[1].markdown("**Prediction**")
        header_cols[2].markdown("**Confidence**")
        header_cols[3].markdown("**Status**")
        st.markdown("---")

        for name, img, result in results_all:
            pred       = result["predicted_class"]
            conf       = result["confidence"] * 100
            is_unknown = result["is_unknown"]
            info       = DISEASE_INFO.get(pred, {})
            emoji      = "⚠️" if is_unknown else info.get("emoji", "🔍")
            color      = "#EF4444" if is_unknown else info.get("color", "#60A5FA")
            status     = "Unknown" if is_unknown else "Detected"

            row = st.columns([2, 2, 1.5, 1.5])
            row[0].markdown(f"📄 `{name}`")
            row[1].markdown(f"{emoji} **{pred}**")
            row[2].markdown(f"`{conf:.1f}%`")
            row[3].markdown(
                f"<span style='color:{color}'>{status}</span>",
                unsafe_allow_html=True
            )

        st.markdown("---")

        # ── Grid view ─────────────────────────────────────────────────────
        st.markdown("### 🖼️ Image Grid")
        cols_per_row = 3
        for i in range(0, len(results_all), cols_per_row):
            batch = results_all[i : i + cols_per_row]
            grid  = st.columns(cols_per_row)
            for j, (name, img, result) in enumerate(batch):
                pred   = result["predicted_class"]
                conf   = result["confidence"] * 100
                info   = DISEASE_INFO.get(pred, {})
                color  = "#EF4444" if result["is_unknown"] else info.get("color","#60A5FA")
                emoji  = "⚠️" if result["is_unknown"] else info.get("emoji","🔍")
                with grid[j]:
                    st.image(img, use_container_width=True)
                    st.markdown(
                        f"<div style='text-align:center; color:{color}; "
                        f"font-weight:700; font-size:0.9rem'>"
                        f"{emoji} {pred}<br>"
                        f"<span style='color:#94A3B8; font-weight:400'>"
                        f"{conf:.1f}%</span></div>",
                        unsafe_allow_html=True
                    )

        # Download summary
        summary_lines = ["Image,Prediction,Confidence,Status"]
        for name, _, result in results_all:
            pred   = result["predicted_class"]
            conf   = f"{result['confidence']*100:.2f}%"
            status = "Unknown" if result["is_unknown"] else "Detected"
            summary_lines.append(f"{name},{pred},{conf},{status}")

        st.download_button(
            label="📥 Download Results as CSV",
            data="\n".join(summary_lines),
            file_name="skin_disease_results.csv",
            mime="text/csv",
        )

        st.markdown("""
        <div class='disclaimer'>
            ⚠️ <strong>Disclaimer:</strong> This tool is for educational purposes only.
            Please consult a qualified dermatologist for any skin condition diagnosis.
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#475569;'>
            <div style='font-size:3rem'>📂</div>
            <div style='font-size:1.1rem; margin-top:12px'>
                Upload multiple images for batch prediction
            </div>
            <div style='font-size:0.85rem; margin-top:8px; color:#334155'>
                Hold Ctrl and click to select multiple files
            </div>
        </div>
        """, unsafe_allow_html=True)