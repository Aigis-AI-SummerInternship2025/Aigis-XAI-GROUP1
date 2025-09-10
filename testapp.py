import os
import streamlit as st
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf
import cv2
import time
from tensorflow.keras.models import load_model
import shap
import io
from datetime import datetime
from fpdf import FPDF
import re

# Initialize session state attributes
if 'last_pathology' not in st.session_state:
    st.session_state.last_pathology = None
# Load the model
model = load_model('agis0001.keras')

# Class labels (must match model output order)
target_names = ['Corrosion', 'Crack', 'normal structure', 'Spalling Concrete']
class_names = target_names

# Streamlit page settings with custom theme
st.set_page_config(
    page_title="Aigis - Pathology Detection AI",
    page_icon="🏗️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling
st.markdown("""
    <style>
        .main { background-color: #000000; padding: 20px; }
        .title { color: #69fc73; font-family: Arial, sans-serif; text-align: center; }
        .caption { font-size: 20px; color: #de7a7a; }
        .highlight { font-weight: bold; }
        .results-box { background-color: #1317fb; border-radius: 10px; padding: 15px; box-shadow: 2px 2px 5px rgba(0, 0, 0, 0.1); margin-top: 20px; }
        .pathology-box { margin-top: 15px; border: 2px solid gold; padding: 10px; border-radius: 5px; }
    </style>
""", unsafe_allow_html=True)

# Title and introduction for Aigis AI
st.markdown('<h1 class="title">🏗️ Aigis - AI for Pathology Detection</h1>', unsafe_allow_html=True)
st.write("**Aigis** is a cutting-edge AI solution dedicated to identifying and analyzing structural pathologies in civil engineering.")

# File uploader for image input
uploaded_file = st.sidebar.file_uploader("Upload an image of a structure", type=["jpg", "jpeg", "png"])

# -------- Utils --------
def preprocess_image(image, target_size=(224, 224)):
    img_array = np.array(image)
    img_resized = cv2.resize(img_array, target_size) / 255.0
    img_array = np.expand_dims(img_resized, axis=0)  # Add batch dimension
    return img_array

def annotate_image(image, predictions, threshold=0.5):
    img = Image.open(image).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    y_offset = 10

    detected = {}
    for i, prob in enumerate(predictions):
        if prob > threshold:
            label = f"{target_names[i]} ({prob:.2f})"
            draw.rectangle([10, y_offset, 200, y_offset + 20], fill="red")
            draw.text((15, y_offset + 2), label, fill="white", font=font)
            y_offset += 30
            detected[target_names[i]] = float(prob)

    return img, detected

def calculate_crack_dimensions(image):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        length = max(w, h) / 10  # Convert to mm (placeholder scale)
        width = min(w, h) / 10   # Convert to mm (placeholder scale)
        return length, width, largest_contour
    else:
        return 0, 0, None

# Eurocode-based diagnosis function (aligned with Eurocode 2)
def eurocode_diagnosis(crack_width):
    if crack_width < 0.2:
        return "Minor crack - No immediate action required."
    elif 0.2 <= crack_width <= 0.3:  # Aligned with Eurocode 2 for XC1
        return "Moderate crack - Monitor and consider repair based on exposure class."
    else:
        return "Severe crack - Immediate repair required."

def generate_pathology_summary(pathologies):
    if not pathologies:
        return "No pathologies detected."
    summary = "Detected Pathologies:\n"
    for pathology, data in pathologies.items():
        summary += f"- {pathology}: Confidence {data['confidence']:.2f}\n"
        if pathology == "Crack" and "dimensions" in data:
            summary += (
                f"  - Dimensions: Length {data['dimensions']['length']:.2f} mm, "
                f"Width {data['dimensions']['width']:.2f} mm\n"
                f"  - Diagnosis: {data['diagnosis']}\n"
            )
    return summary

# ---- SHAP helpers ----
@st.cache_resource
def build_shap_explainer(keras_model, background_batch):
    """
    Build a SHAP GradientExplainer for TF2 Keras models.
    background_batch: numpy array [N, H, W, C] normalized like model input.
    """
    explainer = shap.GradientExplainer(keras_model, background_batch)
    return explainer

def make_background(image_np, copies=8, blur_ks=11):
    """
    Create a small background dataset from blurred/noisy variants of the uploaded image.
    Keeps SHAP fast and self-contained.
    """
    base = image_np.copy()[0]  # [H, W, C], normalized
    H, W, C = base.shape
    bg = []
    for _ in range(copies):
        arr = (base * 255).astype(np.uint8)
        arr = cv2.GaussianBlur(arr, (blur_ks, blur_ks), 0)
        noise = np.random.normal(0, 5, arr.shape).astype(np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        arr = arr.astype(np.float32) / 255.0
        bg.append(arr)
    bg = np.stack(bg, axis=0)
    return bg

def compute_shap_values(explainer, x_batch):
    """
    Returns shap_values for each class as a list (len = num_classes) with arrays
    shaped like [1, H, W, C] or a single array shaped like [1, H, W, C] or [1, H, W, C, K].
    """
    sv = explainer.shap_values(x_batch)
    if isinstance(sv, (list, tuple)):
        shap_values = list(sv)  # per-class list (common case)
    else:
        shap_values = [sv]      # single array -> wrap
    return shap_values

def normalize_to_2d_map(sv_entry, sel_idx, num_classes_guess):
    """
    Normalize a SHAP entry to a 2D [H, W] map for colormap application.
    Handles shapes:
      - [1, H, W, C]               -> mean over channels -> [H, W]
      - [1, H, W, C, K]            -> pick class sel_idx -> [H, W, C] -> mean -> [H, W]
      - [H, W, C]                  -> mean over channels -> [H, W]
      - [H, W, C, K]               -> pick class sel_idx -> [H, W, C] -> mean -> [H, W]
    """
    sv_arr = np.array(sv_entry)

    # If it's a list/tuple (some SHAP versions), take first element
    if isinstance(sv_entry, (list, tuple)):
        sv_arr = np.array(sv_entry[0])

    # Remove batch dim if present
    if sv_arr.ndim >= 4 and sv_arr.shape[0] == 1:
        sv_arr = sv_arr[0]  # drop batch -> now [H, W, C] or [H, W, C, K]

    # If last dim looks like class dimension, pick the selected class
    if sv_arr.ndim == 4 and (sv_arr.shape[-1] == num_classes_guess):
        sv_arr = sv_arr[..., sel_idx]  # -> [H, W, C]

    # If still 4D for some reason (e.g., [H, W, K, C]), try alternate interpretation
    if sv_arr.ndim == 4 and sv_arr.shape[-2] == num_classes_guess:
        sv_arr = sv_arr[..., sel_idx, :]  # -> [H, W, C]

    # Collapse channels to 2D
    if sv_arr.ndim == 3:
        # [H, W, C] -> take magnitude then mean across channels
        sv2d = np.mean(np.abs(sv_arr), axis=-1)
    elif sv_arr.ndim == 2:
        sv2d = np.abs(sv_arr)
    else:
        raise ValueError(f"Unexpected SHAP shape: {sv_arr.shape}")

    return sv2d

def overlay_shap_on_image(image_pil, shap_map_2d, alpha=0.6):
    m = shap_map_2d - np.min(shap_map_2d)
    denom = np.max(m) + 1e-8
    m = (m / denom) ** 0.5  # <- gamma correction (emphasize smaller values)
    m = (m * 255.0).astype(np.uint8)

    heat = cv2.applyColorMap(m, cv2.COLORMAP_TURBO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

    image_resized = image_pil.resize((heat.shape[1], heat.shape[0]))
    blended = (alpha * np.array(heat) + (1 - alpha) * np.array(image_resized)).astype(np.uint8)
    return Image.fromarray(blended)

def save_pil_to_bytes(pil_img, fmt="PNG"):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    buf.seek(0)
    return buf

# Function to generate PDF report using FPDF
class PDFReport(FPDF):
    def header(self):
        self.set_font("Arial", "B", 16)
        self.cell(0, 10, "Aigis Pathology Detection Report", 0, 1, "C")
        self.ln(10)

    def chapter_title(self, title):
        self.set_font("Arial", "B", 12)
        self.cell(0, 10, title, 0, 1, "L")
        self.ln(5)

    def chapter_body(self, body):
        self.set_font("Arial", "", 12)
        self.multi_cell(0, 10, body)
        self.ln()

    def add_image(self, image_path):
        self.image(image_path, x=10, y=None, w=180)

def generate_pdf_report(image_path, predictions, shap_image, eurocode_explanation, filename, user_notes=""):
    pdf = PDFReport()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Title and metadata
    current_date = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")
    pdf.chapter_title(f"Date: {current_date} | Time: {current_time}")
    pdf.chapter_title(f"Filename: {filename}")

    # User notes
    pdf.chapter_title("User Notes")
    pdf.chapter_body(user_notes if user_notes else "No additional notes provided.")

    # Pathology Prediction
    pdf.chapter_title("Predicted Pathology")
    pathology_text = "\n".join([f"- {name}: {prob:.2f}%" for name, prob in zip(target_names, predictions * 100)])
    pdf.chapter_body(pathology_text)

    # SHAP Heatmap
    pdf.chapter_title("SHAP Heatmap Explanation")
    pdf.chapter_body("Explaining the model's decision-making process using SHAP (SHapley Additive exPlanations). Warm colors (yellow/green/red) indicate pixels that increase evidence for the predicted class, while the intensity reflects the magnitude of influence.")
    pdf.add_image(shap_image)

    # Eurocode Explanation
    pdf.chapter_title("Eurocode-Based Explanation")
    pdf.chapter_body(eurocode_explanation)

    # Metadata
    pdf.chapter_title("Metadata")
    pdf.chapter_body(f"Report Generated: {current_date} at {current_time}\nImage Filename: {filename}")

    # Save PDF to bytes
    pdf_buffer = io.BytesIO()
    pdf.output(pdf_buffer)
    pdf_buffer.seek(0)
    return pdf_buffer

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image', use_column_width=True)

    st.markdown("**Processing the image...**")
    with st.spinner('Analyzing the image...'):
        time.sleep(2)

    # Preprocess the image and predict pathologies
    image_array = preprocess_image(image)
    predictions = model.predict(image_array, verbose=0)[0]  # shape: [num_classes]
    pred_idx = int(np.argmax(predictions))
    pred_label = target_names[pred_idx]
    pred_conf = float(predictions[pred_idx])

    # Annotate image with all detected pathologies
    annotated_image, pathologies_detected_raw = annotate_image(uploaded_file, predictions)

    # Prepare metadata for the chatbox
    pathologies_metadata = {}
    if pathologies_detected_raw:
        for pathology, prob in pathologies_detected_raw.items():
            pathology_data = {"confidence": float(prob)}
            if pathology == "Crack":
                crack_length, crack_width, largest_contour = calculate_crack_dimensions(image)
                pathology_data["dimensions"] = {"length": float(crack_length), "width": float(crack_width)}
                pathology_data["diagnosis"] = eurocode_diagnosis(crack_width)
            pathologies_metadata[pathology] = pathology_data

    # Update last_pathology with detected pathology
    if st.session_state.last_pathology is None or not re.search(r"\d+\.?\d* mm", st.session_state.last_pathology or ""):
        st.session_state.last_pathology = generate_pathology_summary(pathologies_metadata)

    # Display annotated image
    st.image(annotated_image, caption="Detected Pathologies", use_column_width=True)

    # Display pathology details
    if pathologies_metadata:
        st.markdown('<div class="results-box">', unsafe_allow_html=True)
        st.markdown("### Detected Pathologies:")
        for pathology, data in pathologies_metadata.items():
            st.markdown(f'<div class="pathology-box">', unsafe_allow_html=True)
            st.write(f"**{pathology}** (Confidence: {data['confidence']:.2f})")
            if "dimensions" in data:
                st.write(f"Dimensions: Length {data['dimensions']['length']:.2f} mm, "
                         f"Width {data['dimensions']['width']:.2f} mm")
                st.markdown(f"Diagnosis: **{data['diagnosis']}**")
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="results-box">', unsafe_allow_html=True)
        st.write("No pathologies detected.")
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------- Explainability (SHAP) ----------
    st.markdown("---")
    st.subheader("🧠 Explainability")
    st.caption("Visual explanation shows which pixels most influenced the model’s decision.")
    try:
        with st.spinner("Computing SHAP explanations..."):
            # Background for explainer
            bg = make_background(image_array, copies=8, blur_ks=11)
            explainer = build_shap_explainer(model, bg)
            shap_values = compute_shap_values(explainer, image_array)

            # If SHAP returned a single entry for all classes, replicate to len(target_names)
            if len(shap_values) == 1 and len(predictions) > 1:
                shap_values = shap_values * len(predictions)

            # UI to select class
            class_choice = st.selectbox(
                "Select class to visualize",
                options=[f"{i}: {name} ({predictions[i]:.2f})" for i, name in enumerate(target_names)],
                index=pred_idx if 0 <= pred_idx < len(target_names) else 0
            )
            sel_idx = int(class_choice.split(":")[0])

            # Bound-check in case shap_values shorter than target_names
            if sel_idx >= len(shap_values):
                st.warning("Selected class has no SHAP map from the explainer. Showing top predicted class instead.")
                sel_idx = min(int(np.argmax(predictions)), len(shap_values) - 1)

            # Normalize selected SHAP entry to 2D map
            num_classes_guess = len(target_names)
            sv2d = normalize_to_2d_map(shap_values[sel_idx], sel_idx, num_classes_guess)

            # Overlay SHAP heatmap
            shap_overlay = overlay_shap_on_image(image, sv2d, alpha=0.55)
            st.image(shap_overlay, caption="SHAP Explanation")

            # Save SHAP image for report
            shap_image_path = "shap_heatmap.png"
            shap_overlay.save(shap_image_path)

            # Static Eurocode explanation (no API required for testing)
            eurocode_response = """
This is a placeholder Eurocode-based explanation. According to Eurocode 2 (EN 1992-1-1), cracks with widths less than 0.2 mm are considered minor and require no immediate action. For cracks between 0.2 mm and 0.3 mm, monitoring is recommended based on exposure class (e.g., XC1). Cracks exceeding 0.3 mm necessitate immediate repair, including cleaning, epoxy injection, and regular monitoring.
"""

            # User notes input
            user_notes = st.text_area("Add notes for the report (optional):", height=100)

            # Generate and offer PDF report
            if st.button("Generate PDF Report"):
                pdf_buffer = generate_pdf_report(shap_image_path, predictions, shap_image_path, eurocode_response, uploaded_file.name, user_notes)
                pdf_path = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_buffer,
                    file_name=pdf_path,
                    mime="application/pdf"
                )

            # Download overlay
            buf = save_pil_to_bytes(shap_overlay, fmt="PNG")
            st.download_button(
                "Download SHAP overlay (PNG)",
                data=buf,
                file_name=f"shap_overlay_{target_names[sel_idx].replace(' ', '_').lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png"
            )

            with st.expander("What am I looking at?"):
                st.markdown("""
- **Warm colors** (yellow/green/red) mark pixels that **increase** evidence toward the selected class.
- We show the **magnitude** of SHAP values for stability across classes.
- Use the selector above to compare explanations for other classes.
                """)
    except Exception as e:
        st.error(f"SHAP explanation failed: {e}")

# Sidebar and footer branding for Aigis AI
st.sidebar.title("Aigis AI")
st.sidebar.markdown("""
Aigis AI
🌟 Transforming Structural Integrity with Smart Technology! 🌟

Unlock the power of advanced AI to revolutionize your approach to civil engineering. Aigis AI expertly detects cracks, corrosion, and spalling concrete.

✨ What We Offer:

- Comprehensive Analysis: In-depth evaluations of structural health, ensuring every detail is considered.
- Detailed Diagnoses: Receive precise insights into the nature and severity of detected issues.
- Preventive Strategies: Smart recommendations to mitigate future risks and enhance safety.
- Effective Solutions: Tailored action plans to repair and fortify structures, preserving their longevity.

Join the forefront of engineering innovation with Aigis AI—because the strength of your structures is our mission! 🛠️💡
""")

st.sidebar.markdown("---")
st.sidebar.markdown("🔧 Developed by GG.")