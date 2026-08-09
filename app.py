"""
Streamlit Web UI for Rainfall Prediction (PyTorch)
====================================================
A simple and interactive web interface for the rainfall prediction model.

Usage:
    streamlit run app.py
"""

import os
import numpy as np
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models

# ============================================================
# Configuration
# ============================================================
IMG_SIZE = 224
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["High_Rainfall", "Low_Rainfall", "Moderate_Rainfall", "No_Rain", "Not_A_Cloud"]

CLASS_INFO = {
    "No_Rain": {
        "emoji": "☀️",
        "color": "#4CAF50",
        "description": "Clear sky with no rainfall expected.",
        "rainfall": "0 mm/hr",
        "advice": "Great weather for outdoor activities!"
    },
    "Low_Rainfall": {
        "emoji": "🌦️",
        "color": "#2196F3",
        "description": "Light clouds indicating possible drizzle.",
        "rainfall": "0.1 - 2.5 mm/hr",
        "advice": "Carry a light umbrella just in case."
    },
    "Moderate_Rainfall": {
        "emoji": "🌧️",
        "color": "#FF9800",
        "description": "Overcast skies with steady rainfall expected.",
        "rainfall": "2.5 - 7.5 mm/hr",
        "advice": "Carry an umbrella and plan indoor activities."
    },
    "High_Rainfall": {
        "emoji": "⛈️",
        "color": "#F44336",
        "description": "Dark storm clouds — heavy rainfall warning!",
        "rainfall": "7.5+ mm/hr",
        "advice": "Stay indoors if possible. Avoid travel."
    },
    "Not_A_Cloud": {
        "emoji": "🚫",
        "color": "#9E9E9E",
        "description": "This does not appear to be a cloud or sky image.",
        "rainfall": "N/A",
        "advice": "Please upload a photo of the sky or clouds!"
    }
}


from model import CloudCNN


@st.cache_resource
def load_model():
    """Load the trained model (cached to avoid reloading)."""
    model_path = os.path.join(MODEL_DIR, "cnn_model.pth")
    if not os.path.exists(model_path):
        return None
    model = CloudCNN(num_classes=5)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    return model


def predict_image(model, image):
    """Preprocess image and run prediction."""
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                             [0.5, 0.5, 0.5])
    ])

    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()

    return probabilities


def main():
    # Page configuration
    st.set_page_config(
        page_title="☁️ Rainfall Predictor",
        page_icon="🌧️",
        layout="wide"
    )

    # Custom CSS
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
        
        /* Apply font everywhere */
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif !important;
        }
        
        h1, h2, h3 {
            font-weight: 800 !important;
        }
        
        /* Main Application Title */
        .main-title {
            text-align: center;
            font-size: 4rem;
            background: linear-gradient(45deg, #12c2e9, #c471ed, #f64f59);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            margin-bottom: 0px;
            padding-bottom: 10px;
            line-height: 1.2;
        }

        .subtitle {
            text-align: center;
            color: #718096;
            font-size: 1.25rem;
            margin-top: 0px;
            margin-bottom: 2rem;
            font-weight: 400;
        }
        
        /* Beautiful Prediction Card */
        .prediction-card {
            background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%);
            padding: 3rem 2rem;
            border-radius: 24px;
            color: white;
            text-align: center;
            margin: 1.5rem 0;
            box-shadow: 0 15px 30px rgba(147, 51, 234, 0.3);
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }
        
        .prediction-card:before {
            content: "";
            position: absolute;
            top: -50%; left: -50%; width: 200%; height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.15) 0%, rgba(255,255,255,0) 60%);
            pointer-events: none;
        }
        
        .prediction-card:hover {
            transform: translateY(-8px);
            box-shadow: 0 20px 40px rgba(147, 51, 234, 0.5);
        }
        
        .prediction-card h1 {
            color: white !important;
            text-shadow: 0 4px 10px rgba(0,0,0,0.2);
        }
        
        .prediction-card h2 {
            color: white !important;
            font-weight: 800 !important;
            letter-spacing: 1px;
            text-shadow: 0 2px 5px rgba(0,0,0,0.2);
        }
        
        /* Metric display adjustments */
        div[data-testid="stMetricValue"] {
            font-size: 1.6rem;
            font-weight: 800;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 1.1rem;
            font-weight: 600;
        }
        
        /* Sidebar styling - Let Streamlit handle the background based on theme to fix text contrast */
        
        /* Rounded progress bars */
        .stProgress > div > div > div > div {
            border-radius: 12px;
        }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown("<div class='main-title'>☁️ CloudRain AI</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Predict rainfall intensity from cloud images using Deep Learning built with PyTorch</p>", unsafe_allow_html=True)

    st.divider()

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        st.divider()

        st.header("📖 About")
        st.markdown("""
        This app uses a **Convolutional Neural Network (CNN)** to classify
        cloud images into 5 categories:

        - ☀️ **No Rain** — Clear skies
        - 🌦️ **Low Rainfall** — Light drizzle
        - 🌧️ **Moderate Rainfall** — Steady rain
        - ⛈️ **High Rainfall** — Heavy storms
        - 🚫 **Not A Cloud** — Non-cloud images

        Built as a college mini project using PyTorch.
        """)

        st.divider()

        st.header("🔗 Rainfall Categories")
        for cls, info in CLASS_INFO.items():
            st.markdown(f"{info['emoji']} **{cls.replace('_', ' ')}**: {info['rainfall']}")

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📤 Upload Cloud Image")

        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Upload a cloud photograph for rainfall prediction"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image",
                     use_container_width=True)

    with col2:
        if uploaded_file:
            st.subheader("🔍 Prediction Results")

            model = load_model()

            if model is None:
                st.error("❌ Model not found! Please train the model first.")
                st.code(
                    "python train_cnn.py",
                    language="bash"
                )
            else:
                with st.spinner("Analyzing cloud image..."):
                    probabilities = predict_image(model, image)

                predicted_index = np.argmax(probabilities)
                predicted_class = CLASS_NAMES[predicted_index]
                confidence = probabilities[predicted_index] * 100
                info = CLASS_INFO[predicted_class]

                # Prediction card
                st.markdown(f"""
                <div class="prediction-card">
                    <h1 style="font-size: 3rem; margin: 0;">{info['emoji']}</h1>
                    <h2 style="margin: 0.5rem 0;">{predicted_class.replace('_', ' ')}</h2>
                    <p style="font-size: 1.2rem;">Confidence: {confidence:.1f}%</p>
                    <p>{info['description']}</p>
                </div>
                """, unsafe_allow_html=True)

                # Metrics row
                m1, m2, m3 = st.columns(3)
                m1.metric("Rainfall", info['rainfall'])
                m2.metric("Confidence", f"{confidence:.1f}%")
                m3.metric("Model", "CNN")

                # Advice
                st.info(f"💡 **Advice:** {info['advice']}")

                # Probability bars
                st.subheader("📊 Class Probabilities")
                for i, cls in enumerate(CLASS_NAMES):
                    prob = probabilities[i] * 100
                    cls_info = CLASS_INFO[cls]
                    col_a, col_b = st.columns([3, 1])
                    with col_a:
                        st.progress(float(probabilities[i]),
                                    text=f"{cls_info['emoji']} {cls.replace('_', ' ')}")
                    with col_b:
                        st.write(f"**{prob:.1f}%**")
        else:
            st.subheader("🔍 Prediction Results")
            st.info("👆 Upload a cloud image to get started!")

            st.subheader("📸 What kind of images work best?")
            for cls, info in CLASS_INFO.items():
                st.markdown(f"""
                **{info['emoji']} {cls.replace('_', ' ')}** — {info['description']}
                """)

    # Footer
    st.divider()
    st.markdown(
        "<p style='text-align: center; color: gray;'>"
        "🎓 Rainfall Prediction from Cloud Images using CNN — College Mini Project"
        "</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
