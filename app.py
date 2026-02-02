import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -------------------- LOAD MODEL (CACHED) --------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "brain_tumor_efficientnetb0_presentation.keras"
    )

model = load_model()

# -------------------- IMAGE PREPROCESSING --------------------
def preprocess_image(image):
    image = image.resize((224, 224))  # EfficientNetB0 input size
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.main {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

.glass {
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 20px;
    padding: 30px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
}

.title {
    font-size: 48px;
    font-weight: 700;
    text-align: center;
    color: #ffffff;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #d1d5db;
    margin-bottom: 30px;
}

.section-title {
    font-size: 26px;
    font-weight: 600;
    color: #ffffff;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #9ca3af;
    font-size: 14px;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# -------------------- HEADER --------------------
st.markdown('<div class="title">🧠 Brain Tumor Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-powered MRI analysis using Deep Learning</div>',
    unsafe_allow_html=True
)

# -------------------- LAYOUT --------------------
left, right = st.columns([1.1, 0.9], gap="large")

# -------------------- LEFT PANEL --------------------
with left:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📤 Upload MRI Image</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an MRI image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, use_column_width=True, caption="Uploaded Brain MRI")

    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- RIGHT PANEL --------------------
with right:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧪 Prediction Panel</div>', unsafe_allow_html=True)

    st.markdown(
        """
        **Model:** EfficientNet-B0  
        **Task:** Multi-class Brain Tumor Classification  
        **Input:** MRI Image  
        """
    )

    predict = st.button("🔍 Analyze MRI", help="Run AI inference")

    if predict:
        if uploaded_file is None:
            st.error("❌ Please upload an MRI image first.")
        else:
            with st.spinner("Analyzing MRI with Deep Learning model..."):
                processed_img = preprocess_image(image)
                prediction = model.predict(processed_img)[0]

                classes = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
                predicted_class = classes[np.argmax(prediction)]

            st.success(f"🧠 **Prediction:** {predicted_class}")

            st.markdown("### 📊 Confidence Scores")
            for cls, p in zip(classes, prediction):
                st.progress(float(p))
                st.caption(f"{cls}: {p*100:.2f}%")

    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- FOOTER --------------------
st.markdown(
    '<div class="footer">⚠️ This application is for educational & research purposes only.<br>'
    'Built with Streamlit & Deep Learning</div>',
    unsafe_allow_html=True
)
