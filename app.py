import streamlit as st
import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DeepGuard | AI Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

THRESHOLD = 0.40
MODEL_PATH = "models/faceforensics_best_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #172554 0%, transparent 35%),
        radial-gradient(circle at 90% 80%, #312e81 0%, transparent 35%),
        #080d1b;
    color: #f1f5f9;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header {
    background: transparent !important;
}

#MainMenu, footer {
    visibility: hidden;
}

.hero {
    text-align: center;
    padding: 35px 15px 25px 15px;
}

.logo {
    font-size: 48px;
    margin-bottom: 5px;
}

.hero h1 {
    font-size: 52px;
    font-weight: 800;
    letter-spacing: -2px;
    color: #ffffff;
    margin-bottom: 8px;
}

.hero h1 span {
    color: #60a5fa;
}

.hero p {
    color: #94a3b8;
    font-size: 16px;
}

.tag {
    display: inline-block;
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(96,165,250,0.3);
    color: #93c5fd;
    padding: 7px 16px;
    border-radius: 30px;
    font-size: 12px;
    margin-bottom: 18px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 15px;
}

.info-card {
    background: rgba(30,41,59,0.65);
    border: 1px solid rgba(148,163,184,0.16);
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 18px;
}

.info-card h3 {
    color: #e2e8f0;
    font-size: 17px;
    margin-bottom: 8px;
}

.info-card p {
    color: #94a3b8;
    font-size: 13px;
}

.result-real {
    background: rgba(16,185,129,0.10);
    border: 1px solid rgba(52,211,153,0.5);
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.result-fake {
    background: rgba(239,68,68,0.10);
    border: 1px solid rgba(248,113,113,0.5);
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.result-real h2 {
    color: #34d399;
    font-size: 27px;
}

.result-fake h2 {
    color: #f87171;
    font-size: 27px;
}

.result-real p, .result-fake p {
    color: #cbd5e1;
}

.stButton > button {
    width: 100%;
    height: 50px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    font-size: 16px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    border: none;
    background: linear-gradient(90deg, #3b82f6, #8b5cf6);
    color: white;
    transform: translateY(-2px);
}

[data-testid="stFileUploader"] {
    background: rgba(30,41,59,0.55);
    border: 1px dashed #475569;
    border-radius: 15px;
    padding: 18px;
}

[data-testid="stMetric"] {
    background: rgba(30,41,59,0.65);
    border: 1px solid rgba(148,163,184,0.15);
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #60a5fa;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #2563eb, #8b5cf6);
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 30px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    model = models.efficientnet_b0(weights=None)

    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, 2)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    return model


model = load_model()


# ---------------- TRANSFORM ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------- PREDICTION ----------------

def predict_image(image):

    image = image.convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)

        real_score = probabilities[0][0].item()
        fake_score = probabilities[0][1].item()

    prediction = "FAKE" if fake_score >= THRESHOLD else "REAL"

    if prediction == "FAKE":
        confidence = fake_score * 100
    else:
        confidence = real_score * 100

    return prediction, confidence, real_score * 100, fake_score * 100


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <div class="tag">✦ AI-POWERED DEEPFAKE DETECTION</div>
    <div class="logo">🛡️</div>
    <h1>Deep<span>Guard</span></h1>
    <p>Trust what you see. Verify what you share.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- INFORMATION CARDS ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🔍 Smart Detection</h3>
        <p>AI-powered analysis using EfficientNet-B0.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>⚡ Fast Analysis</h3>
        <p>Analyse uploaded images using GPU acceleration when available.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>🧠 Deep Learning</h3>
        <p>Trained to distinguish real and manipulated face images.</p>
    </div>
    """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)


# ---------------- MAIN APPLICATION ----------------

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown('<div class="section-title">📤 Upload Image</div>',
                unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image to analyse",
        type=["jpg", "jpeg", "png", "webp"]
    )

    st.markdown("""
    <p style="color:#64748b; font-size:12px;">
    Supported formats: JPG, JPEG, PNG, WEBP
    </p>
    """, unsafe_allow_html=True)

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

with right:

    st.markdown('<div class="section-title">🧪 Detection Analysis</div>',
                unsafe_allow_html=True)

    if uploaded_file:

        st.markdown("""
        <div class="info-card">
            <h3>Image Ready for Analysis</h3>
            <p>Your image has been uploaded successfully.
            Click below to start AI detection.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("⚡ Analyse Image"):

            with st.spinner("AI is analysing your image..."):

                prediction, confidence, real_score, fake_score = (
                    predict_image(image)
                )

            st.session_state["result"] = {
                "prediction": prediction,
                "confidence": confidence,
                "real_score": real_score,
                "fake_score": fake_score
            }

    else:

        st.markdown("""
        <div class="info-card">
            <h3>Waiting for Image</h3>
            <p>Upload an image to begin the detection process.</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------- RESULT SECTION ----------------

if "result" in st.session_state:

    result = st.session_state["result"]

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📊 Analysis Results</div>',
        unsafe_allow_html=True
    )

    if result["prediction"] == "FAKE":

        st.markdown("""
        <div class="result-fake">
            <h2>⚠️ FAKE IMAGE DETECTED</h2>
            <p>The AI model classified this image as manipulated.</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-real">
            <h2>✅ REAL IMAGE DETECTED</h2>
            <p>The AI model classified this image as real.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    c1.metric("Prediction", result["prediction"])

    c2.metric("Prediction Score", f'{result["confidence"]:.2f}%')

    c3.metric("Threshold", f"{THRESHOLD:.2f}")

    p1, p2 = st.columns(2)

    with p1:
        st.write("🟢 Real Score")
        st.progress(result["real_score"] / 100)
        st.write(f'{result["real_score"]:.2f}%')

    with p2:
        st.write("🔴 Fake Score")
        st.progress(result["fake_score"] / 100)
        st.write(f'{result["fake_score"]:.2f}%')

    st.warning(
        "DeepGuard provides an experimental AI prediction. "
        "It cannot guarantee that an image is authentic or manipulated."
    )


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    🛡️ DeepGuard | AI-Based Deepfake Detection System<br>
    Built with Python · PyTorch · EfficientNet-B0 · Streamlit
</div>
""", unsafe_allow_html=True)