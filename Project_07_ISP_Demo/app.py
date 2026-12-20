from pathlib import Path
import cv2
import streamlit as st
from PIL import Image
from sample_data import generate_sample
from main import process_isp

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Mini ISP Demo", layout="wide")
st.title("Build Your Own ISP")
st.caption("A simulated Bayer image passes through black-level correction, demosaicing, white balance, and gamma encoding.")

sample = ROOT / "images" / "bayer_raw.png"
if not sample.exists():
    generate_sample(sample)
uploaded = st.file_uploader("Upload a single-channel Bayer mosaic (PNG/JPG)", type=["png","jpg","jpeg"])
raw = cv2.imdecode(__import__("numpy").frombuffer(uploaded.read(), dtype="uint8"), cv2.IMREAD_GRAYSCALE) if uploaded else cv2.imread(str(sample), cv2.IMREAD_GRAYSCALE)
gamma = st.slider("Gamma", 1.0, 3.0, 2.2, 0.1)
demosaic = st.selectbox("Demosaicing", ["bilinear", "edge"])
if raw is not None:
    result = process_isp(raw, gamma=gamma, demosaic=demosaic)
    c1,c2 = st.columns(2)
    c1.image(raw, caption="Bayer mosaic", clamp=True)
    c2.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), caption="ISP output")
else:
    st.error("Unable to decode the input mosaic.")
