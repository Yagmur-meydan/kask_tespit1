import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
import tempfile

st.set_page_config(page_title="Kask Tespit Sistemi", page_icon="🪖", layout="wide")
st.title("🪖 Kask Tespit Sistemi")

# Sidebar - Hiperparametreler
st.sidebar.title("⚙️ Model Ayarları")
conf_threshold = st.sidebar.slider("Güven Eşiği (Confidence)", 0.1, 1.0, 0.5, 0.05)
iou_threshold = st.sidebar.slider("IOU Eşiği", 0.1, 1.0, 0.45, 0.05)
img_size = st.sidebar.selectbox("Görüntü Boyutu", [320, 416, 512, 640], index=3)

st.sidebar.divider()
st.sidebar.markdown("### 📊 Model Bilgisi")
st.sidebar.markdown("- **Model:** YOLOv11n")
st.sidebar.markdown("- **Epoch:** 177 (Early Stop)")
st.sidebar.markdown("- **mAP50:** 0.654")
st.sidebar.markdown("- **Precision:** 0.945")
st.sidebar.markdown("- **Recall:** 0.608")

model = YOLO("/Users/vesilenurmert/Desktop/kask_tespit1/runs/detect/kask_tespit/weights/best.pt")

# Mod seçimi
mode = st.radio("Mod Seç", ["📁 Görüntü Yükle", "📹 Gerçek Zamanlı Kamera"], horizontal=True)

if mode == "📁 Görüntü Yükle":
    uploaded = st.file_uploader("Görüntü yükle", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Orijinal")
            st.image(image)
        results = model(image, conf=conf_threshold, iou=iou_threshold, imgsz=img_size)
        result_img = results[0].plot()
        result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        with col2:
            st.subheader("Tespit Sonucu")
            st.image(result_img_rgb)
        st.divider()
        st.subheader("📊 Sonuçlar")
        helmet_count = 0
        head_count = 0
        for box in results[0].boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            label = model.names[cls]
            if label == "helmet":
                helmet_count += 1
                st.success(f"✅ Kask VAR — Güven: {conf:.2%}")
            elif label == "head":
                head_count += 1
                st.error(f"❌ Kask YOK — Güven: {conf:.2%}")
        col3, col4 = st.columns(2)
        with col3:
            st.metric("Kasklı Kişi", helmet_count)
        with col4:
            st.metric("Kasksız Kişi", head_count)

elif mode == "📹 Gerçek Zamanlı Kamera":
    st.info("Kamerayı başlatmak için aşağıdaki butona tıkla.")
    run = st.toggle("🎥 Kamerayı Başlat")
    FRAME_WINDOW = st.image([])
    col1, col2 = st.columns(2)
    helmet_metric = col1.empty()
    head_metric = col2.empty()

    if run:
        cap = cv2.VideoCapture(0)
        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Kamera açılamadı!")
                break
            results = model(frame, conf=conf_threshold, iou=iou_threshold, imgsz=img_size)
            result_frame = results[0].plot()
            result_frame_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(result_frame_rgb)
            helmet_count = sum(1 for box in results[0].boxes if model.names[int(box.cls)] == "helmet")
            head_count = sum(1 for box in results[0].boxes if model.names[int(box.cls)] == "head")
            helmet_metric.metric("✅ Kasklı", helmet_count)
            head_metric.metric("❌ Kasksız", head_count)
            run = st.session_state.get("toggle", True)
        cap.release()
