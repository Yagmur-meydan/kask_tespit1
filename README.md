# 🪖 Kask Tespit Sistemi

YOLOv11 tabanlı gerçek zamanlı kask tespit sistemi. İnşaat alanlarında çalışanların kask takıp takmadığını otomatik olarak tespit eder.

## 📊 Model Performansı

| Metrik | Değer |
|--------|-------|
| mAP50 | 0.654 |
| mAP50-95 | 0.423 |
| Precision | 0.945 |
| Recall | 0.608 |
| Eğitim Süresi | 10.8 saat |
| En İyi Epoch | 77/200 |

### Sınıf Bazında Sonuçlar

| Sınıf | mAP50 |
|-------|-------|
| helmet (kask) | 0.950 |
| head (baş) | 0.939 |

## 🗂️ Proje Yapısı

```
kask_tespit1/
├── hard-hat-1/          # Roboflow veri seti
├── runs/detect/kask_tespit/weights/best.pt  # En iyi model
├── app.py               # Streamlit web arayüzü
├── train.py             # Model eğitim scripti
└── README.md
```

## 🚀 Kurulum

```bash
pip install ultralytics streamlit opencv-python pillow roboflow
```

## 💻 Kullanım

```bash
streamlit run app.py
```

## ⚙️ Özellikler

- 📁 Görüntü yükleyerek kask tespiti
- 📹 Gerçek zamanlı kamera ile tespit
- ⚙️ Ayarlanabilir hiperparametreler (Güven eşiği, IOU, görüntü boyutu)

## 🤖 Model Detayları

- **Mimari:** YOLOv11n
- **Veri Seti:** Hard Hat Workers (Roboflow) — 9509 görüntü
- **Eğitim:** %80 train / %20 validasyon
- **Cihaz:** Apple M4 MPS
- **EarlyStopping:** 77. epoch'ta en iyi sonuç

## 📦 Veri Seti

[Roboflow - Hard Hat Detection](https://universe.roboflow.com/ravi-tej/hard-hat-d3xdl)

## Geliştiriciler
- Yağmur Meydanoğulları  
- Vesile Nur Mert  
- Hatice Nisa Tan
