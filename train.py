from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="/Users/vesilenurmert/Desktop/kask_tespit1/hard-hat-1/data.yaml",
    epochs=200,
    imgsz=640,
    batch=16,
    device="mps",
    name="kask_tespit"
)
