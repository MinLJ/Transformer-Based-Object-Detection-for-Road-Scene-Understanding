from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    save=True,
    conf=0.25,
    device=0
)

print("YOLOv8n test finished.")
print("Number of detections:", len(results[0].boxes))