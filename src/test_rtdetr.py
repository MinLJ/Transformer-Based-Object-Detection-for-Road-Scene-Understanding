from ultralytics import RTDETR

model = RTDETR("rtdetr-l.pt")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    save=True,
    conf=0.25,
    device=0
)

print("RT-DETR-L test finished.")
print("Number of detections:", len(results[0].boxes))