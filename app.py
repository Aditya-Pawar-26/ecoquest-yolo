from fastapi import FastAPI
from pydantic import BaseModel
import base64
import cv2
import numpy as np
from ultralytics import YOLO

app = FastAPI()

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

class ImageRequest(BaseModel):
    image: str

@app.get("/")
def health_check():
    return {"status": "YOLO service running"}

@app.post("/predict")
def predict(req: ImageRequest):
    image_bytes = base64.b64decode(req.image.split(",")[1])
    img_np = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

    results = model(img)[0]

    detections = []
    for box in results.boxes:
        detections.append({
            "label": model.names[int(box.cls)],
            "confidence": float(box.conf)
        })

    return {"detections": detections}
