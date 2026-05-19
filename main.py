import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from ultralytics import YOLO

# Initialize the API application
app = FastAPI(title="Brain Tumor Detection API", version="1.0")

# Load the object detection model globally
try:
    model = YOLO("best.pt")
except Exception as e:
    raise RuntimeError(f"Model loading error: {e}")

@app.get("/")
def root():
    return {"message": "Brain Tumor Detection API is currently active."}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Receives an MRI image, performs object detection, draws bounding boxes 
    for tumors, or indicates 'No Tumor Detected', and returns the annotated image.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file format. Please upload an image.")

    try:
        # Decode the uploaded image array
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Image could not be processed.")

        # Perform Object Detection Inference
        results = model(img, verbose=False)
        boxes = results[0].boxes

        # Logic for "No Tumor Detected" vs. Tumor Localization
        if len(boxes) == 0:
            label = "No Tumor Detected"
            font = cv2.FONT_HERSHEY_SIMPLEX
            # Draw green text at the top left indicating a clean scan
            cv2.putText(img, label, (30, 50), font, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        else:
            for box in boxes:
                # Extract coordinates, confidence, and class data
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = model.names[cls]

                label = f"{class_name} {int(conf * 100)}%"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2

                # Draw the bounding box (Red)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), thickness)

                # Draw the label background rectangle
                (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, 1)
                cv2.rectangle(img, (x1, y1 - text_height - 5), (x1 + text_width, y1), (0, 0, 255), -1)

                # Draw the label text (White)
                cv2.putText(img, label, (x1, y1 - 5), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # Encode and return the annotated image
        success, encoded_img = cv2.imencode('.jpg', img)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to encode the processed image.")

        return Response(content=encoded_img.tobytes(), media_type="image/jpeg")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")