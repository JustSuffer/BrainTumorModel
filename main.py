import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from ultralytics import YOLO

# Initialize the API application
app = FastAPI(title="Brain Tumor Detection API", version="1.1")

# Explicit class mapping for accurate medical terminology
CLASS_MAP = {
    0: "Glioma",
    1: "Meningioma",
    2: "No Tumor (Healthy)",
    3: "Pituitary"
}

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
    Receives an MRI image, performs object detection, draws dynamically scaled 
    bounding boxes for tumors (or indicates 'No Tumor Detected'), and returns 
    the annotated image.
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

        # Extract image dimensions for dynamic scaling
        h, w = img.shape[:2]

        # Perform Object Detection Inference
        results = model(img, verbose=False)
        boxes = results[0].boxes

        # ---------------------------------------------------------
        # Dynamic Scaling Parameter Calculations
        # ---------------------------------------------------------
        # Base scale proportional to the shortest image dimension
        base_scale = min(w, h) / 800.0
        
        # Define adaptive parameters with minimum threshold constraints
        dynamic_font_scale = max(0.4, base_scale)
        dynamic_thickness = max(1, int(base_scale * 2.5))
        text_padding = max(2, int(base_scale * 5))

        # Logic for "No Tumor Detected" vs. Tumor Localization
        if len(boxes) == 0:
            label = "No Tumor Detected"
            font = cv2.FONT_HERSHEY_SIMPLEX
            
            # Slightly larger scale for the primary clean scan indicator
            clean_font_scale = max(0.6, base_scale * 1.5)
            clean_thickness = max(2, int(clean_font_scale * 2))
            
            # Position coordinates (5% from left, 10% from top)
            text_x = int(w * 0.05)
            text_y = int(h * 0.10)
            
            # Draw green text indicating a clean scan
            cv2.putText(img, label, (text_x, text_y), font, clean_font_scale, (0, 255, 0), clean_thickness, cv2.LINE_AA)
        
        else:
            for box in boxes:
                # Extract coordinates, confidence, and class data
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = CLASS_MAP.get(cls_id, f"Unknown_{cls_id}")

                label = f"{class_name} {int(conf * 100)}%"
                font = cv2.FONT_HERSHEY_SIMPLEX

                # Draw the bounding box (Red)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), dynamic_thickness)

                # Calculate text dimensions to draw the adaptive background rectangle
                (text_width, text_height), baseline = cv2.getTextSize(label, font, dynamic_font_scale, dynamic_thickness)
                
                # Prevent the label background from drawing outside the top boundary
                rect_y1 = max(0, y1 - text_height - (text_padding * 2))
                rect_y2 = y1
                
                # Draw the label background rectangle
                cv2.rectangle(img, (x1, rect_y1), (x1 + text_width, rect_y2), (0, 0, 255), -1)

                # Draw the label text (White)
                text_start_y = max(text_height + text_padding, y1 - text_padding)
                cv2.putText(img, label, (x1, text_start_y), font, dynamic_font_scale, (255, 255, 255), dynamic_thickness, cv2.LINE_AA)

        # Encode and return the annotated image
        success, encoded_img = cv2.imencode('.jpg', img)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to encode the processed image.")

        return Response(content=encoded_img.tobytes(), media_type="image/jpeg")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")