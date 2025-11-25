# Vehicle-Number-Plate-Reconize
import pandas as pd
df = pd.DataFrame(recognized_plates, columns=['License Plate'])
df.to_csv('/content/recognized_plates.csv', index=False)

from google.colab import files
files.download('/content/recognized_plates.csv')

# ===============================
# 1. Install dependencies
# ===============================
!pip install ultralytics easyocr opencv-python-headless imutils

# ===============================
# 2. Download YOLOv8 model for license plate detection
# ===============================
!wget https://github.com/Aravindlivewire/Yolov8-License-Plate-Detection/releases/download/v1.0/best.pt -O license_plate_model.pt

# ===============================
# 3. Import libraries
# ===============================
from ultralytics import YOLO
import cv2
import easyocr
import imutils
import pandas as pd
from google.colab.patches import cv2_imshow
from google.colab import files

# ===============================
# 4. Load model and OCR
# ===============================
model = YOLO('license_plate_model.pt')  # License plate detection model
reader = easyocr.Reader(['en'])

# ===============================
# 5. Set video path
# ===============================
video_path = '/content/VehicleNumberPlate.mp4'  # Your video file path
cap = cv2.VideoCapture(video_path)

recognized_plates = []

# ===============================
# 6. Process video and detect plates
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=800)

    # Detect license plates using YOLOv8
    results = model.predict(frame, conf=0.4, verbose=False)

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            plate_roi = frame[y1:y2, x1:x2]

            # OCR on plate ROI
            ocr_result = reader.readtext(plate_roi)
            text = ""
            if ocr_result:
                text = ocr_result[0][-2]

            if text:
                recognized_plates.append(text)

            # Draw bounding box and text
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Show frame in Colab
    cv2_imshow(frame)

cap.release()

# ===============================
# 7. Save recognized plates to CSV
# ===============================
df = pd.DataFrame(recognized_plates, columns=['License Plate'])
df.to_csv('/content/recognized_plates.csv', index=False)
files.download('/content/recognized_plates.csv')
