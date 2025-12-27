import cv2
import pandas as pd
from ultralytics import YOLO
import xgboost as xgb
import numpy as np
import cvzone
import os

# Define the path to the video file
video_path = "data/videos/vid.mp4"

def detect_shoplifting(video_path):
    # Load YOLOv8 model
    model_yolo = YOLO('models/yolo11n-pose.pt')

    # Load the trained XGBoost model
    model = xgb.Booster()
    model.load_model('models/trained_model.json')

    # Check if video exists
    if not os.path.exists(video_path):
        print(f"Error: Could not find video at {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    frame_tot = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.resize(frame, (1018, 600))
        results = model_yolo(frame, verbose=False)
        annotated_frame = results[0].plot(boxes=False)

        for r in results:
            bound_box = r.boxes.xyxy
            conf = r.boxes.conf.tolist()
            keypoints = r.keypoints.xyn.tolist()

            for index, box in enumerate(bound_box):
                if conf[index] > 0.55:
                    x1, y1, x2, y2 = box.tolist()

                    data = {}
                    for j in range(len(keypoints[index])):
                        data[f'x{j}'] = keypoints[index][j][0]
                        data[f'y{j}'] = keypoints[index][j][1]
                    
                    df = pd.DataFrame(data, index=[0])
                    dmatrix = xgb.DMatrix(df)
                    prediction_score = model.predict(dmatrix)
                    
                    # Prediction is 0 for 'Suspicious' and 1 for 'Normal'
                    if prediction_score[0] < 0.5:
                        label = "Suspicious"
                        color = (0, 0, 255) # Red
                    else:
                        label = "Normal"
                        color = (0, 255, 0) # Green

                    cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cvzone.putTextRect(annotated_frame, label, (int(x1), int(y1) - 10), scale=1, thickness=1, colorR=color)

        cv2.imshow('Shoplifting Detection', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# Call the function with the video path
detect_shoplifting(video_path)