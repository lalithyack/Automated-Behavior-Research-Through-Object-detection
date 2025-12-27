import os
import cv2
from ultralytics import YOLO
import pandas as pd

# Create directories if they don't exist
os.makedirs('data/raw_images', exist_ok=True)
os.makedirs('data/processed_images/Suspicious', exist_ok=True)

# Load your YOLO model
model = YOLO("models/yolo11s-pose.pt")

# Video path
video_file = 'data/videos/susp.mp4'
if not os.path.exists(video_file):
    print(f"Error: Video file not found at {video_file}")
else:
    cap = cv2.VideoCapture(video_file)

    # Get video properties
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    seconds = round(frames / fps) if fps > 0 else 0

    frame_total = 2000
    i = 0
    a = 295  # Start from a higher number to avoid name conflicts
    all_data = []

    while cap.isOpened():
        if i >= frame_total:
            break
        # Set the position in milliseconds
        if seconds > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, (i * ((seconds / frame_total) * 1000)))
            
        flag, frame = cap.read()
        if not flag:
            break

        # Run YOLO detection
        results = model(frame, verbose=False)

        for r in results:
            bound_box = r.boxes.xyxy
            conf = r.boxes.conf.tolist()
            keypoints = r.keypoints.xyn.tolist()

            for index, box in enumerate(bound_box):
                if conf[index] > 0.75:
                    x1, y1, x2, y2 = box.tolist()
                    cropped_person = frame[int(y1):int(y2), int(x1):int(x2)]
                    
                    output_path = f'data/raw_images/person_nn_{a}.jpg'
                    image_name = f'person_nn_{a}.jpg'
                    data = {'image_name': image_name}

                    # Save keypoint data
                    for j in range(len(keypoints[index])):
                        data[f'x{j}'] = keypoints[index][j][0]
                        data[f'y{j}'] = keypoints[index][j][1]

                    all_data.append(data)
                    cv2.imwrite(output_path, cropped_person)
                    a += 1
        i += 1

    print(f"Total frames processed: {i}, Total cropped images saved: {a-295}")
    cap.release()
    cv2.destroyAllWindows()

    # Convert to DataFrame
    df = pd.DataFrame(all_data)

    # Path to your CSV file
    csv_file_path = 'data/keypoints.csv'
    df.to_csv(csv_file_path, mode='a', header=False, index=False) # Append to existing file
    print(f"Keypoint data for Suspicious behavior appended to {csv_file_path}")