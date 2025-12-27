import os
import pandas as pd

# Define paths using relative paths
keypoints_csv_path = 'data/keypoints.csv'
dataset_csv_path = 'data/dataset.csv'
sus_path = 'data/processed_images/Suspicious'
normal_path = 'data/processed_images/Normal'

# Load the combined keypoints CSV
df = pd.read_csv(keypoints_csv_path)

# Function to get the label based on the image's folder
def get_label(image_name, sus_path, normal_path):
    sus_images = os.listdir(sus_path)
    normal_images = os.listdir(normal_path)
    
    if image_name in sus_images:
        return 'Suspicious'
    elif image_name in normal_images:
        return 'Normal'
    else:
        return None

# Apply the labeling function
df['label'] = df['image_name'].apply(lambda x: get_label(x, sus_path, normal_path))

# Drop rows where a label could not be assigned
df.dropna(subset=['label'], inplace=True)

# Save the final labeled dataset
df.to_csv(dataset_csv_path, index=False)

print(f"Final labeled dataset saved to {dataset_csv_path}")