import os
import shutil

# Define source and target directories using relative paths
source_directory = 'data/raw_images'
normal_folder = 'data/processed_images/Normal'
suspicious_folder = 'data/processed_images/Suspicious'

# Ensure the target directories exist
os.makedirs(normal_folder, exist_ok=True)
os.makedirs(suspicious_folder, exist_ok=True)

# Loop through all files in the source directory
for file_name in os.listdir(source_directory):
    file_path = os.path.join(source_directory, file_name)
    
    if os.path.isfile(file_path) and file_name.startswith('person_nn_'):
        try:
            number = int(file_name.split('_')[2].split('.')[0])
            
            # Files with numbers 0-294 are 'Normal'
            if 0 <= number <= 294:
                shutil.move(file_path, os.path.join(normal_folder, file_name))
                print(f'Moved {file_name} to Normal folder.')
            # All other files are 'Suspicious'
            else:
                shutil.move(file_path, os.path.join(suspicious_folder, file_name))
                print(f'Moved {file_name} to Suspicious folder.')
        except (IndexError, ValueError):
            print(f"Could not parse number from {file_name}, skipping.")

print("File shuffling complete.")