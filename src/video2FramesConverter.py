"""import cv2
import os
import numpy as np
import shutil

# === Configuration for extracting from video===
video_path = r"C:/Users/12445/Downloads/MicrosoftTeams-video (8).mp4"  # video path
output_folder = r"G:\working2023\AI study\pump_api_project\frames"     # Folder to save unique frames
image_format = "jpg"                   # Change to "png" if needed
diff_threshold = 30          # Lower = more sensitive, Higher = fewer frames

# === Create output directory ===
os.makedirs(output_folder, exist_ok=True)

# === Load the video ===
cap = cv2.VideoCapture(video_path)
frame_count = 0
saved_count = 0
last_saved_gray = None

# === Read and selectively save frames ===
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Convert to grayscale for comparison
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Save the first frame or if difference exceeds threshold
    if last_saved_gray is None:
        save = True
    else:
        diff = cv2.absdiff(gray, last_saved_gray)
        score = np.mean(diff)
        save = score > diff_threshold

    if save:
        filename = os.path.join(output_folder, f"frame_{frame_count:05d}.{image_format}")
        cv2.imwrite(filename, frame)
        last_saved_gray = gray.copy()
        saved_count += 1

    frame_count += 1

# === Release resources ===
cap.release()

print(f"✅ Done: Processed {frame_count} frames, saved {saved_count} unique frames to '{output_folder}'.")"""

import os
import cv2

# === Configuration ===
input_folder = r"G:\working2023\AI study\pump_api_project\frames"       # 🔁 Your current image folder
output_folder = r"G:\working2023\AI study\pump_api_project\frames\less"       # Or use same as input to overwrite
angle = 270                             # Clockwise

# === Create output folder ===
os.makedirs(output_folder, exist_ok=True)

# === Get all image files ===
image_files = [f for f in os.listdir(input_folder)
               if f.lower().endswith((".jpg", ".jpeg", ".png"))]

for fname in image_files:
    path = os.path.join(input_folder, fname)
    image = cv2.imread(path)

    if image is None:
        print(f"⚠️ Skipping unreadable image: {fname}")
        continue

    # Rotate 90 degrees clockwise
    #rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    # Save to output folder
    output_path = os.path.join(output_folder, fname)
    cv2.imwrite(output_path, rotated)

print(f"✅ Done: Rotated {len(image_files)} images by -90° to '{output_folder}'")
'''

import os
import cv2
import numpy as np
import shutil

# === Configuration ===
input_folder = r"G:\working2023\AI study\pump_api_project\frames\less"         # Folder with all original frames
output_folder = r"G:\working2023\AI study\pump_api_project\frames"   # Folder to save only different frames
diff_threshold = 40                 # Lower = more sensitive

# === Create output folder ===
os.makedirs(output_folder, exist_ok=True)

# === Get sorted list of image files ===
frame_files = sorted([
    f for f in os.listdir(input_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

last_saved_gray = None
saved_count = 0

for fname in frame_files:
    path = os.path.join(input_folder, fname)
    frame = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if frame is None:
        print(f"⚠️ Skipping unreadable image: {fname}")
        continue

    if last_saved_gray is None:
        save = True
    else:
        diff = cv2.absdiff(frame, last_saved_gray)
        score = np.mean(diff)
        save = score > diff_threshold

    if save:
        output_path = os.path.join(output_folder, fname)
        shutil.copy(path, output_path)
        last_saved_gray = frame.copy()
        saved_count += 1

print(f"✅ Optimized: {saved_count} significantly different frames saved in '{output_folder}'")'''
