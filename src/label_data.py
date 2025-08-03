import cv2
import mediapipe as mp
import pandas as pd
import os

# Setup
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False)
landmark_names = [f'{coord}_{i}' for i in range(33) for coord in ['x', 'y', 'z', 'visibility']]
data = []

# Label map
label_map = {'l': 'lying', 's': 'sitting', 't': 'standing'}

cap = cv2.VideoCapture(0)  # use 0 for webcam

print("Press 'l' for lying, 's' for sitting, 't' for standing. Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.imshow("Labeling Pose Data", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif chr(key) in label_map and results.pose_landmarks:
        row = []
        for lm in results.pose_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z, lm.visibility])
        row.append(label_map[chr(key)])
        data.append(row)
        print(f"Captured: {label_map[chr(key)]}, Total samples: {len(data)}")

cap.release()
cv2.destroyAllWindows()

# Save to CSV
if data:
    df = pd.DataFrame(data, columns=landmark_names + ['label'])
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/pose_labels.csv', index=False)
    print("Saved labeled data to data/pose_labels.csv")
else:
    print("No data captured.")
