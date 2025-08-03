import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import cv2
import csv

from src.posture_detector import PoseDetector
from src.utils import extract_keypoints

LABEL = input("Enter posture label (Back/Side/Stomach): ")
LABEL_MAP = {"Back": 0, "Side": 1, "Stomach": 2}
OUTPUT_FILE = f"data/{LABEL.lower()}_keypoints.csv"

detector = PoseDetector()
cap = cv2.VideoCapture(0)

with open(OUTPUT_FILE, mode='w', newline='') as file:
    writer = csv.writer(file)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        landmarks = detector.detect_pose(frame)
        frame = detector.draw_landmarks(frame, landmarks)

        # Extract and save keypoints
        keypoints = extract_keypoints(landmarks)
        writer.writerow([LABEL_MAP[LABEL]] + keypoints)

        cv2.imshow("Collecting Data", frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
