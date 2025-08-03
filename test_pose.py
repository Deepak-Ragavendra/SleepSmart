import cv2
from src.posture_detector import PoseDetector

detector = PoseDetector()

cap = cv2.VideoCapture(0)  # 0 for webcam

while True:
    success, frame = cap.read()
    if not success:
        break

    landmarks = detector.detect_pose(frame)
    frame = detector.draw_landmarks(frame, landmarks)

    cv2.imshow("Pose Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
