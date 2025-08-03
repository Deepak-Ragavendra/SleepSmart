import cv2
import joblib
from src.posture_detector import PoseDetector
from src.utils import extract_keypoints
from src.recommender import recommend_posture, food_recommendation

LABEL_MAP_REV = {0: "Back", 1: "Side", 2: "Stomach"}
model = joblib.load("models/posture_model.pkl")
detector = PoseDetector()
cap = cv2.VideoCapture(0)

posture = None
while True:
    ret, frame = cap.read()
    if not ret:
        break
    landmarks = detector.detect_pose(frame)
    keypoints = extract_keypoints(landmarks)
    prediction = model.predict([keypoints])[0]
    posture = LABEL_MAP_REV[prediction]
    frame = detector.draw_landmarks(frame, landmarks)
    cv2.putText(frame, f"Posture: {posture}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Posture Detection", frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Recommendations
if posture is not None:
    print("Recommendation:", recommend_posture(posture))
    print("Food Tips:")
    for tip in food_recommendation():
        print("-", tip)
else:
    print("No posture detected. No recommendations available.")
