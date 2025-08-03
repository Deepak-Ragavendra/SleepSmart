import cv2
import mediapipe as mp

class PoseDetector:
    def __init__(self):
        self.pose = mp.solutions.pose.Pose()
        self.drawing = mp.solutions.drawing_utils

    def __del__(self):
        self.pose.close()

    def detect_pose(self, image):
        rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb_img)
        return result.pose_landmarks

    def draw_landmarks(self, image, landmarks):
        if landmarks:
            self.drawing.draw_landmarks(
                image, landmarks, mp.solutions.pose.POSE_CONNECTIONS)
        return image