def extract_keypoints(landmarks):
    """
    Converts pose landmarks to a flat list of (x, y, z, visibility)
    If no landmarks are present, returns a zero vector.
    """
    if landmarks:
        keypoints = []
        for lm in landmarks.landmark:
            keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])
        return keypoints
    else:
        return [0.0] * (33 * 4)  # 33 landmarks × 4 features
