
import numpy as np


class LandmarkSmoother:

    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.previous_landmarks = {}

    def smooth(self, hand_id, landmarks):

        current = np.array(
            [[point.x, point.y, point.z] for point in landmarks]
        )

        if hand_id not in self.previous_landmarks:
            self.previous_landmarks[hand_id] = current
            return current

        previous = self.previous_landmarks[hand_id]

        smoothed = (
            self.alpha * current
            + (1 - self.alpha) * previous
        )

        self.previous_landmarks[hand_id] = smoothed

        return smoothed

    def reset(self):
        self.previous_landmarks.clear()
