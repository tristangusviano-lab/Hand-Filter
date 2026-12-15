import cv2
import mediapipe as mp

from utils.geometry import LandmarkSmoother


class HandDetector:

    def __init__(
        self,
        max_hands=2,
        detection_confidence=0.6,
        tracking_confidence=0.65
    ):
        self.mp_hands = mp.solutions.hands
        self.smoother = LandmarkSmoother(alpha=0.35)

        self.detector = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=1,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

        self.connections = self.mp_hands.HAND_CONNECTIONS

        self.hand_data = {}

    def find_hands(self, frame, draw=True):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)

        height, width, _ = frame.shape

        self.hand_data = {}

        if results.multi_hand_landmarks:

            for hand_id, hand in enumerate(results.multi_hand_landmarks):

                # identify hand
                handedness = results.multi_handedness[hand_id]
                label = handedness.classification[0].label

                # smooth landmarks
                smoothed = self.smoother.smooth(
                    label,
                    hand.landmark
                )

                self.hand_data[label] = smoothed

                if draw:

                    # draw smoothed skeleton
                    for start, end in self.connections:

                        x1, y1 = smoothed[start][:2]
                        x2, y2 = smoothed[end][:2]

                        cv2.line(
                            frame,
                            (int(x1 * width), int(y1 * height)),
                            (int(x2 * width), int(y2 * height)),
                            (255, 255, 255),
                            2
                        )

                    # draw smoothed landmarks
                    for x, y, z in smoothed:

                        cv2.circle(
                            frame,
                            (int(x * width), int(y * height)),
                            4,
                            (0, 0, 255),
                            -1
                        )

                    cv2.putText(
                        frame,
                        label,
                        (
                            int(smoothed[0][0] * width),
                            int(smoothed[0][1] * height)
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 0, 0),
                        2
                    )

        

        return frame, results

    def close(self):
        self.detector.close()
