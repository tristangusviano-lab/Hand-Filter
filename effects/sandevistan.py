
import cv2
import numpy as np
import mediapipe as mp
from collections import deque


class Sandevistan:

    def __init__(self):

        self.active = False

        # person segmentation
        self.segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=1
        )

        # body pose tracking
        self.mp_pose = mp.solutions.pose

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.6
        )

        self.pose_connections = self.mp_pose.POSE_CONNECTIONS

        # previous frames, masks and pose landmarks
        self.frame_history = deque(maxlen=10)

    # create rainbow colour
    def rainbow_color(self, index, total):

        hue = int(
            (index / max(total, 1)) * 179
        )

        hsv = np.uint8([[
            [hue, 255, 255]
        ]])

        bgr = cv2.cvtColor(
            hsv,
            cv2.COLOR_HSV2BGR
        )[0][0]

        return tuple(
            int(value) for value in bgr
        )

    # draw body skeleton
    def draw_pose(self, frame, landmarks, color):

        if landmarks is None:
            return frame

        height, width = frame.shape[:2]

        points = []

        for landmark in landmarks:

            if landmark.visibility < 0.45:
                points.append(None)
                continue

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

        # draw body connections
        for start, end in self.pose_connections:

            if (
                points[start] is None
                or points[end] is None
            ):
                continue

            cv2.line(
                frame,
                points[start],
                points[end],
                color,
                3,
                cv2.LINE_AA
            )

        # draw body joints
        for point in points:

            if point is None:
                continue

            cv2.circle(
                frame,
                point,
                4,
                color,
                -1,
                cv2.LINE_AA
            )

        return frame

    # apply sandevistan
    def apply(self, frame):

        if not self.active:

            self.frame_history.clear()
            return frame

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # detect person
        segmentation = self.segmenter.process(rgb)

        raw_mask = segmentation.segmentation_mask

        person_mask = np.clip(
            (raw_mask - 0.15) / 0.7,
            0,
            1
        )

        person_mask = cv2.GaussianBlur(
            person_mask.astype(np.float32),
            (0, 0),
            3
        )

        # detect body pose
        pose_results = self.pose.process(rgb)

        pose_landmarks = None

        if pose_results.pose_landmarks:
            pose_landmarks = [
                landmark
                for landmark in pose_results.pose_landmarks.landmark
            ]

        # store previous frame
        self.frame_history.append((
            frame.copy(),
            person_mask.copy(),
            pose_landmarks
        ))

        # green-tinted background
        green_background = np.zeros_like(frame)

        green_background[:, :, 1] = 180
        green_background[:, :, 0] = 35
        green_background[:, :, 2] = 25

        result = cv2.addWeighted(
            frame,
            0.30,
            green_background,
            0.70,
            0
        )

        history = list(self.frame_history)[:-1]
        total = len(history)

        # draw rainbow afterimages
        for index, (old_frame, old_mask, old_pose) in enumerate(history):

            color = self.rainbow_color(
                index,
                total
            )

            color_layer = np.zeros_like(old_frame)
            color_layer[:] = color

            tinted_person = cv2.addWeighted(
                old_frame,
                0.35,
                color_layer,
                0.65,
                0
            )

            # draw pose skeleton on the afterimage
            tinted_person = self.draw_pose(
                tinted_person,
                old_pose,
                color
            )

            trail_strength = (
                1.0 - (index / max(total, 1)) * 0.10
            )

            alpha = (
                old_mask * trail_strength
            )[:, :, np.newaxis]

            result = (
                tinted_person * alpha
                + result * (1 - alpha)
            ).astype(np.uint8)

        # keep current person in front
        current_alpha = person_mask[:, :, np.newaxis]

        result = (
            frame * current_alpha
            + result * (1 - current_alpha)
        ).astype(np.uint8)

        return result

    # clear previous frames
    def reset(self):

        self.frame_history.clear()

    # release resources
    def close(self):

        self.segmenter.close()
        self.pose.close()
        self.frame_history.clear()
