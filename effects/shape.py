
import cv2
import numpy as np
import time


class ShapeRenderer:

    MODES = [
        "Neon Pulse",
        "Inferno",
        "Comic Book",
        "Black & White",
        "Analog Horror",
        "Pixelated",
        "Thermal",
        "RGB Glitch",
        "Negative",
        "Cyber Edges"
    ]

    def __init__(self):

        self.mode_index = 0

        # filter-changing gesture
        self.gesture_ready = True
        self.last_toggle = 0
        self.cooldown = 0.8

        # fullscreen filter gesture
        self.background_active = False
        self.fist_ready = True
        self.last_fist_toggle = 0

    # detect pinch using only the four fingertips
    def is_pinching(self, left, right):

        thumb_distance = np.linalg.norm(
            left[4][:2] - right[4][:2]
        )

        index_distance = np.linalg.norm(
            left[8][:2] - right[8][:2]
        )

        return (
            thumb_distance < 0.045
            and index_distance < 0.045
        )

    # fist detection
    def is_fist(self, landmarks):

        wrist = landmarks[0][:2]

        finger_pairs = [
            (6, 8),
            (10, 12),
            (14, 16),
            (18, 20)
        ]

        curled = 0

        for pip, tip in finger_pairs:

            pip_distance = np.linalg.norm(
                landmarks[pip][:2] - wrist
            )

            tip_distance = np.linalg.norm(
                landmarks[tip][:2] - wrist
            )

            if tip_distance < pip_distance:
                curled += 1

        return curled >= 4

    # change filter mode
    def update_gesture(self, both_pinching):

        current_time = time.time()

        if not both_pinching:
            self.gesture_ready = True
            return

        if (
            self.gesture_ready
            and current_time - self.last_toggle >= self.cooldown
        ):

            self.mode_index = (
                self.mode_index + 1
            ) % len(self.MODES)

            self.last_toggle = current_time
            self.gesture_ready = False

    # toggle fullscreen filter
    def update_fist_toggle(self, both_fists):

        current_time = time.time()

        if not both_fists:
            self.fist_ready = True
            return

        if (
            self.fist_ready
            and current_time - self.last_fist_toggle > 0.8
        ):

            self.background_active = not self.background_active

            self.last_fist_toggle = current_time
            self.fist_ready = False

    # create visual effects
    def create_effect(self, frame):

        height, width = frame.shape[:2]
        mode = self.mode_index

        # neon pulse
        if mode == 0:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            edges = cv2.Canny(gray, 60, 140)

            glow = cv2.dilate(
                edges,
                np.ones((5, 5), np.uint8),
                iterations=2
            )

            result = np.zeros_like(frame)
            result[:, :, 0] = glow
            result[:, :, 1] = glow
            result[:, :, 2] = glow // 4

            return result

        # inferno
        elif mode == 1:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            return cv2.applyColorMap(
                gray,
                cv2.COLORMAP_INFERNO
            )

        # comic book
        elif mode == 2:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            gray = cv2.medianBlur(gray, 7)

            edges = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY,
                9,
                7
            )

            color = cv2.bilateralFilter(
                frame,
                9,
                250,
                250
            )

            return cv2.bitwise_and(
                color,
                color,
                mask=edges
            )

        # black and white
        elif mode == 3:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            return cv2.cvtColor(
                gray,
                cv2.COLOR_GRAY2BGR
            )

        # analog horror
        elif mode == 4:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            gray = cv2.equalizeHist(gray)

            result = np.zeros_like(frame)
            result[:, :, 1] = gray // 4
            result[:, :, 2] = gray

            for y in range(0, height, 3):
                result[y:y + 1] = (
                    result[y:y + 1] * 0.4
                )

            noise = np.random.randint(
                0,
                20,
                (height, width, 1),
                dtype=np.uint8
            )

            return cv2.add(
                result,
                np.repeat(noise, 3, axis=2)
            )

        # pixelated
        elif mode == 5:

            small = cv2.resize(
                frame,
                (
                    max(1, width // 18),
                    max(1, height // 18)
                ),
                interpolation=cv2.INTER_LINEAR
            )

            return cv2.resize(
                small,
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

        # thermal
        elif mode == 6:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            return cv2.applyColorMap(
                gray,
                cv2.COLORMAP_INFERNO
            )

        # rgb glitch
        elif mode == 7:

            result = frame.copy()
            shift = 8

            result[:, :, 0] = np.roll(
                frame[:, :, 0],
                -shift,
                axis=1
            )

            result[:, :, 2] = np.roll(
                frame[:, :, 2],
                shift,
                axis=1
            )

            return result

        # negative
        elif mode == 8:

            return cv2.bitwise_not(frame)

        # cyber edges
        elif mode == 9:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            edges = cv2.Canny(
                gray,
                70,
                150
            )

            result = np.zeros_like(frame)
            result[:, :, 0] = edges
            result[:, :, 1] = edges // 2
            result[:, :, 2] = edges

            return result

        return frame

    # main render function
    def draw(self, frame, hand_data):

        left = hand_data.get("Left")
        right = hand_data.get("Right")

        if left is None or right is None:
            return frame

        both_pinching = self.is_pinching(
            left,
            right
        )

        both_fists = (
            self.is_fist(left)
            and self.is_fist(right)
        )

        self.update_gesture(both_pinching)
        self.update_fist_toggle(both_fists)

        height, width = frame.shape[:2]

        corners = np.array([
            left[4][:2],
            right[4][:2],
            right[8][:2],
            left[8][:2]
        ])

        polygon = np.round(
            corners * np.array([width, height])
        ).astype(np.int32)

        # fullscreen filter
        if self.background_active:

            frame = self.create_effect(frame)

        else:

            # apply filter only inside the shape
            filtered = self.create_effect(frame)

            mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            cv2.fillPoly(
                mask,
                [polygon],
                255
            )

            frame[mask == 255] = filtered[mask == 255]

        # draw shape outline
        cv2.polylines(
            frame,
            [polygon],
            True,
            (255, 255, 255),
            2
        )

        return frame
