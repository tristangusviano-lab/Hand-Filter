import cv2
import numpy as np
import time


class ShapeRenderer:

    MODES = [
        "Pink",
        "Night Vision",
        "Pixelated",
        "Thermal",
        "RGB Glitch",
        "Negative",
        "Cyber Edges",
        "Distortion"
    ]

    def __init__(self, alpha=0.3):

        self.alpha = alpha
        self.mode_index = 0

        # filter-changing gesture
        self.gesture_ready = True
        self.last_toggle = 0
        self.cooldown = 0.8

        # fullscreen filter gesture
        self.background_active = False
        self.fist_ready = True
        self.last_fist_toggle = 0

    # cross hand detection

    def is_pinching(self, left, right):

        left_thumb = left[4][:2]
        right_thumb = right[4][:2]

        left_index = left[8][:2]
        right_index = right[8][:2]

        thumb_distance = np.linalg.norm(
            left_thumb - right_thumb
        )

        index_distance = np.linalg.norm(
            left_index - right_index
        )

        return (
            thumb_distance < 0.06
            and index_distance < 0.06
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

    # filter effects

    def create_effect(self, frame):

        height, width = frame.shape[:2]
        mode = self.mode_index

        # 1. night Vision
        if mode == 1:

            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            gray = cv2.equalizeHist(gray)

            result = np.zeros_like(frame)

            result[:, :, 1] = gray
            result[:, :, 0] = gray // 5

            return result

        # 2. pixelated
        elif mode == 2:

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

        # 3. thermal
        elif mode == 3:

            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            return cv2.applyColorMap(
                gray,
                cv2.COLORMAP_INFERNO
            )

        # 4. RGB Glitch
        elif mode == 4:

            result = frame.copy()
            shift = 8

            result[:, :, 0] = np.roll(
                frame[:, :, 0], -shift, axis=1
            )

            result[:, :, 2] = np.roll(
                frame[:, :, 2], shift, axis=1
            )

            return result

        # 5. negative
        elif mode == 5:

            return cv2.bitwise_not(frame)

        # 6. cyber Edges
        elif mode == 6:

            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            edges = cv2.Canny(gray, 70, 150)

            result = np.zeros_like(frame)

            result[:, :, 0] = edges
            result[:, :, 1] = edges // 2
            result[:, :, 2] = edges

            return result

        # 7. distortion
        elif mode == 7:

            y, x = np.indices(
                (height, width),
                dtype=np.float32
            )

            phase = time.time()

            map_x = x + 12 * np.sin(
                y * 0.035 + phase * 3
            )

            map_y = y + 8 * np.sin(
                x * 0.025 + phase * 2
            )

            return cv2.remap(
                frame,
                map_x,
                map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT
            )

        # 0. Original
        return frame

    #main render function

    def draw(self, frame, hand_data):

        left = hand_data.get("Left")
        right = hand_data.get("Right")

        if left is None or right is None:
            return frame

        # detect cross-hand finger touch
        both_pinching = self.is_pinching(
            left,
            right
        )

        # detect both fists
        both_fists = (
            self.is_fist(left)
            and self.is_fist(right)
        )

        # update gestures
        self.update_gesture(both_pinching)
        self.update_fist_toggle(both_fists)

        height, width = frame.shape[:2]

        # quadrilateral corners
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

            if self.mode_index == 0:

                overlay = frame.copy()
                overlay[:] = (255, 0, 180)

                frame = cv2.addWeighted(
                    overlay,
                    0.25,
                    frame,
                    0.75,
                    0
                )

            else:

                frame = self.create_effect(frame)

        #shape filtering


        elif self.mode_index == 0:

            overlay = frame.copy()

            cv2.fillPoly(
                overlay,
                [polygon],
                (255, 0, 180)
            )

            frame = cv2.addWeighted(
                overlay,
                self.alpha,
                frame,
                1 - self.alpha,
                0
            )

        else:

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

        # draw quadrilateral outline
        cv2.polylines(
            frame,
            [polygon],
            True,
            (255, 255, 255),
            2
        )

        return frame
