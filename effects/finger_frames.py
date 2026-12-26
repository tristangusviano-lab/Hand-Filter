
import cv2
import numpy as np


class FingerFrames:

    # fingertip and wrist landmark indices
    FINGER_TIPS = [4, 8, 12, 16, 20, 0]

    # adjacent polygon pairs
    POLYGON_PAIRS = [
        (0, 1),  # thumb-index
        (1, 2),  # index-middle
        (2, 3),  # middle-ring
        (3, 4),  # ring-pinky
        (4, 5),  # pinky-wrist
        (5, 0)   # wrist-thumb
    ]

    def __init__(self):

        # contact thresholds
        self.contact_threshold = 1.2
        self.release_threshold = 1.5

        # stabilize each polygon independently
        self.candidate_frames = [0] * 6
        self.active_polygons = [False] * 6

        # randomized unique filters
        self.shape_filters = [None] * 6

    # reset all polygon states
    def reset(self):

        self.candidate_frames = [0] * 6
        self.active_polygons = [False] * 6
        self.shape_filters = [None] * 6

    # update one polygon's contact state
    def update_polygon(self, index, left, right, renderer):

        first_index, second_index = self.POLYGON_PAIRS[index]

        first_tip = self.FINGER_TIPS[first_index]
        second_tip = self.FINGER_TIPS[second_index]

        distance_a = np.linalg.norm(
            left[first_tip][:2] - right[first_tip][:2]
        )

        distance_b = np.linalg.norm(
            left[second_tip][:2] - right[second_tip][:2]
        )

        threshold = (
            self.release_threshold
            if self.active_polygons[index]
            else self.contact_threshold
        )

        touching = (
            distance_a < threshold
            and distance_b < threshold
        )

        if touching:

            self.candidate_frames[index] += 1

            if self.candidate_frames[index] >= 3:

                if not self.active_polygons[index]:

                    self.active_polygons[index] = True

                    # find filters not used by other active polygons
                    used_filters = {
                        self.shape_filters[i]
                        for i in range(6)
                        if i != index
                        and self.active_polygons[i]
                        and self.shape_filters[i] is not None
                    }

                    available_filters = [
                        mode
                        for mode in range(len(renderer.MODES))
                        if mode not in used_filters
                    ]

                    # randomly assign an unused filter
                    if available_filters:

                        self.shape_filters[index] = int(
                            np.random.choice(available_filters)
                        )

        else:

            self.candidate_frames[index] = 0
            self.active_polygons[index] = False
            self.shape_filters[index] = None

    # draw independent fingertip polygons
    def draw(self, frame, hand_data, renderer):

        left = hand_data.get("Left")
        right = hand_data.get("Right")

        if left is None or right is None:
            self.reset()
            return frame

        height, width = frame.shape[:2]

        source = frame.copy()

        accumulated = np.zeros(
            (height, width, 3),
            dtype=np.float32
        )

        total_weights = np.zeros(
            (height, width),
            dtype=np.float32
        )

        active_shapes = []

        original_mode = renderer.mode_index

        for index, (first_index, second_index) in enumerate(
            self.POLYGON_PAIRS
        ):

            self.update_polygon(
                index,
                left,
                right,
                renderer
            )

            if not self.active_polygons[index]:
                continue

            first_tip = self.FINGER_TIPS[first_index]
            second_tip = self.FINGER_TIPS[second_index]

            # use the four actual landmark positions
            corners = np.array([
                left[first_tip][:2],
                right[first_tip][:2],
                right[second_tip][:2],
                left[second_tip][:2]
            ])

            polygon = np.round(
                corners * np.array([width, height])
            ).astype(np.int32)

            mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            cv2.fillPoly(
                mask,
                [polygon],
                255
            )

            # apply this polygon's unique filter
            renderer.mode_index = self.shape_filters[index]

            filtered = renderer.create_effect(source).astype(
                np.float32
            )

            weight = mask.astype(np.float32) / 255.0

            accumulated += filtered * weight[:, :, np.newaxis]
            total_weights += weight

            active_shapes.append(polygon)

        renderer.mode_index = original_mode

        # blend all overlapping filters
        active = total_weights > 0

        if np.any(active):

            blended = (
                accumulated[active]
                / total_weights[active, np.newaxis]
            )

            result = source.copy()

            result[active] = np.clip(
                blended,
                0,
                255
            ).astype(np.uint8)

        else:

            result = source.copy()

        # draw subtle outlines after blending
        for polygon in active_shapes:

            cv2.polylines(
                result,
                [polygon],
                True,
                (220, 220, 220),
                1,
                cv2.LINE_AA
            )

        return result
