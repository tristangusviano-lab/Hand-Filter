import cv2
from hand_tracking.detector import HandDetector
from effects.shape import ShapeRenderer
from effects.sandevistan import Sandevistan
from effects.finger_frames import FingerFrames


def draw_skeleton(frame, detector):

    height, width = frame.shape[:2]

    for label, landmarks in detector.hand_data.items():

        # draw connections
        for start, end in detector.connections:

            x1, y1 = landmarks[start][:2]
            x2, y2 = landmarks[end][:2]

            cv2.line(
                frame,
                (int(x1 * width), int(y1 * height)),
                (int(x2 * width), int(y2 * height)),
                (0, 255, 0),
                2
            )

        # draw landmarks
        for x, y, z in landmarks:

            cv2.circle(
                frame,
                (int(x * width), int(y * height)),
                4,
                (0, 0, 0),
                -1
            )

    return frame


def main():

    cap = cv2.VideoCapture(0)

    detector = HandDetector()
    renderer = ShapeRenderer()
    sandevistan = Sandevistan()
    finger_frames = FingerFrames()

    show_overlay = True

    # available modes
    modes = [
        "Normal Filters",
        "Sandevistan",
        "Finger Frames"
    ]

    mode_index = 0

    cv2.namedWindow(
        "Hand-Filter",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        "Hand-Filter",
        1280,
        720
    )

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        # mirror camera
        frame = cv2.flip(frame, 1)

        # detect hands without drawing skeleton
        frame, results = detector.find_hands(
            frame,
            draw=False
        )

        # normal filters
        if mode_index == 0:

            frame = renderer.draw(
                frame,
                detector.hand_data
            )

        # sandevistan
        elif mode_index == 1:

            frame = sandevistan.apply(frame)

        # finger frames
        elif mode_index == 2:

            frame = finger_frames.draw(
                frame,
                detector.hand_data,
                renderer
            )

        # draw skeleton and mode text
        if show_overlay:

            frame = draw_skeleton(
                frame,
                detector
            )

            cv2.putText(
                frame,
                modes[mode_index],
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 0),
                2,
                cv2.LINE_AA
            )

        cv2.imshow(
            "Hand-Filter",
            frame
        )

        # keyboard controls
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("s"):
            show_overlay = not show_overlay

        elif key == ord("w"):

            mode_index = (
                mode_index + 1
            ) % len(modes)

            sandevistan.active = (
                mode_index == 1
            )

            sandevistan.reset()
            finger_frames.reset()

            print(
                "Mode:",
                modes[mode_index]
            )

    # cleanup
    cap.release()
    detector.close()
    sandevistan.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
