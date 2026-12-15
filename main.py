import cv2

from hand_tracking.detector import HandDetector
from effects.shape import ShapeRenderer


def main():

    cap = cv2.VideoCapture(0)
    detector = HandDetector()
    renderer = ShapeRenderer()

    show_skeleton = True

    # Create resizable window
    cv2.namedWindow("Hand-Filter", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hand-Filter", 1280, 720)

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        # mirror camera
        frame = cv2.flip(frame, 1)

        # detect hands
        frame, results = detector.find_hands(
            frame,
            draw=show_skeleton
        )

        # drawing of connecting shape
        frame = renderer.draw(
            frame,
            detector.hand_data
        )

        # display
        cv2.imshow("Hand-Filter", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("s"):
            show_skeleton = not show_skeleton

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
