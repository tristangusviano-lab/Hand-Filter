
import cv2
import av
import streamlit as st
import streamlit_hotkeys as hotkeys

from threading import Lock
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from hand_tracking.detector import HandDetector
from effects.shape import ShapeRenderer
from effects.sandevistan import Sandevistan
from effects.finger_frames import FingerFrames


# cache filter names
@st.cache_data
def get_filter_modes():
    return list(ShapeRenderer.MODES)


# release cached resources
def close_session_resources(resources):

    try:
        resources["detector"].close()
        resources["sandevistan"].close()
    except Exception:
        pass


# create resources for each browser session
@st.cache_resource(
    scope="session",
    on_release=close_session_resources
)
def get_session_resources():

    detector = HandDetector()
    renderer = ShapeRenderer()
    sandevistan = Sandevistan()
    finger_frames = FingerFrames()

    # website controls filter selection
    renderer.update_gesture = lambda both_pinching: None

    # normalized landmark distance thresholds
    finger_frames.contact_threshold = 1.2
    finger_frames.release_threshold = 1.5

    return {
        "detector": detector,
        "renderer": renderer,
        "sandevistan": sandevistan,
        "finger_frames": finger_frames
    }


class HandFilterProcessor(VideoProcessorBase):

    def __init__(self, resources):

        self.lock = Lock()

        self.mode = "Normal Filters"
        self.filter_name = ShapeRenderer.MODES[0]
        self.show_skeleton = True

        self.last_mode = self.mode

        # reuse cached session resources
        self.detector = resources["detector"]
        self.renderer = resources["renderer"]
        self.sandevistan = resources["sandevistan"]
        self.finger_frames = resources["finger_frames"]

    # update website settings
    def update_settings(self, mode, filter_name, show_skeleton):

        with self.lock:
            self.mode = mode
            self.filter_name = filter_name
            self.show_skeleton = show_skeleton

    # draw hand skeleton
    def draw_skeleton(self, frame):

        height, width = frame.shape[:2]

        for landmarks in self.detector.hand_data.values():

            # draw connections
            for start, end in self.detector.connections:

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

    # process webcam frames
    def recv(self, video_frame):

        frame = video_frame.to_ndarray(format="bgr24")

        # mirror camera
        frame = cv2.flip(frame, 1)

        with self.lock:
            mode = self.mode
            filter_name = self.filter_name
            show_skeleton = self.show_skeleton

        # reset effects when changing modes
        if mode != self.last_mode:

            self.sandevistan.reset()
            self.finger_frames.reset()

            self.last_mode = mode

        # detect hands without drawing skeleton
        frame, results = self.detector.find_hands(
            frame,
            draw=False
        )

        # normal filters
        if mode == "Normal Filters":

            self.sandevistan.active = False

            self.renderer.mode_index = (
                ShapeRenderer.MODES.index(filter_name)
            )

            frame = self.renderer.draw(
                frame,
                self.detector.hand_data
            )

        # sandevistan
        elif mode == "Sandevistan":

            self.sandevistan.active = True
            frame = self.sandevistan.apply(frame)

        # finger frames
        elif mode == "Finger Frames":

            self.sandevistan.active = False

            frame = self.finger_frames.draw(
                frame,
                self.detector.hand_data,
                self.renderer
            )

        # independently toggle hand skeleton
        if show_skeleton:
            frame = self.draw_skeleton(frame)

        return av.VideoFrame.from_ndarray(
            frame,
            format="bgr24"
        )


# website layout
st.set_page_config(
    page_title="Hand-Filter",
    page_icon="✋",
    layout="wide"
)

# initialise settings
if "selected_mode" not in st.session_state:
    st.session_state.selected_mode = "Normal Filters"

if "show_skeleton" not in st.session_state:
    st.session_state.show_skeleton = True

modes = [
    "Normal Filters",
    "Sandevistan",
    "Finger Frames"
]

# register keyboard shortcuts
hotkeys.activate([
    hotkeys.hk(
        "switch_mode",
        "w",
        help="Switch modes"
    ),
    hotkeys.hk(
        "toggle_skeleton",
        "s",
        help="Toggle hand skeleton"
    )
])

# W cycles through modes
if hotkeys.pressed("switch_mode"):

    current_index = modes.index(
        st.session_state.selected_mode
    )

    st.session_state.selected_mode = modes[
        (current_index + 1) % len(modes)
    ]

# S toggles hand skeleton
if hotkeys.pressed("toggle_skeleton"):

    st.session_state.show_skeleton = (
        not st.session_state.show_skeleton
    )


st.title("Hand-Filter")
st.caption("Real-time hand tracking and visual effects")

st.divider()

# sidebar controls
st.sidebar.title("Controls")

selected_mode = st.sidebar.selectbox(
    "Select Mode",
    modes,
    key="selected_mode"
)

filter_modes = get_filter_modes()

selected_filter = filter_modes[0]

if selected_mode == "Normal Filters":

    selected_filter = st.sidebar.selectbox(
        "Select Filter",
        filter_modes
    )

show_skeleton = st.sidebar.checkbox(
    "Show Hand Skeleton",
    key="show_skeleton"
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Keyboard Controls**

    - **W** - Switch between modes
    - **S** - Toggle hand skeleton

    **Mouse Controls**

    - Select filters from the sidebar.
    - Toggle skeleton visibility using the checkbox.
    """
)

# get cached resources
resources = get_session_resources()

# webcam display
st.subheader(selected_mode)

if selected_mode == "Normal Filters":
    st.caption(f"Active filter: {selected_filter}")

elif selected_mode == "Sandevistan":
    st.caption("Rainbow afterimages with body pose tracking.")

elif selected_mode == "Finger Frames":
    st.caption("Independent filters generated by finger contact.")

ctx = webrtc_streamer(
    key="hand-filter",
    video_processor_factory=lambda: HandFilterProcessor(resources),
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

# update webcam processor settings
if ctx.video_processor:

    ctx.video_processor.update_settings(
        selected_mode,
        selected_filter,
        show_skeleton
    )

st.divider()

st.caption(
    "Hand-Filter | Powered by OpenCV, MediaPipe and Streamlit"
)
