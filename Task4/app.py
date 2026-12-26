import os
import tempfile
from functools import partial
from pathlib import Path

import av
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from ultralytics import YOLO

from vision import DEFAULT_MODEL, ObjectDetector, resize_frame


class LiveTrackingProcessor(VideoProcessorBase):
    def __init__(self, model, confidence: float) -> None:
        self.detector = ObjectDetector(confidence=confidence, model=model)

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        annotated, _, _ = self.detector.process_frame(image)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


st.set_page_config(
    page_title="Object Tracking Studio",
    page_icon="🎯",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(ellipse at 50% 10%, #e9f4ee 0, #f6f8f7 47%);
        color: #24372e;
      }
      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stMainBlockContainer"] { max-width: 1120px; padding-top: 1.8rem; }
      .brand { color: #357755; font-size: 1rem; font-weight: 700; }
      .eyebrow {
        margin-top: 2.8rem;
        color: #63816e;
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-align: center;
      }
      .hero-title {
        margin: .65rem 0 .5rem;
        color: #23342d;
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 750;
        letter-spacing: -.055em;
        line-height: 1.12;
        text-align: center;
      }
      .hero-title span { color: #4c9668; }
      .hero-copy {
        max-width: 43rem;
        margin: 0 auto 1.6rem;
        color: #7a8780;
        font-size: .93rem;
        line-height: 1.65;
        text-align: center;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e5ece7;
        border-radius: 16px;
        background: rgba(255, 255, 255, .88);
      }
      div.stButton > button[kind="primary"] {
        border: 0;
        border-radius: 9px;
        background: #438357;
        font-weight: 700;
      }
      div.stButton > button[kind="primary"]:hover { background: #36754a; }
      .footer-note { padding-top: 1rem; color: #98a49c; font-size: .75rem; text-align: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="brand">🎯 Object Tracking Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">SEE EVERY FRAME MORE CLEARLY</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Detect it. <span>Track it.</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-copy">Run YOLO11 object detection with ByteTrack IDs on a live '
    "webcam or an uploaded video. Processing stays on this machine.</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Detection settings")
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.35,
        step=0.05,
    )
    st.caption("YOLO11 nano · COCO classes · ByteTrack")
    st.caption("The pretrained weights download on first use. Video frames are not uploaded.")

if "yolo_model" not in st.session_state:
    if st.button("Load YOLO11 model", type="primary"):
        try:
            with st.spinner("Loading pretrained YOLO11 nano weights..."):
                st.session_state.yolo_model = YOLO(DEFAULT_MODEL)
        except (ConnectionError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not load the detection model: {error}")
        else:
            st.success("YOLO11 nano is ready.")

model = st.session_state.get("yolo_model")
if model is None:
    st.info("Load the pretrained model to start webcam or video detection.")
else:
    live_tab, file_tab = st.tabs(["Live webcam", "Video file"])

    with live_tab:
        st.write("Allow camera access in your browser, then start the stream.")
        processor_factory = partial(
            LiveTrackingProcessor,
            model=model,
            confidence=confidence,
        )
        webrtc_streamer(
            key="object-tracking-webcam",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=processor_factory,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480},
                    "frameRate": {"ideal": 15},
                },
                "audio": False,
            },
            rtc_configuration={"iceServers": []},
            async_processing=True,
        )

    with file_tab:
        video_file = st.file_uploader(
            "Choose a video",
            type=["mp4", "mov", "avi", "mkv"],
            help="The video is processed locally, frame by frame.",
        )
        controls = st.columns(2)
        with controls[0]:
            frame_stride = st.select_slider(
                "Analyze every Nth frame",
                options=[1, 2, 3, 4],
                value=1,
                help="Skipping frames makes processing faster.",
            )
        with controls[1]:
            max_frames = st.slider(
                "Maximum frames",
                min_value=30,
                max_value=600,
                value=180,
                step=30,
            )

        if st.button(
            "Process video",
            type="primary",
            use_container_width=True,
            disabled=video_file is None,
        ):
            suffix = Path(video_file.name).suffix.lower() or ".mp4"
            video_path = ""
            capture = None
            try:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                    temporary_file.write(video_file.getvalue())
                    video_path = temporary_file.name

                capture = cv2.VideoCapture(video_path)
                if not capture.isOpened():
                    raise ValueError("OpenCV could not open this video file.")

                detector = ObjectDetector(confidence=confidence, model=model)
                frame_view = st.empty()
                progress = st.progress(0.0)
                total_read = 0
                processed = 0
                total_detections = 0
                tracked_ids = set()

                with st.spinner("Detecting and tracking objects..."):
                    while processed < max_frames:
                        success, frame = capture.read()
                        if not success:
                            break
                        total_read += 1
                        if total_read % frame_stride:
                            continue

                        frame = resize_frame(frame)
                        annotated, detection_count, ids = detector.process_frame(frame)
                        total_detections += detection_count
                        tracked_ids.update(ids)
                        frame_view.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            channels="RGB",
                            use_container_width=True,
                        )
                        processed += 1
                        progress.progress(min(1.0, processed / max_frames))

                progress.progress(1.0)
                if processed:
                    summary = st.columns(3)
                    summary[0].metric("Frames analyzed", processed)
                    summary[1].metric("Detections", total_detections)
                    summary[2].metric("Unique track IDs", len(tracked_ids))
                else:
                    st.warning("No readable video frames were found.")
            except (OSError, RuntimeError, ValueError, cv2.error) as error:
                st.error(f"Video processing failed: {error}")
            finally:
                if capture is not None:
                    capture.release()
                if video_path:
                    os.unlink(video_path)

st.markdown(
    '<div class="footer-note">YOLO detections are labeled with class names, confidence, '
    "and ByteTrack IDs when available.</div>",
    unsafe_allow_html=True,
)
