
import streamlit as st
import cv2
import os
import csv
import tempfile
import threading
import av
import numpy as np
import pandas as pd

from datetime import datetime
from PIL import Image
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Fire and Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

st.title("🔥 Real-Time Fire and Smoke Detection")

st.write(
    "AI-powered fire and smoke monitoring using "
    "YOLO11, OpenCV and Streamlit."
)


# =====================================================
# 2. PROJECT DIRECTORIES AND CSV CONFIGURATION
# =====================================================

os.makedirs("detected_images", exist_ok=True)
os.makedirs("output_videos", exist_ok=True)

LOG_FILE = "detection_log.csv"

CSV_COLUMNS = [
    "Date",
    "Time",
    "Class",
    "Confidence",
    "Image_Path",
    "Source"
]

# Locks for safe access from multiple processing threads
log_lock = threading.Lock()
model_lock = threading.Lock()


# =====================================================
# 3. CREATE OR UPDATE CSV FILE
# =====================================================

def initialize_log_file():

    with log_lock:

        if not os.path.exists(LOG_FILE):
            df = pd.DataFrame(columns=CSV_COLUMNS)
            df.to_csv(LOG_FILE, index=False)
            return

        try:
            df = pd.read_csv(LOG_FILE)

        except pd.errors.EmptyDataError:
            df = pd.DataFrame(columns=CSV_COLUMNS)

        # Add missing columns to old CSV files
        for column in CSV_COLUMNS:

            if column not in df.columns:

                if column == "Source":
                    df[column] = "Previous Detection"
                else:
                    df[column] = ""

        # Keep the expected column order
        df = df[CSV_COLUMNS]

        # Rewrite CSV with the updated structure
        df.to_csv(LOG_FILE, index=False)


initialize_log_file()


# =====================================================
# 4. LOAD TRAINED YOLO MODEL
# =====================================================

@st.cache_resource
def load_model():

    return YOLO("bestest.pt")


try:

    model = load_model()

except Exception as error:

    st.error(f"Unable to load YOLO model: {error}")
    st.stop()


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def get_detections(result, threshold):

    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:

        class_id = int(box.cls[0].item())

        class_name = str(model.names[class_id])

        confidence_score = float(box.conf[0].item())

        if (
            class_name.lower() in ["fire", "smoke"]
            and confidence_score >= threshold
        ):

            detections.append({

                "class": class_name,

                "confidence": confidence_score

            })

    return detections


def save_alert_image(frame):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    image_path = os.path.join(
        "detected_images",
        f"alert_{timestamp}.jpg"
    )

    cv2.imwrite(image_path, frame)

    return image_path


def save_detection_log(
    class_name,
    confidence_score,
    image_path,
    source
):

    now = datetime.now()

    with log_lock:

        with open(
            LOG_FILE,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([

                now.strftime("%Y-%m-%d"),

                now.strftime("%H:%M:%S"),

                class_name,

                round(confidence_score, 3),

                image_path,

                source

            ])


def save_detections(detections, frame, source):

    image_path = save_alert_image(frame)

    for detection in detections:

        save_detection_log(

            detection["class"],

            detection["confidence"],

            image_path,

            source

        )

    return image_path


def read_logs():

    with log_lock:

        try:

            df = pd.read_csv(LOG_FILE)

        except (pd.errors.EmptyDataError, FileNotFoundError):

            df = pd.DataFrame(columns=CSV_COLUMNS)

    # Protect against older or externally modified CSV files
    for column in CSV_COLUMNS:

        if column not in df.columns:

            if column == "Source":
                df[column] = "Previous Detection"
            else:
                df[column] = ""

    return df[CSV_COLUMNS]


def predict_frame(frame, threshold):

    # Protect model inference if multiple sources run together
    with model_lock:

        result = model.predict(
            source=frame,
            conf=threshold,
            imgsz=640,
            verbose=False
        )[0]

    return result


# =====================================================
# 6. SIDEBAR SETTINGS
# =====================================================

st.sidebar.title("🔥 Fire Monitoring")

st.sidebar.subheader("Detection Settings")

confidence = st.sidebar.slider(

    "Confidence Threshold",

    min_value=0.10,

    max_value=0.95,

    value=0.40,

    step=0.05

)

required_frames = st.sidebar.slider(

    "Consecutive Frames for Alert",

    min_value=1,

    max_value=15,

    value=5

)

st.sidebar.divider()

st.sidebar.info(
    "YOLO11 + OpenCV + Streamlit + WebRTC"
)


# =====================================================
# 7. DASHBOARD METRICS
# =====================================================

df = read_logs()

if not df.empty:

    total_detections = len(df)

    fire_count = (

        df["Class"]
        .astype(str)
        .str.lower() == "fire"

    ).sum()

    smoke_count = (

        df["Class"]
        .astype(str)
        .str.lower() == "smoke"

    ).sum()

else:

    total_detections = 0

    fire_count = 0

    smoke_count = 0


col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Detection Records",
    total_detections
)

col2.metric(
    "Fire Detections",
    int(fire_count)
)

col3.metric(
    "Smoke Detections",
    int(smoke_count)
)

st.divider()


# =====================================================
# 8. LIVE CAMERA PROCESSOR
# =====================================================

class FireSmokeProcessor(VideoProcessorBase):

    def __init__(self):

        self.consecutive_count = 0

        self.saved_this_event = False

        # Capture settings when the camera processor starts
        self.threshold = confidence

        self.frames_required = required_frames

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        result = predict_frame(
            img,
            self.threshold
        )

        detections = get_detections(
            result,
            self.threshold
        )

        annotated = result.plot()

        if detections:

            self.consecutive_count += 1

        else:

            self.consecutive_count = 0

            self.saved_this_event = False

        # Save one incident per continuous detection event
        if (

            self.consecutive_count >= self.frames_required

            and not self.saved_this_event

        ):

            save_detections(
                detections,
                annotated,
                "Live Camera"
            )

            self.saved_this_event = True

        if self.consecutive_count >= self.frames_required:

            cv2.putText(

                annotated,

                "FIRE / SMOKE ALERT!",

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                1,

                (0, 0, 255),

                3

            )

        return av.VideoFrame.from_ndarray(

            annotated,

            format="bgr24"

        )


# =====================================================
# 9. APPLICATION TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "🖼️ Image Detection",

    "🎥 Video Detection",

    "📊 Detection History",

    "🚨 Emergency Alerts",

    "📷 Live Camera"

])


# =====================================================
# 10. IMAGE DETECTION
# =====================================================

with tab1:

    st.subheader("Image-Based Fire and Smoke Detection")

    uploaded_image = st.file_uploader(

        "Upload an image",

        type=["jpg", "jpeg", "png"],

        key="image_upload"

    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")

        st.image(

            image,

            caption="Original Image",

            use_container_width=True

        )

        if st.button(

            "Detect Fire and Smoke",

            key="image_detect"

        ):

            image_array = np.array(image)

            image_bgr = cv2.cvtColor(

                image_array,

                cv2.COLOR_RGB2BGR

            )

            with st.spinner("Detecting fire and smoke..."):

                result = predict_frame(
                    image_bgr,
                    confidence
                )

                detections = get_detections(
                    result,
                    confidence
                )

                annotated = result.plot()

                annotated_rgb = cv2.cvtColor(

                    annotated,

                    cv2.COLOR_BGR2RGB

                )

            st.image(

                annotated_rgb,

                caption="Detection Result",

                use_container_width=True

            )

            if detections:

                save_detections(

                    detections,

                    annotated,

                    "Image"

                )

                st.error("🚨 FIRE / SMOKE DETECTED!")

                for detection in detections:

                    st.write(

                        f"{detection['class'].upper()} - "

                        f"Confidence: "

                        f"{detection['confidence']:.2%}"

                    )

                st.success("Detection records saved.")

            else:

                st.success("No fire or smoke detected.")


# =====================================================
# 11. VIDEO DETECTION
# =====================================================

with tab2:

    st.subheader("CCTV Video Detection")

    uploaded_video = st.file_uploader(

        "Upload CCTV video",

        type=["mp4", "avi", "mov"],

        key="video_upload"

    )

    if uploaded_video is not None:

        if st.button(

            "Start Video Detection",

            key="video_detect"

        ):

            suffix = (

                os.path.splitext(uploaded_video.name)[1]

                or ".mp4"

            )

            temp_video = tempfile.NamedTemporaryFile(

                delete=False,

                suffix=suffix

            )

            temp_video.write(
                uploaded_video.getvalue()
            )

            temp_video.close()

            cap = cv2.VideoCapture(temp_video.name)

            if not cap.isOpened():

                st.error("Unable to open the uploaded video.")

                cap.release()

                os.remove(temp_video.name)

            else:

                fps = cap.get(cv2.CAP_PROP_FPS)

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if fps <= 0:
                    fps = 25

                output_path = os.path.join(

                    "output_videos",

                    "processed_video.mp4"

                )

                writer = cv2.VideoWriter(

                    output_path,

                    cv2.VideoWriter_fourcc(*"mp4v"),

                    fps,

                    (width, height)

                )

                if not writer.isOpened():

                    st.error("Unable to create output video.")

                    cap.release()

                    os.remove(temp_video.name)

                else:

                    frame_count = 0

                    consecutive_count = 0

                    saved_this_event = False

                    progress = st.progress(0)

                    status = st.empty()

                    frame_placeholder = st.empty()

                    try:

                        while cap.isOpened():

                            ret, frame = cap.read()

                            if not ret:
                                break

                            result = predict_frame(
                                frame,
                                confidence
                            )

                            detections = get_detections(
                                result,
                                confidence
                            )

                            annotated = result.plot()

                            if detections:

                                consecutive_count += 1

                            else:

                                consecutive_count = 0

                                saved_this_event = False

                            if (

                                consecutive_count >= required_frames

                                and not saved_this_event

                            ):

                                save_detections(

                                    detections,

                                    annotated,

                                    "Uploaded Video"

                                )

                                saved_this_event = True

                            if consecutive_count >= required_frames:

                                cv2.putText(

                                    annotated,

                                    "FIRE / SMOKE ALERT!",

                                    (20, 40),

                                    cv2.FONT_HERSHEY_SIMPLEX,

                                    1,

                                    (0, 0, 255),

                                    3

                                )

                            writer.write(annotated)

                            frame_rgb = cv2.cvtColor(

                                annotated,

                                cv2.COLOR_BGR2RGB

                            )

                            frame_placeholder.image(

                                frame_rgb,

                                caption="Video Processing",

                                use_container_width=True

                            )

                            frame_count += 1

                            if total_frames > 0:

                                progress.progress(

                                    min(

                                        frame_count / total_frames,

                                        1.0

                                    )

                                )

                    except Exception as error:

                        st.error(
                            f"Video processing error: {error}"
                        )

                    finally:

                        cap.release()

                        writer.release()

                        if os.path.exists(temp_video.name):

                            os.remove(temp_video.name)

                    progress.progress(1.0)

                    status.success(
                        "Video processing completed."
                    )

                    if os.path.exists(output_path):

                        st.subheader("Processed Video")

                        st.video(output_path)

                        with open(output_path, "rb") as file:

                            st.download_button(

                                "Download Processed Video",

                                data=file.read(),

                                file_name="fire_smoke_output.mp4",

                                mime="video/mp4"

                            )


# =====================================================
# 12. DETECTION HISTORY
# =====================================================

with tab3:

    st.subheader("Detection History")

    if st.button("Refresh Detection History"):

        st.rerun()

    history_df = read_logs()

    if not history_df.empty:

        st.dataframe(

            history_df,

            use_container_width=True

        )

        st.download_button(

            "Download Detection Report",

            data=history_df.to_csv(index=False),

            file_name="detection_report.csv",

            mime="text/csv"

        )

        st.subheader("Fire vs Smoke Statistics")

        class_counts = (

            history_df["Class"]

            .astype(str)

            .str.lower()

            .value_counts()

        )

        st.bar_chart(class_counts)

    else:

        st.info("No detection records available yet.")


# =====================================================
# 13. EMERGENCY ALERTS
# =====================================================

with tab4:

    st.subheader("Emergency Monitoring")

    alert_df = read_logs()

    if not alert_df.empty:

        st.error(
            "⚠️ Fire or Smoke Detection Records Found!"
        )

        for index, row in alert_df.iloc[::-1].iterrows():

            source_value = row.get(
                "Source",
                "Previous Detection"
            )

            st.markdown(

                f"""
                **Incident {index + 1}**

                - Class: {row['Class']}
                - Date: {row['Date']}
                - Time: {row['Time']}
                - Confidence: {row['Confidence']}
                - Source: {source_value}
                """

            )

            image_path = str(row["Image_Path"])

            if os.path.exists(image_path):

                st.image(

                    image_path,

                    width=300

                )

            st.divider()

    else:

        st.success(
            "No fire or smoke incidents recorded."
        )


# =====================================================
# 14. LIVE WEBCAM DETECTION
# =====================================================

with tab5:

    st.subheader("📷 Live Fire and Smoke Detection")

    st.write(

        "Start your laptop webcam to detect fire and smoke "

        "in real time using your trained YOLO model."

    )

    st.warning(

        "Allow camera permission when your browser asks for it."

    )

    webrtc_streamer(

        key="fire-smoke-live-camera",

        video_processor_factory=FireSmokeProcessor,

        media_stream_constraints={

            "video": True,

            "audio": False

        },

        async_processing=True

    )

    st.info(

        "Detected incidents are saved automatically "

        "in detected_images and detection_log.csv."

    )


# =====================================================
# 15. FOOTER
# =====================================================

st.divider()

st.caption(

    "Fire and Smoke Detection System | "

    "Powered by YOLO11, OpenCV and Streamlit"

)

