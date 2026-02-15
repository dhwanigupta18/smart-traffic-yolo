import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile
import time
import pandas as pd
import matplotlib.pyplot as plt
import csv
import os

st.set_page_config(
    page_title="Smart Traffic Monitoring System",
    page_icon="🚦",
    layout="wide"
)

# ---------------- HEADER ----------------
st.title("🚦 Smart Traffic Monitoring & Analytics System")
st.markdown(
    "Deep Learning-based Vehicle Detection using **YOLOv8**. "
    "Supports real-time inference, traffic density estimation, and analytics."
)

# ---------------- MODEL LOAD ----------------
model = YOLO("models/traffic_model.pt")

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙ Detection Controls")

mode = st.sidebar.selectbox(
    "Select Mode",
    ["Image Detection", "Video Detection", "Live Webcam"]
)

show_dashboard = st.sidebar.checkbox("📊 Show Analytics Dashboard")

# ---------------- CSV SETUP ----------------
LOG_FILE = "traffic_log.csv"

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "vehicle_count", "density"])

# ---------------- METRICS PANEL ----------------
col1, col2 = st.columns(2)

vehicle_metric = col1.empty()
density_metric = col2.empty()

# ---------------- IMAGE MODE ----------------
if mode == "Image Detection":

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)
        img_array = np.array(image)

        results = model(img_array)
        annotated = results[0].plot()

        density = len(results[0].boxes) if results[0].boxes else 0

        vehicle_metric.metric("Detected Vehicles", density)
        density_metric.metric("Traffic Density", density)

        st.image(annotated, use_container_width=True)

# ---------------- VIDEO MODE ----------------
elif mode == "Video Detection":

    uploaded_video = st.file_uploader("Upload Video", type=["mp4"])

    if uploaded_video:

        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)

        stframe = st.empty()

        line_y = 300
        vehicle_count = 0
        counted_ids = set()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(frame, persist=True)
            boxes = results[0].boxes
            annotated_frame = results[0].plot()

            density = len(boxes) if boxes else 0

            if boxes is not None and boxes.id is not None:
                for box, track_id in zip(boxes.xyxy, boxes.id):
                    x1, y1, x2, y2 = map(int, box)
                    track_id = int(track_id)

                    center_y = (y1 + y2) // 2

                    if center_y > line_y and track_id not in counted_ids:
                        vehicle_count += 1
                        counted_ids.add(track_id)

            # Draw overlays
            cv2.line(annotated_frame, (0, line_y), (800, line_y), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Count: {vehicle_count}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(annotated_frame, f"Density: {density}",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            vehicle_metric.metric("Total Vehicles Counted", vehicle_count)
            density_metric.metric("Live Traffic Density", density)

            # Log to CSV
            with open(LOG_FILE, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([time.time(), vehicle_count, density])

            stframe.image(annotated_frame, channels="BGR")

        cap.release()

# ---------------- WEBCAM MODE ----------------
elif mode == "Live Webcam":

    run = st.checkbox("Start Webcam")

    cap = cv2.VideoCapture(0)
    stframe = st.empty()

    line_y = 300
    vehicle_count = 0
    counted_ids = set()

    while run:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True)
        boxes = results[0].boxes
        annotated_frame = results[0].plot()

        density = len(boxes) if boxes else 0

        if boxes is not None and boxes.id is not None:
            for box, track_id in zip(boxes.xyxy, boxes.id):
                x1, y1, x2, y2 = map(int, box)
                track_id = int(track_id)

                center_y = (y1 + y2) // 2

                if center_y > line_y and track_id not in counted_ids:
                    vehicle_count += 1
                    counted_ids.add(track_id)

        cv2.line(annotated_frame, (0, line_y), (800, line_y), (0, 255, 0), 2)

        vehicle_metric.metric("Total Vehicles Counted", vehicle_count)
        density_metric.metric("Live Traffic Density", density)

        stframe.image(annotated_frame, channels="BGR")

    cap.release()

# ---------------- DASHBOARD ----------------
if show_dashboard:

    st.subheader("📊 Traffic Analytics Dashboard")

    df = pd.read_csv(LOG_FILE)

    fig, ax = plt.subplots()
    ax.plot(df["timestamp"], df["vehicle_count"])
    ax.set_xlabel("Time")
    ax.set_ylabel("Vehicle Count")

    st.pyplot(fig)
