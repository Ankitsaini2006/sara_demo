import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import time
import pandas as pd
from datetime import datetime

# Page Config
st.set_page_config(page_title="S.A.R.A | Debugging Owls", layout="wide")
st.title("🦉 S.A.R.A. — Real-time Person Detection")
st.markdown("Prototype for **Smart India Hackathon 2025** — Team Debugging Owls")

# Load TF Hub Model (cache for performance)
@st.cache_resource
def load_model():
    return hub.load("https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")

model = load_model()

# Sidebar Controls
st.sidebar.header("Configuration")
confidence_threshold = st.sidebar.slider("Confidence threshold", 0.1, 1.0, 0.5, 0.05)
use_heatmap = st.sidebar.checkbox("Enable Thermal Heatmap Overlay (Simulation)")
source_option = st.sidebar.radio("Select Input Source", ["Webcam", "Upload Video"])

# Prepare detection log
if 'detection_logs' not in st.session_state:
    st.session_state['detection_logs'] = []

FRAME_WINDOW = st.empty()
LOGS_WINDOW = st.sidebar.empty()
PAYLOAD_WINDOW = st.sidebar.empty()

def detect_and_draw(frame, conf_threshold=0.5):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_tensor = tf.convert_to_tensor([rgb], dtype=tf.uint8)
    detections = model(input_tensor)
    
    boxes = detections["detection_boxes"].numpy()[0]
    class_ids = detections["detection_classes"].numpy()[0].astype(int)
    scores = detections["detection_scores"].numpy()[0]
    
    h, w, _ = frame.shape
    found_person = False
    
    for i, score in enumerate(scores):
        if score >= conf_threshold and class_ids[i] == 1:  # 1 is person in COCO
            ymin, xmin, ymax, xmax = boxes[i]
            x1, y1, x2, y2 = int(xmin*w), int(ymin*h), int(xmax*w), int(ymax*h)
            color = (0, 255, 0)
            
            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"Person {score:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            found_person = True
            
            # Add to session logs
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state['detection_logs'].append({
                "time": timestamp,
                "class": "person",
                "confidence": round(float(score), 2),
                "bbox": [x1, y1, x2, y2]
            })
            
            # Draw simulated thermal heatmap if enabled
            if use_heatmap:
                overlay = frame.copy()
                center_x, center_y = (x1 + x2)//2, (y1 + y2)//2
                cv2.circle(overlay, (center_x, center_y), 60, (0,0,255), -1)
                frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
    
    return frame, found_person

def process_video_source(cap):
    frame_count = 0
    detect_count = 0
    while cap.isOpened() and frame_count < 300: # Capture max 300 frames for demo
        ret, frame = cap.read()
        if not ret:
            st.warning("Stream ended or frame not received")
            break
        
        out_frame, found = detect_and_draw(frame, confidence_threshold)
        if found:
            detect_count += 1
        
        FRAME_WINDOW.image(cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB))
        frame_count += 1
        time.sleep(0.03)
    
    cap.release()
    st.sidebar.success(f"Detection finished: {detect_count} persons found.")

# Main logic
if source_option == "Webcam":
    if st.sidebar.button("Start Webcam"):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Webcam not found or inaccessible")
        else:
            st.info("Webcam started. Processing frames...")
            process_video_source(cap)
else:
    video_file = st.sidebar.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
    if video_file is not None:
        video_bytes = np.frombuffer(video_file.read(), np.uint8)
        cap = cv2.VideoCapture(video_file.name)
        # Workaround: Save temp file for OpenCV if needed
        with open("temp_video.mp4", "wb") as f:
            f.write(video_file.getbuffer())
        cap = cv2.VideoCapture("temp_video.mp4")
        st.info("Processing uploaded video...")
        process_video_source(cap)

# Show Detection Logs table + Download button
if st.session_state['detection_logs']:
    df = pd.DataFrame(st.session_state['detection_logs'])
    LOGS_WINDOW.write("### Detection Logs")
    LOGS_WINDOW.dataframe(df)
    csv = df.to_csv(index=False).encode('utf-8')
    LOGS_WINDOW.download_button("Download Logs CSV", data=csv, file_name="detection_logs.csv", mime="text/csv")

# Show Rescue Alert payload for last detected person
if st.session_state['detection_logs']:
    last_detection = st.session_state['detection_logs'][-1]
    rescue_payload = {
        "team": "Debugging Owls",
        "mission": "Smart India Hackathon 2025 - S.A.R.A",
        "detected_time": last_detection['time'],
        "confidence": last_detection['confidence'],
        # "location": "TBD - Add GPS integration in future",
    }
    PAYLOAD_WINDOW.sidebar.markdown("### 🚨 Rescue Alert Payload")
    PAYLOAD_WINDOW.sidebar.json(rescue_payload)
