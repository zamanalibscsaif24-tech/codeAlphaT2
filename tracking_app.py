import streamlit as st
import cv2
import tempfile
import numpy as np
import torch
from ultralytics import YOLO
import os # Import os for file operations
from collections import Counter
import time

# Set page configuration
st.set_page_config(page_title="YOLOv8 Object Tracking", layout="wide")

@st.cache_resource
def load_model(model_path):
    """Loads the YOLO model and caches it."""
    return YOLO(model_path)

def main():
    st.title("Real-Time Object Detection & Tracking")
    st.markdown("This application uses **YOLOv8** with **BoT-SORT** for real-time tracking.")

    # --- Sidebar Configuration ---
    st.sidebar.title("Settings")
    
    # Scan for local models to allow loading exported ONNX files
    default_models = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
    local_files = [f for f in os.listdir('.') if f.endswith('.pt') or f.endswith('.onnx')]
    model_options = sorted(list(set(default_models + local_files)))
    model_type = st.sidebar.selectbox("Select Model", model_options)

    conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.45)
    iou_threshold = st.sidebar.slider("IOU Threshold", 0.0, 1.0, 0.5)
    
    # Optimization Settings
    st.sidebar.subheader("Optimization Settings")
    input_size = st.sidebar.selectbox("Inference Size (px)", [320, 480, 640], index=0)

    # Export feature for CPU performance boost
    if st.sidebar.button("Export to ONNX (CPU Boost)"):
        try:
            with st.spinner(f"Exporting {model_type} to ONNX format..."):
                export_model = YOLO(model_type)
                onnx_path = export_model.export(format='onnx', imgsz=input_size)
                st.sidebar.success(f"Export Successful: {onnx_path}")
                st.sidebar.info("You can now select the .onnx file from the model dropdown.")
        except Exception as e:
            st.sidebar.error(f"Export failed: {e}")
    
    # Check for CUDA availability to prevent crashes on non-GPU systems
    cuda_is_available = torch.cuda.is_available()
    use_gpu = st.sidebar.checkbox("Use GPU (if available)", value=cuda_is_available, disabled=not cuda_is_available)
    if not cuda_is_available:
        st.sidebar.caption("CUDA GPU not detected. Running on CPU mode.")
    
    # Tracker selection (BoT-SORT is generally more accurate, ByteTrack is faster)
    tracker_type = st.sidebar.selectbox("Select Tracker", ["botsort.yaml", "bytetrack.yaml"])
    
    source_radio = st.sidebar.radio("Select Source", ["Webcam", "Upload Video"])
    
    # State management for the tracking loop
    if "tracking_active" not in st.session_state:
        st.session_state.tracking_active = False
    if "uploaded_video_path" not in st.session_state: # To store the path of the uploaded video
        st.session_state.uploaded_video_path = None
    if "temp_file_obj" not in st.session_state: # To keep track of the tempfile object for proper cleanup
        st.session_state.temp_file_obj = None

    col1, col2 = st.sidebar.columns(2)
    if col1.button("Start Tracking"):
        st.session_state.tracking_active = True
        st.sidebar.success("Attempting to start tracking...")
    if col2.button("Stop"):
        st.session_state.tracking_active = False

    # Load the chosen model
    try:
        model = load_model(model_type)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return

    # --- Video Source Logic ---
    current_video_source = None
    if source_radio == "Webcam":
        current_video_source = 0
        # Clear any previous uploaded video state if switching to webcam
        if st.session_state.temp_file_obj:
            try:
                st.session_state.temp_file_obj.close()
                if os.path.exists(st.session_state.temp_file_obj.name):
                    os.unlink(st.session_state.temp_file_obj.name)
            except PermissionError:
                pass
            st.session_state.temp_file_obj = None
            st.session_state.uploaded_video_path = None
    else: # Upload Video
        # Use a key for the uploader to help Streamlit manage its state
        uploaded_file = st.sidebar.file_uploader("Step 1: Upload a video", type=["mp4", "mov", "avi"], key="video_uploader")
        
        if uploaded_file is not None:
            # Check if a new file was uploaded or if it's the same as before
            # This prevents re-saving the same file on every rerun if it's already processed
            if st.session_state.uploaded_video_path is None or uploaded_file.name != os.path.basename(st.session_state.uploaded_video_path):
                # Clean up previous temp file if a new one is uploaded
                if st.session_state.temp_file_obj:
                    try:
                        st.session_state.temp_file_obj.close()
                        if os.path.exists(st.session_state.temp_file_obj.name):
                            os.unlink(st.session_state.temp_file_obj.name)
                    except PermissionError:
                        pass
                
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_file.read())
                tfile.close() # Release handle immediately so OpenCV can use it safely
                st.session_state.uploaded_video_path = tfile.name
                st.session_state.temp_file_obj = tfile # Store the tempfile object for proper closing
                st.sidebar.success(f"Video '{uploaded_file.name}' uploaded successfully!")
            
            current_video_source = st.session_state.uploaded_video_path
        elif st.session_state.uploaded_video_path: # If a file was previously uploaded and stored in session state
            current_video_source = st.session_state.uploaded_video_path
        elif not st.session_state.tracking_active: # Only show info if not actively tracking
            st.info("Please upload a video file in the sidebar to begin.")

    # --- Tracking Loop ---
    if st.session_state.tracking_active:
        if current_video_source is None:
            st.error("No video source selected or uploaded. Please select 'Webcam' or upload a video.")
            st.session_state.tracking_active = False # Stop tracking if no source
            return

        cap = cv2.VideoCapture(current_video_source)
        
        if not cap.isOpened():
            st.error(f"Could not open video source: {current_video_source}. Please check the file path or webcam connection.")
            st.session_state.tracking_active = False # Stop tracking if source cannot be opened
            return
        
        # Placeholder for the video frame in Streamlit
        frame_placeholder = st.empty()

        # Sidebar placeholder for real-time FPS
        fps_placeholder = st.sidebar.empty()

        # To store unique objects found: {track_id: class_name}
        tracked_objects = {}

        device = "0" if use_gpu and cuda_is_available else "cpu"

        while cap.isOpened():
            if not st.session_state.tracking_active:
                break

            start_time = time.time()
            success, frame = cap.read()
            if not success:
                st.info("Video playback finished or source disconnected.")
                break

            # Run YOLOv8 Tracking with persist=True to keep IDs across frames
            results = model.track(
                source=frame, 
                conf=conf_threshold, 
                iou=iou_threshold, 
                persist=True, 
                tracker=tracker_type, 
                verbose=False,
                imgsz=input_size,
                device=device,
                half=(device == "0") # Use half-precision if on GPU
            )

            # Extract tracking IDs and class names to build the video description
            if results[0].boxes.id is not None:
                ids = results[0].boxes.id.int().cpu().tolist()
                clss = results[0].boxes.cls.int().cpu().tolist()
                names = model.names
                for obj_id, cls_idx in zip(ids, clss):
                    if obj_id not in tracked_objects:
                        tracked_objects[obj_id] = names[cls_idx]

            # Plot detections (this handles both tracked and untracked objects)
            annotated_frame = results[0].plot()

            # Convert BGR (OpenCV) to RGB (Streamlit)
            annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(annotated_frame_rgb, channels="RGB", use_container_width=True)
            
            # Calculate and display FPS
            end_time = time.time()
            fps = 1 / (end_time - start_time)
            fps_placeholder.metric("Current FPS", f"{fps:.2f}")

        cap.release()
        st.session_state.tracking_active = False
        
        # Clean up temp file after tracking finishes
        if st.session_state.temp_file_obj:
            try:
                st.session_state.temp_file_obj.close()
                if os.path.exists(st.session_state.temp_file_obj.name):
                    os.unlink(st.session_state.temp_file_obj.name)
            except PermissionError:
                pass
            st.session_state.temp_file_obj = None
            st.session_state.uploaded_video_path = None
        
        # --- Generate and display video description ---
        st.subheader("🎥 Video Analysis Summary")
        if tracked_objects:
            counts = Counter(tracked_objects.values())
            # Create a readable list: "3 persons, 1 car, and 2 dogs"
            items = [f"{count} {name}{'s' if count > 1 else ''}" for name, count in counts.items()]
            if len(items) > 1:
                summary_list = ", ".join(items[:-1]) + " and " + items[-1]
            else:
                summary_list = items[0]
            
            st.info(f"**Description:** Throughout this video, I tracked a total of **{summary_list}**.")
        else:
            st.warning("No unique objects were consistently tracked to provide a detailed description.")

        st.success("Tracking session finished.")
        st.balloons()

if __name__ == "__main__":
    main()