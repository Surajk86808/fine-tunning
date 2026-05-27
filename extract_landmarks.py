import cv2
import mediapipe as mp
import json
import os
import logging
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
INPUT_FRAMES_DIR = "processed_frames"
OUTPUT_LANDMARKS_DIR = "pose_landmarks"
OUTPUT_VIS_DIR = "pose_visualizations"
ENABLE_VISUALIZATION = True  # Set to False to speed up processing

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class PoseLandmarkExtractor:
    def __init__(self, input_dir, output_dir, vis_dir):
        self.input_path = Path(input_dir).resolve()
        self.output_path = Path(output_dir).resolve()
        self.vis_path = Path(vis_dir).resolve()
        
        # Initialize MediaPipe Pose model
        # static_image_mode=True is more accurate for individual frames
        self.pose = mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,  # 0: Lite, 1: Full, 2: Heavy (Best for accuracy)
            enable_segmentation=False,
            min_detection_confidence=0.5
        )

    def process_frame(self, frame_path: Path, target_json_path: Path, target_vis_path: Path):
        """
        Runs MediaPipe inference on a single frame and saves results.
        """
        image = cv2.imread(str(frame_path))
        if image is None:
            logger.error(f"Could not read image: {frame_path}")
            return

        # Convert to RGB as required by MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            logger.debug(f"No landmarks detected for: {frame_path.name}")
            return

        # 1. Prepare Data Dictionary
        landmarks_data = {}
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            name = mp_pose.PoseLandmark(idx).name
            landmarks_data[name] = {
                "x": float(landmark.x),
                "y": float(landmark.y),
                "z": float(landmark.z),
                "visibility": float(landmark.visibility)
            }

        output_payload = {
            "frame": frame_path.name,
            "exercise_metadata": {
                "width": image.shape[1],
                "height": image.shape[0]
            },
            "landmarks": landmarks_data
        }

        # 2. Save JSON
        target_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_json_path, 'w') as f:
            json.dump(output_payload, f, indent=4)

        # 3. Optional Visualization
        if ENABLE_VISUALIZATION:
            target_vis_path.parent.mkdir(parents=True, exist_ok=True)
            annotated_image = image.copy()
            mp_drawing.draw_landmarks(
                annotated_image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )
            cv2.imwrite(str(target_vis_path), annotated_image)

    def run(self):
        """
        Walks through the processed_frames folder and extracts landmarks.
        """
        if not self.input_path.exists():
            logger.error(f"Input directory '{self.input_path}' not found!")
            return

        # Get all image files in hierarchy
        image_files = list(self.input_path.rglob("*.jpg"))
        if not image_files:
            logger.warning("No JPEG frames found in input directory.")
            return

        logger.info(f"Found {len(image_files)} frames to process.")

        for frame_file in tqdm(image_files, desc="Extracting Landmarks"):
            try:
                # Mirror the directory structure
                relative_path = frame_file.relative_to(self.input_path)
                
                # Path for JSON: pose_landmarks/Exercise/Label/Video/frame.json
                target_json = self.output_path / relative_path.with_suffix(".json")
                
                # Path for VIS: pose_visualizations/Exercise/Label/Video/frame.jpg
                target_vis = self.vis_path / relative_path
                
                self.process_frame(frame_file, target_json, target_vis)
                
            except Exception as e:
                logger.error(f"Failed to process {frame_file}: {str(e)}")

    def __del__(self):
        # Cleanup
        if hasattr(self, 'pose'):
            self.pose.close()

if __name__ == "__main__":
    extractor = PoseLandmarkExtractor(INPUT_FRAMES_DIR, OUTPUT_LANDMARKS_DIR, OUTPUT_VIS_DIR)
    
    print("\n" + "="*60)
    print("GYM FORM AI: POSE LANDMARK EXTRACTION ENGINE")
    print("="*60)
    
    extractor.run()
    
    print("\n" + "="*60)
    print("PIPELINE STEP 2 COMPLETE")
    print(f"JSON Data: {OUTPUT_LANDMARKS_DIR}")
    print(f"Visualizations: {OUTPUT_VIS_DIR}")
    print("="*60 + "\n")
