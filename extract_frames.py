import cv2
import os
import logging
from pathlib import Path

# --- Configuration ---
# Set to "." if script is inside the dataset folder, 
# or the relative path to the dataset folder.
INPUT_DATASET_DIR = "."  
OUTPUT_BASE_DIR = "processed_frames"
FRAME_INTERVAL = 3  # Save every 3rd frame (e.g., 30fps -> 10fps)
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class FrameExtractor:
    """
    Professional video-to-frame extraction tool for ML Pose Estimation datasets.
    """
    def __init__(self, input_dir, output_dir, interval=3):
        self.input_path = Path(input_dir).resolve()
        self.output_path = Path(output_dir).resolve()
        self.interval = interval
        
        # Ensure output base directory exists
        self.output_path.mkdir(parents=True, exist_ok=True)

    def extract_frames(self, video_path: Path, label: str, exercise_name: str):
        """
        Extracts frames from a single video file and saves them to an organized folder.
        """
        # Create output directory structure: processed_frames/exercise/label/video_name/
        video_stem = video_path.stem.replace(" ", "_")
        target_dir = self.output_path / exercise_name / label / video_stem
        target_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Could not open/corrupted video: {video_path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        logger.info(f"Processing: [{exercise_name}] {label} -> {video_path.name}")

        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Save frame based on interval
            if frame_count % self.interval == 0:
                frame_filename = f"frame_{saved_count:04d}.jpg"
                save_path = target_dir / frame_filename
                
                # Save as high-quality JPEG
                cv2.imwrite(str(save_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
                saved_count += 1

            frame_count += 1

        cap.release()
        logger.info(f"Done. Saved {saved_count} frames to: {target_dir.name}")

    def run(self):
        """
        Scans the input directory for exercise folders and their 'right/wrong' subfolders.
        """
        if not self.input_path.exists():
            logger.error(f"Input directory '{self.input_path}' not found!")
            return

        # Iterate through exercise folders (e.g., 'Bench Press', 'Squat')
        found_exercises = 0
        for exercise_folder in self.input_path.iterdir():
            # Safety checks: Must be a dir, not the output dir, not hidden
            if not exercise_folder.is_dir(): continue
            if exercise_folder.name == OUTPUT_BASE_DIR: continue
            if exercise_folder.name.startswith("."): continue

            exercise_name = exercise_folder.name
            
            # Check for 'right' and 'wrong' subdirectories
            for label in ["right", "wrong"]:
                label_dir = exercise_folder / label
                
                if not label_dir.exists():
                    continue

                found_exercises += 1
                # Process all supported video files
                for video_file in label_dir.iterdir():
                    if video_file.suffix.lower() in VIDEO_EXTENSIONS:
                        try:
                            self.extract_frames(video_file, label, exercise_name)
                        except Exception as e:
                            logger.error(f"Failed to process {video_file}: {str(e)}")

        if found_exercises == 0:
            logger.warning("No exercise folders found. Check your directory structure!")

if __name__ == "__main__":
    # Initialize and run
    extractor = FrameExtractor(INPUT_DATASET_DIR, OUTPUT_BASE_DIR, FRAME_INTERVAL)
    
    print("\n" + "="*60)
    print("GYM FORM AI: VIDEO TO FRAME EXTRACTION ENGINE")
    print("="*60)
    
    extractor.run()
    
    print("\n" + "="*60)
    print("PIPELINE STEP 1 COMPLETE")
    print(f"Results saved in: {OUTPUT_BASE_DIR}")
    print("="*60 + "\n")
