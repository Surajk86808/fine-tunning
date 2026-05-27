import json
import os
import numpy as np
import logging
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
INPUT_LANDMARKS_DIR = "pose_landmarks"
OUTPUT_FEATURES_DIR = "biomechanics_features"
VISIBILITY_THRESHOLD = 0.5  # Ignore landmarks below this confidence

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class BiomechanicsEngine:
    """
    Engine to convert 3D pose landmarks into biomechanical features like joint angles,
    velocity, and stability metrics.
    """
    def __init__(self, input_dir, output_dir):
        self.input_path = Path(input_dir).resolve()
        self.output_path = Path(output_dir).resolve()
        self.output_path.mkdir(parents=True, exist_ok=True)

    def calculate_angle(self, a, b, c):
        """
        Calculates the angle (in degrees) at vertex 'b' given points a, b, and c.
        Points are expected as [x, y, z].
        """
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)

        # Create vectors
        ba = a - b
        bc = c - b

        # Calculate cosine using dot product formula: a.b = |a||b|cos(theta)
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)

    def get_landmark_coords(self, landmarks, name):
        """Extracts [x, y, z] if visibility is high enough."""
        lm = landmarks.get(name)
        if lm and lm.get('visibility', 0) > VISIBILITY_THRESHOLD:
            return [lm['x'], lm['y'], lm['z']]
        return None

    def process_video_sequence(self, video_dir: Path):
        """
        Processes all frame JSONs in a video folder to calculate static and temporal features.
        """
        # Get sorted list of frame JSONs
        json_files = sorted(list(video_dir.glob("*.json")))
        if not json_files:
            return

        video_features = []
        prev_angles = None

        for json_file in json_files:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            landmarks = data.get('landmarks', {})
            angles = {}
            
            # --- Define Joint Triples ---
            joints_to_calc = {
                "left_elbow": ["LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"],
                "right_elbow": ["RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"],
                "left_shoulder": ["LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"],
                "right_shoulder": ["RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"],
                "left_knee": ["LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"],
                "right_knee": ["RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"],
                "left_hip": ["LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"],
                "right_hip": ["RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"]
            }

            for angle_name, joint_names in joints_to_calc.items():
                p1 = self.get_landmark_coords(landmarks, joint_names[0])
                p2 = self.get_landmark_coords(landmarks, joint_names[1])
                p3 = self.get_landmark_coords(landmarks, joint_names[2])
                
                if p1 and p2 and p3:
                    angles[angle_name] = round(self.calculate_angle(p1, p2, p3), 2)

            # --- Special Feature: Spine Angle (Torso Tilt) ---
            # Angle between Mid-Shoulder, Mid-Hip, and Vertical Axis
            ls = self.get_landmark_coords(landmarks, "LEFT_SHOULDER")
            rs = self.get_landmark_coords(landmarks, "RIGHT_SHOULDER")
            lh = self.get_landmark_coords(landmarks, "LEFT_HIP")
            rh = self.get_landmark_coords(landmarks, "RIGHT_HIP")
            
            if ls and rs and lh and rh:
                mid_shoulder = np.mean([ls, rs], axis=0)
                mid_hip = np.mean([lh, rh], axis=0)
                # Compare to a vertical vector [0, 1, 0] relative to mid_hip
                vertical_point = mid_hip + [0, -1, 0] # Upwards in MediaPipe Y
                angles["spine_tilt"] = round(self.calculate_angle(mid_shoulder, mid_hip, vertical_point), 2)

            # --- Temporal Features (Velocity) ---
            velocities = {}
            if prev_angles:
                for angle_name, current_val in angles.items():
                    if angle_name in prev_angles:
                        # Angle change per frame (approximate velocity)
                        velocities[f"{angle_name}_velocity"] = round(current_val - prev_angles[angle_name], 2)
            
            # --- Stability Metrics (e.g., Torso Sway) ---
            stability = {}
            if "spine_tilt" in angles:
                stability["torso_sway"] = angles["spine_tilt"] # To be analyzed across sequence later

            # --- Construct Output ---
            feature_payload = {
                "frame": data.get("frame"),
                "angles": angles,
                "velocities": velocities,
                "stability_metrics": stability
            }
            
            video_features.append(feature_payload)
            prev_angles = angles

            # Save individual frame features
            relative_path = json_file.relative_to(self.input_path)
            target_path = self.output_path / relative_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(target_path, 'w') as f:
                json.dump(feature_payload, f, indent=4)

    def run(self):
        """
        Traverses the landmark directory structure and processes each video folder.
        """
        # Find all folders that contain JSON files (the video level)
        video_dirs = set()
        for json_file in self.input_path.rglob("*.json"):
            video_dirs.add(json_file.parent)
        
        logger.info(f"Found {len(video_dirs)} video sequences to analyze.")
        
        for video_dir in tqdm(list(video_dirs), desc="Analyzing Biomechanics"):
            try:
                self.process_video_sequence(video_dir)
            except Exception as e:
                logger.error(f"Error processing sequence {video_dir}: {str(e)}")

if __name__ == "__main__":
    engine = BiomechanicsEngine(INPUT_LANDMARKS_DIR, OUTPUT_FEATURES_DIR)
    
    print("\n" + "="*60)
    print("GYM FORM AI: BIOMECHANICS & FEATURE ENGINEERING")
    print("="*60)
    
    engine.run()
    
    print("\n" + "="*60)
    print("PIPELINE STEP 3 COMPLETE")
    print(f"Features saved in: {OUTPUT_FEATURES_DIR}")
    print("="*60 + "\n")
