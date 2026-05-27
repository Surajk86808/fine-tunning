import cv2
import mediapipe as mp
import numpy as np
import xgboost as xgb
import pickle
import json
import time
import logging
from pathlib import Path

# --- Configuration ---
MODEL_PATH = "models/xgboost_form_model.json"
SCALER_PATH = "models/scaler.pkl"
FEATURES_PATH = "models/feature_names.pkl"

# LLM Simulation/Integration Placeholder
# In a real app, you'd use: google.generativeai or openai
USE_LLM = True 

# Setup Logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

class AICoach:
    def __init__(self):
        # 1. Load ML Artifacts
        self.model = xgb.XGBClassifier()
        self.model.load_model(MODEL_PATH)
        
        with open(SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)
            
        with open(FEATURES_PATH, "rb") as f:
            self.feature_names = pickle.load(f)

        # 2. Initialize MediaPipe
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)
        self.mp_drawing = mp.solutions.drawing_utils

        # 3. State Management
        self.last_feedback_time = 0
        self.feedback_cooldown = 3.0  # Seconds between LLM coaching tips
        self.current_feedback = "Welcome! Start your exercise."

    def calculate_angle(self, a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        ba, bc = a - b, c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

    def get_llm_feedback(self, exercise_name, angles, probabilities):
        """
        Simulates an LLM call. In production, you'd send this data to Gemini API.
        """
        # Logic to determine the 'why' based on angle thresholds
        if angles.get('spine_tilt', 0) > 20:
            return "Keep your core tight! You are leaning back too far."
        if angles.get('left_elbow', 0) < 40 or angles.get('right_elbow', 0) < 40:
            return "Great depth! Keep the movement controlled."
        return "Watch your tempo. Don't use momentum to swing the weights."

    def process_live(self, source=0):
        cap = cv2.VideoCapture(source)
        
        print("\n" + "="*50)
        print("GYM FORM AI: REAL-TIME COACHING ACTIVE")
        print("Press 'q' to quit")
        print("="*50 + "\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            # Flip for mirror effect, convert to RGB
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)

            status_color = (0, 255, 0) # Green for Right
            label = "STANDBY"

            if results.pose_landmarks:
                # 1. Draw Skeleton
                self.mp_drawing.draw_landmarks(frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)

                # 2. Extract Biomechanics (Simplified for real-time)
                lms = results.pose_landmarks.landmark
                
                # Helper to get [x,y,z]
                def get_pt(idx): return [lms[idx].x, lms[idx].y, lms[idx].z]
                
                # Calculate basic angles
                angles = {
                    "left_elbow": self.calculate_angle(get_pt(11), get_pt(13), get_pt(15)),
                    "right_elbow": self.calculate_angle(get_pt(12), get_pt(14), get_pt(16)),
                    "left_shoulder": self.calculate_angle(get_pt(23), get_pt(11), get_pt(13)),
                    "right_shoulder": self.calculate_angle(get_pt(24), get_pt(12), get_pt(14)),
                    "spine_tilt": self.calculate_angle(
                        np.mean([get_pt(11), get_pt(12)], axis=0), 
                        np.mean([get_pt(23), get_pt(24)], axis=0), 
                        np.mean([get_pt(23), get_pt(24)], axis=0) + [0, -1, 0]
                    )
                }

                # 3. ML Inference
                # Map angles to feature list (ensuring correct order)
                feature_vector = [angles.get(feat, 0.0) if "velocity" not in feat else 0.0 for feat in self.feature_names]
                X = self.scaler.transform([feature_vector])
                
                pred = self.model.predict(X)[0]
                prob = self.model.predict_proba(X)[0][pred]

                # 4. Coaching Logic
                if pred == 1:
                    label = "FORM: GOOD"
                    status_color = (0, 255, 0)
                else:
                    label = "FORM: WATCH OUT!"
                    status_color = (0, 0, 255) # Red for Wrong
                    
                    # Call LLM if cooldown is over
                    if time.time() - self.last_feedback_time > self.feedback_cooldown:
                        self.current_feedback = self.get_llm_feedback("Exercise", angles, prob)
                        self.last_feedback_time = time.time()

                # 5. UI Overlay
                cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
                cv2.putText(frame, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
                cv2.putText(frame, f"Conf: {prob:.2f}", (w-200, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Draw Coach Feedback Box
                cv2.rectangle(frame, (0, h-60), (w, h), (50, 50, 50), -1)
                cv2.putText(frame, f"COACH: {self.current_feedback}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow('Gym AI Coach - Real Time', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        coach = AICoach()
        # Change to a video path like 'test.mp4' or 0 for webcam
        coach.process_live(source=0) 
    except Exception as e:
        logger.error(f"System Error: {e}")
