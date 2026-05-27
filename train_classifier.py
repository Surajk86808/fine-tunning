import json
import os
import logging
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import xgboost as xgb

# --- Configuration ---
INPUT_FEATURES_DIR = "biomechanics_features"
OUTPUT_MODEL_DIR = "models"
OUTPUT_REPORTS_DIR = "reports"

# Ensure output directories exist
Path(OUTPUT_MODEL_DIR).mkdir(parents=True, exist_ok=True)
Path(OUTPUT_REPORTS_DIR).mkdir(parents=True, exist_ok=True)

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class FormClassifierPipeline:
    def __init__(self, input_dir):
        self.input_path = Path(input_dir).resolve()
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []

    def load_dataset(self):
        """
        Parses all JSON files and creates a structured DataFrame.
        """
        data = []
        labels = []
        
        if not self.input_path.exists():
            logger.error(f"Input directory '{self.input_path}' not found!")
            return None, None

        logger.info("Parsing biomechanics features...")
        json_files = list(self.input_path.rglob("*.json"))
        
        for json_file in tqdm(json_files, desc="Loading data"):
            # Determine label from path
            if "right" in json_file.parts:
                label = 1
            elif "wrong" in json_file.parts:
                label = 0
            else:
                continue

            with open(json_file, 'r') as f:
                try:
                    frame_data = json.load(f)
                except json.JSONDecodeError:
                    continue

            # Flatten features into a single dictionary
            row = {}
            row.update(frame_data.get("angles", {}))
            row.update(frame_data.get("velocities", {}))
            row.update(frame_data.get("stability_metrics", {}))
            
            # Require at least some features to be present
            if row:
                data.append(row)
                labels.append(label)

        df = pd.DataFrame(data)
        y = np.array(labels)
        
        logger.info(f"Loaded {len(df)} samples. Features: {len(df.columns)}")
        return df, y

    def preprocess_data(self, df):
        """
        Handles missing values and scales features.
        """
        logger.info("Preprocessing data...")
        
        # 1. Handle Missing Values
        # XGBoost handles NaNs natively, but scaling requires them filled or ignored.
        # We fill NaNs with the column mean (or 0 for velocities) for standard ML pipeline compatibility.
        for col in df.columns:
            if "velocity" in col:
                df[col] = df[col].fillna(0.0)
            else:
                df[col] = df[col].fillna(df[col].mean())
                
        # Fill any remaining NaNs (e.g. column was entirely NaN)
        df = df.fillna(0.0)

        self.feature_names = list(df.columns)
        X = df.values
        return X

    def train_and_evaluate(self):
        """
        Full ML Pipeline: Load, Preprocess, Train, Evaluate, Save.
        """
        df, y = self.load_dataset()
        if df is None or len(df) == 0:
            logger.error("No data loaded. Aborting.")
            return

        X = self.preprocess_data(df)

        # 1. Split Data (Train: 80%, Test: 20%)
        # Note: In a real temporal sequence, you should split by video, not by frame, 
        # to prevent data leakage. For simplicity here, we do a random split.
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # 2. Scale Features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # 3. Initialize & Train XGBoost
        logger.info("Training XGBoost Classifier...")
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='binary:logistic',
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        self.model.fit(X_train_scaled, y_train)

        # 4. Predict & Evaluate
        y_pred = self.model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        logger.info(f"\n--- Model Evaluation ---")
        logger.info(f"Accuracy:  {acc:.4f}")
        logger.info(f"Precision: {prec:.4f}")
        logger.info(f"Recall:    {rec:.4f}")
        logger.info(f"F1 Score:  {f1:.4f}")
        logger.info(f"\nConfusion Matrix:\n{cm}")
        logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

        # 5. Save Artifacts
        model_path = Path(OUTPUT_MODEL_DIR) / "xgboost_form_model.json"
        self.model.save_model(model_path)
        
        scaler_path = Path(OUTPUT_MODEL_DIR) / "scaler.pkl"
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)
            
        feature_names_path = Path(OUTPUT_MODEL_DIR) / "feature_names.pkl"
        with open(feature_names_path, "wb") as f:
            pickle.dump(self.feature_names, f)

        logger.info(f"Saved model to {model_path}")
        logger.info(f"Saved scaler to {scaler_path}")

        # 6. Feature Importance Visualization
        self.plot_feature_importance()

    def plot_feature_importance(self):
        logger.info("Generating Feature Importance plot...")
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 6))
        plt.title("XGBoost Feature Importances for Form Analysis")
        # Show top 15 features
        top_n = min(15, len(self.feature_names))
        plt.bar(range(top_n), importances[indices][:top_n], align="center")
        plt.xticks(range(top_n), [self.feature_names[i] for i in indices][:top_n], rotation=45, ha='right')
        plt.tight_layout()
        
        plot_path = Path(OUTPUT_REPORTS_DIR) / "feature_importance.png"
        plt.savefig(plot_path)
        logger.info(f"Saved feature importance plot to {plot_path}")

def run_inference_example():
    """
    Demonstrates how to load the model and predict on a new single frame's features.
    """
    logger.info("--- Running Inference Example ---")
    try:
        # Load artifacts
        model = xgb.XGBClassifier()
        model.load_model(Path(OUTPUT_MODEL_DIR) / "xgboost_form_model.json")
        
        with open(Path(OUTPUT_MODEL_DIR) / "scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
            
        with open(Path(OUTPUT_MODEL_DIR) / "feature_names.pkl", "rb") as f:
            feature_names = pickle.load(f)
            
        # Create a dummy payload (e.g., simulating a real-time JSON read)
        # We need a dictionary that matches the feature names
        dummy_data = {feat: 90.0 for feat in feature_names} 
        
        # Convert to DataFrame
        df_inf = pd.DataFrame([dummy_data])
        
        # Scale
        X_inf = scaler.transform(df_inf.values)
        
        # Predict
        prediction = model.predict(X_inf)[0]
        prob = model.predict_proba(X_inf)[0]
        
        label_map = {1: "Right (Correct)", 0: "Wrong (Incorrect)"}
        logger.info(f"Inference Prediction: {label_map[prediction]} (Confidence: {prob[prediction]:.2f})")
        
    except Exception as e:
        logger.error(f"Inference example failed: {e}")

if __name__ == "__main__":
    pipeline = FormClassifierPipeline(INPUT_FEATURES_DIR)
    
    print("\n" + "="*60)
    print("GYM FORM AI: ML CLASSIFICATION PIPELINE")
    print("="*60)
    
    pipeline.train_and_evaluate()
    
    run_inference_example()
    
    print("\n" + "="*60)
    print("PIPELINE STEP 4 COMPLETE")
    print("="*60 + "\n")
