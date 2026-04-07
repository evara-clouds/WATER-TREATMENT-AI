import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# ─────────────────────────────────────────────
# Anomaly Detection using Isolation Forest
# Trained on normal data, detects faults
# ─────────────────────────────────────────────

class AnomalyDetector:
    def __init__(self):
        self.model    = None
        self.scaler   = None
        self.features = ["flow_rate", "tank_level", "pressure",
                         "temperature", "ph", "turbidity"]
        self.threshold = -0.1  # Isolation Forest decision boundary

    def train(self, df):
        """Train on normal data only"""
        print("🤖 Training Anomaly Detection Model...")

        # Train ONLY on normal data
        normal_df = df[df["is_anomaly"] == 0][self.features]

        # Scale features
        self.scaler = StandardScaler()
        X_normal    = self.scaler.fit_transform(normal_df)

        # Isolation Forest — great for industrial anomaly detection
        self.model = IsolationForest(
            n_estimators=200,       # More trees = better accuracy
            contamination=0.05,     # Expect ~5% anomalies
            random_state=42,
            max_samples="auto"
        )
        self.model.fit(X_normal)

        print("✅ Model trained on normal operating data")
        print(f"   Training samples: {len(X_normal)}")
        print(f"   Features used: {self.features}")

    def predict(self, df):
        """Predict anomalies on full dataset"""
        X = self.scaler.transform(df[self.features])

        # Isolation Forest: 1 = normal, -1 = anomaly
        raw_pred   = self.model.predict(X)
        scores     = self.model.decision_function(X)

        df = df.copy()
        df["anomaly_score"]    = scores
        df["predicted_anomaly"] = (raw_pred == -1).astype(int)
        df["confidence"]       = np.abs(scores)

        return df

    def diagnose_fault(self, row):
        """Rule-based fault diagnosis based on sensor patterns"""
        flow    = row["flow_rate"]
        level   = row["tank_level"]
        pressure = row["pressure"]
        ph      = row["ph"]
        turb    = row["turbidity"]

        # Rule engine — mimics what an experienced engineer would check
        if flow < 30 and pressure > 4.5:
            return "PIPE_BLOCKAGE", "Flow has dropped significantly while pressure is high — possible pipe blockage downstream of FT-101"

        elif flow < 30 and pressure < 2.0:
            return "PUMP_CAVITATION", "Low flow and low pressure detected — pump P-101 may be cavitating. Check NPSH and suction conditions"

        elif level > 85:
            return "TANK_OVERFLOW_RISK", f"Tank T-101 level is at {level:.1f}% — approaching overflow. Check outlet valve FCV-101"

        elif flow > 80:
            return "SENSOR_DRIFT", f"Flow reading of {flow:.1f} m³/hr exceeds normal range — possible FT-101 sensor drift. Verify with secondary measurement"

        elif ph > 8.5 or ph < 6.0:
            return "PH_DEVIATION", f"pH reading of {ph:.2f} outside acceptable range (6.0–8.5). Check chemical dosing system"

        elif turb > 4.0:
            return "HIGH_TURBIDITY", f"Turbidity at {turb:.2f} NTU — water quality issue. Check filtration system"

        else:
            return "UNKNOWN_ANOMALY", "Sensor pattern does not match known fault signatures. Manual inspection recommended"

    def evaluate(self, df):
        """Show model performance"""
        actual    = df["is_anomaly"]
        predicted = df["predicted_anomaly"]

        print("\n📊 Model Performance:")
        print("=" * 45)
        print(classification_report(actual, predicted,
              target_names=["Normal", "Anomaly"]))

        cm = confusion_matrix(actual, predicted)
        tn, fp, fn, tp = cm.ravel()
        print(f"True Positives  (caught faults):    {tp}")
        print(f"False Positives (false alarms):      {fp}")
        print(f"False Negatives (missed faults):     {fn}")
        print(f"True Negatives  (correct normals):   {tn}")

        accuracy = (tp + tn) / (tp + tn + fp + fn) * 100
        print(f"\nOverall Accuracy: {accuracy:.1f}%")

    def save_model(self):
        """Save trained model to disk"""
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.model,  "models/isolation_forest.pkl")
        joblib.dump(self.scaler, "models/scaler.pkl")
        print("💾 Model saved to models/")

    def load_model(self):
        """Load saved model"""
        self.model  = joblib.load("models/isolation_forest.pkl")
        self.scaler = joblib.load("models/scaler.pkl")
        print("✅ Model loaded from models/")


if __name__ == "__main__":
    # Load data
    df = pd.read_csv("data/plant_data.csv", parse_dates=["timestamp"])

    # Train and evaluate
    detector = AnomalyDetector()
    detector.train(df)
    results = detector.predict(df)
    detector.evaluate(results)
    detector.save_model()

    # Show some detected anomalies
    anomalies = results[results["predicted_anomaly"] == 1].head(5)
    print("\n🚨 Sample detected anomalies:")
    for _, row in anomalies.iterrows():
        fault, msg = detector.diagnose_fault(row)
        print(f"\n  Time: {row['timestamp']}")
        print(f"  Fault: {fault}")
        print(f"  Details: {msg}")