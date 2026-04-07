import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

# ─────────────────────────────────────────────
# Water Treatment Plant Simulator
# Simulates: Flow, Level, Pressure, Temperature
# Includes: Normal operation + fault injection
# ─────────────────────────────────────────────

class WaterTreatmentSimulator:
    def __init__(self):
        # Normal operating ranges
        self.setpoints = {
            "flow_rate":   60.0,   # m³/hr  (FT-101)
            "tank_level":  60.0,   # %      (LT-101)
            "pressure":     3.0,   # bar    (PT-101)
            "temperature":  25.0,  # °C     (TT-101)
            "ph":            7.2,  # pH     (AT-101)
            "turbidity":     1.5,  # NTU    (AT-102)
        }

        self.noise = {
            "flow_rate":   1.5,
            "tank_level":  0.8,
            "pressure":    0.1,
            "temperature": 0.5,
            "ph":          0.05,
            "turbidity":   0.1,
        }

    def generate_normal(self, n_samples=1000, start_time=None):
        """Generate normal plant operation data"""
        if start_time is None:
            start_time = datetime.now()

        timestamps = [start_time + timedelta(seconds=i * 5) for i in range(n_samples)]
        data = []

        flow = self.setpoints["flow_rate"]
        level = self.setpoints["tank_level"]

        for i, ts in enumerate(timestamps):
            # Gradual drift to make it realistic
            flow += np.random.normal(0, 0.1)
            flow = np.clip(flow, 55, 65)
            level += np.random.normal(0, 0.05)
            level = np.clip(level, 55, 65)

            row = {
                "timestamp":   ts,
                "flow_rate":   round(flow   + np.random.normal(0, self.noise["flow_rate"]),   2),
                "tank_level":  round(level  + np.random.normal(0, self.noise["tank_level"]),  2),
                "pressure":    round(self.setpoints["pressure"]    + np.random.normal(0, self.noise["pressure"]),    3),
                "temperature": round(self.setpoints["temperature"] + np.random.normal(0, self.noise["temperature"]), 2),
                "ph":          round(self.setpoints["ph"]          + np.random.normal(0, self.noise["ph"]),          2),
                "turbidity":   round(self.setpoints["turbidity"]   + np.random.normal(0, self.noise["turbidity"]),   2),
                "fault_type":  "NORMAL",
                "is_anomaly":  0,
            }
            data.append(row)

        return pd.DataFrame(data)

    def inject_fault(self, df, fault_type="pump_cavitation", start_pct=0.6, duration=50):
        """Inject a fault into an existing dataframe"""
        df = df.copy()
        start_idx = int(len(df) * start_pct)
        end_idx   = min(start_idx + duration, len(df))
        idx        = range(start_idx, end_idx)

        if fault_type == "pump_cavitation":
            # Flow drops, pressure oscillates wildly
            df.loc[idx, "flow_rate"]  = df.loc[idx, "flow_rate"]  * 0.4 + np.random.normal(0, 5, len(idx))
            df.loc[idx, "pressure"]   = df.loc[idx, "pressure"]   + np.random.normal(0, 0.5, len(idx))
            df.loc[idx, "fault_type"] = "PUMP_CAVITATION"
            df.loc[idx, "is_anomaly"] = 1

        elif fault_type == "tank_overflow":
            # Level rises uncontrollably
            for j, i in enumerate(idx):
                df.loc[i, "tank_level"] = min(100, 65 + j * 0.5 + np.random.normal(0, 0.5))
            df.loc[idx, "fault_type"] = "TANK_OVERFLOW"
            df.loc[idx, "is_anomaly"] = 1

        elif fault_type == "sensor_drift":
            # Flow sensor starts drifting (reading higher than real)
            drift = np.linspace(0, 20, len(idx))
            df.loc[idx, "flow_rate"]  = df.loc[idx, "flow_rate"] + drift
            df.loc[idx, "fault_type"] = "SENSOR_DRIFT"
            df.loc[idx, "is_anomaly"] = 1

        elif fault_type == "pipe_blockage":
            # Flow drops, pressure upstream rises
            df.loc[idx, "flow_rate"]  = df.loc[idx, "flow_rate"]  * 0.3
            df.loc[idx, "pressure"]   = df.loc[idx, "pressure"]   * 1.8
            df.loc[idx, "fault_type"] = "PIPE_BLOCKAGE"
            df.loc[idx, "is_anomaly"] = 1

        elif fault_type == "ph_spike":
            # Chemical dosing failure — pH spikes
            df.loc[idx, "ph"]         = df.loc[idx, "ph"] + np.random.normal(2, 0.3, len(idx))
            df.loc[idx, "fault_type"] = "PH_SPIKE"
            df.loc[idx, "is_anomaly"] = 1

        return df

    def generate_full_dataset(self, n_samples=2000, save=True):
        """Generate a full dataset with multiple faults injected"""
        print("🏭 Simulating Water Treatment Plant...")

        df = self.generate_normal(n_samples=n_samples)

        # Inject different faults at different times
        faults = [
            ("pump_cavitation", 0.15, 40),
            ("tank_overflow",   0.35, 30),
            ("sensor_drift",    0.55, 60),
            ("pipe_blockage",   0.72, 35),
            ("ph_spike",        0.88, 25),
        ]

        for fault_type, start_pct, duration in faults:
            df = self.inject_fault(df, fault_type, start_pct, duration)

        print(f"✅ Generated {len(df)} data points")
        print(f"   Normal samples:   {len(df[df['is_anomaly']==0])}")
        print(f"   Anomaly samples:  {len(df[df['is_anomaly']==1])}")
        print(f"\n   Faults injected:")
        for fault in df[df["is_anomaly"]==1]["fault_type"].unique():
            count = len(df[df["fault_type"]==fault])
            print(f"   → {fault}: {count} samples")

        if save:
            os.makedirs("data", exist_ok=True)
            df.to_csv("data/plant_data.csv", index=False)
            print("\n💾 Saved to data/plant_data.csv")

        return df


# Run directly to generate data
if __name__ == "__main__":
    sim = WaterTreatmentSimulator()
    df = sim.generate_full_dataset(n_samples=2000)
    print("\nSample data:")
    print(df.head(10).to_string())