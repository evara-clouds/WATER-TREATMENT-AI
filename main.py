import sys

def main():
    print("""
╔══════════════════════════════════════════╗
║  Water Treatment Plant — AI System       ║
║  C&I Engineering Portfolio Project       ║
╚══════════════════════════════════════════╝

Select what to run:
  1 → Generate plant simulation data
  2 → Train anomaly detection model
  3 → Launch SCADA dashboard
  4 → Start AI process chatbot
  5 → Run full pipeline (1 + 2 + 3)
""")

    choice = input("Enter choice (1-5): ").strip()

    if choice == "1":
        from simulation.plant_simulator import WaterTreatmentSimulator
        sim = WaterTreatmentSimulator()
        sim.generate_full_dataset()

    elif choice == "2":
        import pandas as pd
        from ml.anomaly_detector import AnomalyDetector
        df       = pd.read_csv("data/plant_data.csv", parse_dates=["timestamp"])
        detector = AnomalyDetector()
        detector.train(df)
        results  = detector.predict(df)
        detector.evaluate(results)
        detector.save_model()

    elif choice == "3":
        from dashboard.dashboard import app
        app.run(debug=True)

    elif choice == "4":
        from chatbot.process_assistant import ProcessAssistant
        assistant = ProcessAssistant()
        assistant.run_terminal_chat()

    elif choice == "5":
        print("Running full pipeline...\n")
        from simulation.plant_simulator import WaterTreatmentSimulator
        sim = WaterTreatmentSimulator()
        sim.generate_full_dataset()

        import pandas as pd
        from ml.anomaly_detector import AnomalyDetector
        df       = pd.read_csv("data/plant_data.csv", parse_dates=["timestamp"])
        detector = AnomalyDetector()
        detector.train(df)
        results  = detector.predict(df)
        detector.evaluate(results)
        detector.save_model()

        from dashboard.dashboard import app
        print("\n🚀 Launching dashboard...")
        app.run(debug=True)

if __name__ == "__main__":
    main()