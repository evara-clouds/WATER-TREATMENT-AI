import os
import pandas as pd
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.anomaly_detector import AnomalyDetector
from groq import Groq

# ─────────────────────────────────────────────
# AI Process Assista"""  """nt — powered by Groq + Llama
# Free alternative to Claude API
# ─────────────────────────────────────────────

class ProcessAssistant:
    def __init__(self):
        # Load plant data + model
        self.df       = pd.read_csv("data/plant_data.csv", parse_dates=["timestamp"])
        self.detector = AnomalyDetector()
        self.detector.load_model()
        self.results  = self.detector.predict(self.df)

        # Groq client — reads GROQ_API_KEY from environment
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            print("⚠️  GROQ_API_KEY not set.")
            print("   Get a free key at https://console.groq.com")
            print("   Then run: export GROQ_API_KEY=your_key_here\n")

        self.client  = Groq(api_key=api_key)
        self.model   = "llama-3.3-70b-versatile"
        self.history = []  # Conversation memory

    def get_plant_summary(self):
        """Get current plant status as context for the AI"""
        latest        = self.results.iloc[-1]
        anomaly_count = self.results["predicted_anomaly"].sum()
        recent_faults = self.results[self.results["predicted_anomaly"] == 1].tail(3)

        fault_list = []
        for _, row in recent_faults.iterrows():
            fault, msg = self.detector.diagnose_fault(row)
            fault_list.append(f"  - {fault} at {str(row['timestamp'])[:19]}: {msg}")

        summary = f"""
CURRENT PLANT STATUS — Water Treatment Plant (WTP-001)
======================================================
LIVE SENSOR READINGS:
  Flow Rate    (FT-101):  {latest['flow_rate']:.2f} m³/hr   [Setpoint: 60.0]
  Tank Level   (LT-101):  {latest['tank_level']:.2f} %      [Setpoint: 60.0]
  Pressure     (PT-101):  {latest['pressure']:.3f} bar      [Setpoint: 3.0]
  Temperature  (TT-101):  {latest['temperature']:.2f} °C    [Setpoint: 25.0]
  pH           (AT-101):  {latest['ph']:.2f}                [Setpoint: 7.2]
  Turbidity    (AT-102):  {latest['turbidity']:.2f} NTU     [Setpoint: 1.5]

AI ANOMALY SCORE:  {latest['anomaly_score']:.4f}
STATUS: {"⚠️  ANOMALY DETECTED" if latest['predicted_anomaly'] == 1 else "✅ NORMAL OPERATION"}

TOTAL ANOMALIES DETECTED: {anomaly_count} out of {len(self.results)} readings

RECENT FAULTS:
{"".join(fault_list) if fault_list else "  None in recent history"}
"""
        return summary

    def build_system_prompt(self):
        """Build system prompt with live plant context injected"""
        plant_context = self.get_plant_summary()
        return f"""You are an expert Control and Instrumentation (C&I) Engineer 
specializing in water treatment plant operations and industrial automation.

You have real-time access to the following plant data:

{plant_context}

Your responsibilities:
1. Explain what is happening in the plant in clear, professional terms
2. Diagnose faults and suggest likely root causes
3. Recommend corrective actions step by step
4. Explain control theory concepts when asked (PID, SCADA, ISA standards)
5. Reference specific tag numbers (FT-101, LT-101, etc.) in your answers
6. Be concise but thorough — like a helpful senior engineer talking to a junior

If a fault is detected, always:
- State the fault type clearly
- Explain what sensor readings indicate the fault
- Give a prioritised list of corrective actions
- Mention any safety implications

For students: briefly explain the engineering concept behind each issue."""

    def chat(self, user_message):
        """Send message to Groq with full plant context"""

        # Add user message to history
        self.history.append({
            "role":    "user",
            "content": user_message
        })

        # Call Groq API
        response = self.client.chat.completions.create(
            model      = self.model,
            max_tokens = 1000,
            messages   = [
                {"role": "system", "content": self.build_system_prompt()},
                *self.history
            ],
        )

        reply = response.choices[0].message.content

        # Save reply to conversation history (memory)
        self.history.append({
            "role":    "assistant",
            "content": reply
        })

        return reply

    def run_terminal_chat(self):
        """Run chatbot in terminal"""
        print("\n" + "="*58)
        print("🤖  WATER TREATMENT PLANT — AI PROCESS ASSISTANT")
        print("    Powered by Groq + Llama 3.3 70B (Free)")
        print("="*58)
        print("Ask me anything about the plant, faults, or C&I theory.")
        print("Type 'status' to see live plant data.")
        print("Type 'clear' to reset conversation.")
        print("Type 'quit' to exit.\n")

        # Show plant summary on startup
        print(self.get_plant_summary())
        print("-"*58)

        while True:
            try:
                user_input = input("\n👷 You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ["quit", "exit", "q"]:
                    print("👋 Shutting down process assistant.")
                    break

                elif user_input.lower() == "status":
                    print(self.get_plant_summary())
                    continue

                elif user_input.lower() == "clear":
                    self.history = []
                    print("🗑️  Conversation cleared.")
                    continue

                print("\n🤖 AI Engineer: ", end="", flush=True)
                response = self.chat(user_input)
                print(response)
                print("-"*58)

            except KeyboardInterrupt:
                print("\n👋 Shutting down.")
                break

            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("Check your GROQ_API_KEY is set correctly.")
                break


if __name__ == "__main__":
    assistant = ProcessAssistant()
    assistant.run_terminal_chat()