import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.anomaly_detector import AnomalyDetector

# ─────────────────────────────────────────────
# Real-time style SCADA Dashboard
# Built with Plotly Dash
# ─────────────────────────────────────────────

# Load data and model
df       = pd.read_csv("data/plant_data.csv", parse_dates=["timestamp"])
detector = AnomalyDetector()
detector.load_model()
results  = detector.predict(df)

# Colour scheme — industrial dark theme
COLORS = {
    "bg":       "#0f1117",
    "card":     "#1a1d27",
    "border":   "#2d3748",
    "green":    "#00d084",
    "red":      "#ff4757",
    "yellow":   "#ffa502",
    "blue":     "#3b82f6",
    "white":    "#e2e8f0",
    "gray":     "#718096",
}

# ─────────────────────────────────────────────
# Helper: KPI Card
# ─────────────────────────────────────────────
def kpi_card(title, value, unit, status="normal", tag=""):
    color = COLORS["green"] if status == "normal" else COLORS["red"]
    return html.Div([
        html.P(tag,    style={"color": COLORS["gray"],  "fontSize": "11px", "margin": "0"}),
        html.P(title,  style={"color": COLORS["white"], "fontSize": "13px", "margin": "4px 0"}),
        html.H3(f"{value} {unit}", style={"color": color, "margin": "0", "fontSize": "22px"}),
        html.Div(style={
            "height": "3px", "background": color,
            "borderRadius": "2px", "marginTop": "8px"
        }),
    ], style={
        "background":    COLORS["card"],
        "border":        f"1px solid {COLORS['border']}",
        "borderRadius":  "8px",
        "padding":       "16px",
        "minWidth":      "150px",
        "flex":          "1",
    })


# ─────────────────────────────────────────────
# App Layout
# ─────────────────────────────────────────────
app = dash.Dash(__name__)
app.title = "Water Treatment Plant — AI Monitor"

latest        = results.iloc[-1]
anomaly_count = results["predicted_anomaly"].sum()
total_count   = len(results)

app.layout = html.Div(style={
    "background": COLORS["bg"],
    "minHeight": "100vh",
    "fontFamily": "monospace",
    "padding": "20px",
}, children=[

    # ── Header ──────────────────────────────
    html.Div([
        html.Div([
            html.H2("🏭 Water Treatment Plant", style={
                "color": COLORS["green"], "margin": "0", "fontSize": "20px"
            }),
            html.P("AI-Powered Process Monitor | FT-101 | LT-101 | PT-101 | TT-101", style={
                "color": COLORS["gray"], "margin": "4px 0 0 0", "fontSize": "12px"
            }),
        ]),
        html.Div([
            html.Div("● LIVE", style={
                "color": COLORS["green"], "fontSize": "13px",
                "animation": "blink 1s infinite"
            }),
            html.P(f"Anomalies detected: {anomaly_count}/{total_count}", style={
                "color": COLORS["red"] if anomaly_count > 0 else COLORS["green"],
                "fontSize": "12px", "margin": "4px 0 0 0"
            }),
        ], style={"textAlign": "right"}),
    ], style={
        "display": "flex", "justifyContent": "space-between",
        "alignItems": "center", "marginBottom": "20px",
        "borderBottom": f"1px solid {COLORS['border']}", "paddingBottom": "15px",
    }),

    # ── KPI Cards ──────────────────────────
    html.Div([
        kpi_card("Flow Rate",    f"{latest['flow_rate']:.1f}",  "m³/hr", "normal", "FT-101"),
        kpi_card("Tank Level",   f"{latest['tank_level']:.1f}", "%",     "normal", "LT-101"),
        kpi_card("Pressure",     f"{latest['pressure']:.2f}",   "bar",   "normal", "PT-101"),
        kpi_card("Temperature",  f"{latest['temperature']:.1f}","°C",    "normal", "TT-101"),
        kpi_card("pH",           f"{latest['ph']:.2f}",         "",      "normal", "AT-101"),
        kpi_card("Turbidity",    f"{latest['turbidity']:.2f}",  "NTU",   "normal", "AT-102"),
    ], style={"display": "flex", "gap": "12px", "marginBottom": "20px", "flexWrap": "wrap"}),

    # ── Dropdown: select variable to view ──
    html.Div([
        html.Label("Select Sensor:", style={"color": COLORS["gray"], "fontSize": "12px"}),
        dcc.Dropdown(
            id="sensor-select",
            options=[
                {"label": "Flow Rate (FT-101)",   "value": "flow_rate"},
                {"label": "Tank Level (LT-101)",  "value": "tank_level"},
                {"label": "Pressure (PT-101)",    "value": "pressure"},
                {"label": "Temperature (TT-101)", "value": "temperature"},
                {"label": "pH (AT-101)",          "value": "ph"},
                {"label": "Turbidity (AT-102)",   "value": "turbidity"},
            ],
            value="flow_rate",
            style={"background": COLORS["card"], "color": "#000", "width": "300px"},
        ),
    ], style={"marginBottom": "15px"}),

    # ── Main Trend Chart ────────────────────
    html.Div([
        dcc.Graph(id="trend-chart", style={"height": "300px"}),
    ], style={
        "background": COLORS["card"],
        "border": f"1px solid {COLORS['border']}",
        "borderRadius": "8px",
        "padding": "10px",
        "marginBottom": "20px",
    }),

    # ── Bottom Row: Anomaly Score + Fault Table ──
    html.Div([
        # Anomaly score chart
        html.Div([
            dcc.Graph(id="anomaly-chart", style={"height": "250px"}),
        ], style={
            "background": COLORS["card"],
            "border": f"1px solid {COLORS['border']}",
            "borderRadius": "8px",
            "padding": "10px",
            "flex": "1.5",
        }),

        # Fault log table
        html.Div([
            html.P("🚨 Detected Fault Log", style={
                "color": COLORS["yellow"], "fontSize": "13px",
                "margin": "0 0 10px 0", "fontWeight": "bold"
            }),
            html.Div(id="fault-table"),
        ], style={
            "background": COLORS["card"],
            "border": f"1px solid {COLORS['red']}",
            "borderRadius": "8px",
            "padding": "15px",
            "flex": "1",
            "overflow": "auto",
            "maxHeight": "270px",
        }),
    ], style={"display": "flex", "gap": "15px"}),

    # Auto-refresh
    dcc.Interval(id="interval", interval=5000, n_intervals=0),
])


# ─────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────
@app.callback(
    Output("trend-chart",   "figure"),
    Output("anomaly-chart", "figure"),
    Output("fault-table",   "children"),
    Input("sensor-select",  "value"),
    Input("interval",       "n_intervals"),
)
def update_charts(sensor, _):
    units = {
        "flow_rate":   "m³/hr",
        "tank_level":  "%",
        "pressure":    "bar",
        "temperature": "°C",
        "ph":          "pH",
        "turbidity":   "NTU",
    }

    # ── Trend Chart ──────────────────────────
    fig1 = make_subplots(rows=1, cols=1)

    # Normal data
    normal = results[results["predicted_anomaly"] == 0]
    fig1.add_trace(go.Scatter(
        x=normal["timestamp"], y=normal[sensor],
        mode="lines", name="Normal",
        line={"color": COLORS["blue"], "width": 1.5},
    ))

    # Anomaly points
    anom = results[results["predicted_anomaly"] == 1]
    fig1.add_trace(go.Scatter(
        x=anom["timestamp"], y=anom[sensor],
        mode="markers", name="Anomaly",
        marker={"color": COLORS["red"], "size": 6, "symbol": "x"},
    ))

    fig1.update_layout(
        title={"text": f"{sensor.replace('_',' ').title()} Trend ({units.get(sensor,'')})",
               "font": {"color": COLORS["white"], "size": 13}},
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font={"color": COLORS["white"]},
        xaxis={"gridcolor": COLORS["border"]},
        yaxis={"gridcolor": COLORS["border"]},
        legend={"bgcolor": COLORS["card"]},
        margin={"l": 40, "r": 20, "t": 40, "b": 30},
    )

    # ── Anomaly Score Chart ───────────────────
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=results["timestamp"],
        y=results["anomaly_score"],
        mode="lines",
        name="Anomaly Score",
        line={"color": COLORS["yellow"], "width": 1.5},
        fill="tozeroy",
        fillcolor="rgba(255,165,0,0.1)",
    ))
    fig2.add_hline(
        y=-0.1, line_dash="dash",
        line_color=COLORS["red"],
        annotation_text="Fault Threshold",
        annotation_font_color=COLORS["red"],
    )
    fig2.update_layout(
        title={"text": "AI Anomaly Score (lower = more abnormal)",
               "font": {"color": COLORS["white"], "size": 13}},
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font={"color": COLORS["white"]},
        xaxis={"gridcolor": COLORS["border"]},
        yaxis={"gridcolor": COLORS["border"]},
        margin={"l": 40, "r": 20, "t": 40, "b": 30},
    )

    # ── Fault Table ───────────────────────────
    detector = AnomalyDetector()
    detector.load_model()
    fault_rows = results[results["predicted_anomaly"] == 1].tail(8)
    rows = []
    for _, row in fault_rows.iterrows():
        fault, _ = detector.diagnose_fault(row)
        rows.append(html.Div([
            html.Span(str(row["timestamp"])[:19], style={
                "color": COLORS["gray"], "fontSize": "10px", "display": "block"
            }),
            html.Span(f"⚠ {fault}", style={
                "color": COLORS["red"], "fontSize": "12px", "fontWeight": "bold"
            }),
        ], style={
            "borderBottom": f"1px solid {COLORS['border']}",
            "padding": "6px 0",
        }))

    if not rows:
        rows = [html.P("✅ No faults detected", style={"color": COLORS["green"]})]

    return fig1, fig2, rows


if __name__ == "__main__":
    print("🚀 Dashboard running at http://127.0.0.1:8050")
    app.run(debug=True)