"""Theme-neutral Plotly visualization components for the fraud dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def risk_badge_color(risk_category: str) -> str:
    return {"LOW": "#16A34A", "MEDIUM": "#D97706", "HIGH": "#DC2626"}.get(
        risk_category.upper(), "#64748B"
    )


def probability_gauge(probability: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100.0,
            number={"suffix": "%", "valueformat": ".2f"},
            title={"text": "Estimated Fraud Probability P(Y=1|X)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#2563EB"},
                "steps": [
                    {"range": [0, 30], "color": "rgba(22, 163, 74, 0.25)"},
                    {"range": [30, 70], "color": "rgba(217, 119, 6, 0.25)"},
                    {"range": [70, 100], "color": "rgba(220, 38, 38, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#DC2626", "width": 3},
                    "thickness": 0.85,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def risk_distribution_bar(risk_counts: dict[str, int]) -> go.Figure:
    df = pd.DataFrame(
        [
            {"Risk": "LOW", "Count": int(risk_counts.get("LOW", 0)), "Color": "#16A34A"},
            {"Risk": "MEDIUM", "Count": int(risk_counts.get("MEDIUM", 0)), "Color": "#D97706"},
            {"Risk": "HIGH", "Count": int(risk_counts.get("HIGH", 0)), "Color": "#DC2626"},
        ]
    )
    fig = px.bar(
        df,
        x="Risk",
        y="Count",
        color="Risk",
        color_discrete_map={"LOW": "#16A34A", "MEDIUM": "#D97706", "HIGH": "#DC2626"},
        text="Count",
        title="Risk Category Distribution",
    )
    fig.update_layout(height=300, showlegend=False, margin=dict(l=10, r=10, t=45, b=10))
    return fig


def probability_histogram(history_items: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(history_items)
    fig = px.histogram(
        df,
        x="fraud_probability",
        nbins=20,
        color="risk_category",
        color_discrete_map={"LOW": "#16A34A", "MEDIUM": "#D97706", "HIGH": "#DC2626"},
        title="Fraud Probability Distribution",
    )
    fig.update_layout(
        height=300,
        xaxis_title="Fraud Probability",
        yaxis_title="Count",
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


def contribution_bar_chart(top_features: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(top_features).iloc[::-1]
    colors = [
        "#DC2626" if val >= 0 else "#2563EB"
        for val in df["contribution"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df["contribution"],
            y=df["feature"],
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Top Feature Contributions (Model Output Shift)",
        xaxis_title="Contribution (+ increases risk, - decreases risk)",
        height=max(300, 34 * len(df)),
        margin=dict(l=10, r=20, t=45, b=20),
    )
    return fig


def confusion_matrix_heatmap(cm: dict[str, int]) -> go.Figure:
    z = [
        [cm.get("tn", 0), cm.get("fp", 0)],
        [cm.get("fn", 0), cm.get("tp", 0)],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted Legit (0)", "Predicted Fraud (1)"],
            y=["Actual Legit (0)", "Actual Fraud (1)"],
            text=[[f"{v:,}" for v in row] for row in z],
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title="Test Set Confusion Matrix",
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def threshold_sensitivity_chart(sweep: list[dict[str, Any]], selected_threshold: float) -> go.Figure:
    df = pd.DataFrame(sweep)
    fig = go.Figure()
    for col, label in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-Score")):
        fig.add_trace(
            go.Scatter(x=df["threshold"], y=df[col], mode="lines", name=label)
        )
    fig.add_vline(
        x=selected_threshold,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Selected: {selected_threshold:.3f}",
    )
    fig.update_layout(
        title="Threshold Sensitivity (Validation Set)",
        xaxis_title="Classification Threshold",
        yaxis_title="Score",
        height=340,
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


def global_importance_chart(items: list[dict[str, Any]], value_key: str, title: str) -> go.Figure:
    df = pd.DataFrame(items[:15]).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=df[value_key],
            y=df["feature"],
            orientation="h",
            marker_color="#2563EB",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=value_key,
        height=max(320, 30 * len(df)),
        margin=dict(l=10, r=20, t=45, b=20),
    )
    return fig
