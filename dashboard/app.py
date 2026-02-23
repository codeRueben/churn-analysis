"""Interactive Plotly Dash application for churn analytics."""

from __future__ import annotations

import colorsys
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "customers_processed.csv"
MODEL_PATH = BASE_DIR / "data" / "models" / "best_model.joblib"
METADATA_PATH = BASE_DIR / "data" / "models" / "model_metadata.json"

DEFAULT_THEME = {
    "primary": "#4cc9f0",
    "secondary": "#9d4edd",
    "accent": "#f72585",
}
TENURE_ORDER = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]
SUPPORT_ORDER = ["0-1", "2-3", "4-6", "7+"]


def _build_wheel_palette() -> pd.DataFrame:
    points: list[dict[str, object]] = []
    for sat in np.linspace(0.15, 1.0, 13):
        for hue in np.linspace(0, 1, 96, endpoint=False):
            r, g, b = colorsys.hsv_to_rgb(hue, sat, 1.0)
            hex_color = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
            x = sat * np.cos(2 * np.pi * hue)
            y = sat * np.sin(2 * np.pi * hue)
            points.append({"x": x, "y": y, "hex": hex_color})
    return pd.DataFrame(points)


WHEEL_PALETTE = _build_wheel_palette()


def load_assets() -> tuple[pd.DataFrame, object, dict]:
    df = pd.read_csv(DATA_PATH, parse_dates=["last_login"])
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return df, model, metadata


def compute_tenure_bin(tenure_months: float) -> str:
    if tenure_months <= 6:
        return "0-6m"
    if tenure_months <= 12:
        return "7-12m"
    if tenure_months <= 24:
        return "13-24m"
    if tenure_months <= 48:
        return "25-48m"
    return "49m+"


def compute_engagement_score(days_since_login: float, support_tickets: float, tenure_months: float) -> float:
    score = 100 - (days_since_login * 0.9) - (support_tickets * 3.5) + (np.log1p(tenure_months) * 3.0)
    return float(np.clip(score, 0, 100))


def compute_clv_segment(total_charges: float, q1: float, q2: float, q3: float) -> str:
    if total_charges <= q1:
        return "Low CLV"
    if total_charges <= q2:
        return "Mid CLV"
    if total_charges <= q3:
        return "High CLV"
    return "Top CLV"


def normalize_hex_color(value: str | None, fallback: str) -> str:
    if value and isinstance(value, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", value):
        return value.lower()
    return fallback


def hex_to_rgb_string(hex_color: str) -> str:
    color = hex_color.lstrip("#")
    return f"{int(color[0:2], 16)}, {int(color[2:4], 16)}, {int(color[4:6], 16)}"


def _hex_to_hsv(hex_color: str) -> tuple[float, float, float]:
    color = hex_color.lstrip("#")
    r = int(color[0:2], 16) / 255.0
    g = int(color[2:4], 16) / 255.0
    b = int(color[4:6], 16) / 255.0
    return colorsys.rgb_to_hsv(r, g, b)


def build_color_wheel_figure(selected_color: str, title: str) -> go.Figure:
    selected = normalize_hex_color(selected_color, DEFAULT_THEME["primary"])
    h, s, _ = _hex_to_hsv(selected)
    x_sel = s * np.cos(2 * np.pi * h)
    y_sel = s * np.sin(2 * np.pi * h)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=WHEEL_PALETTE["x"],
            y=WHEEL_PALETTE["y"],
            mode="markers",
            marker={
                "size": 9,
                "color": WHEEL_PALETTE["hex"],
                "line": {"width": 0},
                "opacity": 0.98,
            },
            customdata=WHEEL_PALETTE["hex"],
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[x_sel],
            y=[y_sel],
            mode="markers",
            marker={
                "size": 23,
                "symbol": "circle-open",
                "color": "rgba(0,0,0,0)",
                "line": {"width": 3, "color": "#ffffff"},
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.update_layout(
        title={"text": title, "x": 0.02, "y": 0.96, "font": {"size": 14}},
        height=205,
        margin={"l": 8, "r": 8, "t": 36, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"visible": False, "range": [-1.08, 1.08]},
        yaxis={"visible": False, "range": [-1.08, 1.08], "scaleanchor": "x", "scaleratio": 1},
    )
    return fig


def color_from_click(click_data: dict | None, fallback: str) -> str:
    try:
        value = click_data["points"][0]["customdata"]
    except Exception:
        return fallback
    return normalize_hex_color(str(value), fallback)


def churn_rate_frame(data: pd.DataFrame, by: str) -> pd.DataFrame:
    grp = data.groupby([by, "churn"]).size().reset_index(name="count")
    pivot = grp.pivot(index=by, columns="churn", values="count").fillna(0)
    pivot["total"] = pivot.sum(axis=1)
    pivot["churn_rate"] = np.where(pivot["total"] > 0, pivot.get("Yes", 0) / pivot["total"], 0)
    out = pivot.reset_index().sort_values("churn_rate", ascending=False)
    return out


def apply_common_layout(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=22, t=64, b=34),
        font={"family": "Avenir Next, Futura, Trebuchet MS, sans-serif", "color": "#e7eeff"},
        transition_duration=450,
    )
    return fig


def build_3d_segmentation_figure(filtered: pd.DataFrame, color_map: dict[str, str]) -> go.Figure:
    sample_n = min(2500, len(filtered))
    sample = filtered.sample(sample_n, random_state=42) if len(filtered) > sample_n else filtered.copy()

    fig = px.scatter_3d(
        sample,
        x="engagement_score",
        y="monthly_avg_revenue",
        z="tenure_months",
        color="churn",
        symbol="subscription_type",
        color_discrete_map=color_map,
        opacity=0.72,
        title="3D Customer Atlas: Engagement vs Revenue vs Tenure",
        hover_data=["region", "support_tickets", "clv_segment", "days_since_login"],
    )
    fig.update_traces(
        marker={
            "size": 4,
            "line": {"width": 0.7, "color": "rgba(255,255,255,0.25)"},
        }
    )
    fig.update_layout(
        legend={"title": "Churn", "orientation": "h", "y": 1.02, "x": 0},
        scene={
            "xaxis": {
                "title": "Engagement Score",
                "backgroundcolor": "rgba(24,42,78,0.62)",
                "gridcolor": "rgba(176,198,255,0.16)",
                "showspikes": False,
            },
            "yaxis": {
                "title": "Monthly Avg Revenue ($)",
                "backgroundcolor": "rgba(24,42,78,0.62)",
                "gridcolor": "rgba(176,198,255,0.16)",
                "showspikes": False,
            },
            "zaxis": {
                "title": "Tenure (months)",
                "backgroundcolor": "rgba(24,42,78,0.62)",
                "gridcolor": "rgba(176,198,255,0.16)",
                "showspikes": False,
            },
            "camera": {"eye": {"x": 1.65, "y": 1.35, "z": 0.95}},
        },
    )
    return apply_common_layout(fig)


def build_3d_surface_figure(filtered: pd.DataFrame, primary: str, secondary: str, accent: str) -> go.Figure:
    temp = filtered.copy()
    temp["support_bucket"] = pd.cut(
        temp["support_tickets"],
        bins=[-1, 1, 3, 6, 100],
        labels=SUPPORT_ORDER,
    )

    surface = (
        temp.groupby(["tenure_bin", "support_bucket"], observed=False)["churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .unstack()
        .reindex(index=TENURE_ORDER, columns=SUPPORT_ORDER)
        .fillna(0)
    )

    x_vals = SUPPORT_ORDER
    y_vals = TENURE_ORDER

    fig = go.Figure(
        data=[
            go.Surface(
                z=surface.values,
                x=x_vals,
                y=y_vals,
                colorscale=[
                    [0.0, primary],
                    [0.5, secondary],
                    [1.0, accent],
                ],
                colorbar={"title": "Churn %"},
                contours={
                    "z": {
                        "show": True,
                        "usecolormap": True,
                        "project": {"z": True},
                        "width": 1,
                    }
                },
                hovertemplate=(
                    "Tenure: %{y}<br>"
                    "Support band: %{x}<br>"
                    "Churn rate: %{z:.1f}%<extra></extra>"
                ),
            )
        ]
    )

    fig.update_layout(
        title="3D Churn Risk Surface: Tenure x Support Burden",
        scene={
            "xaxis": {
                "title": "Support Tickets Band",
                "backgroundcolor": "rgba(22,38,70,0.65)",
                "gridcolor": "rgba(176,198,255,0.16)",
            },
            "yaxis": {
                "title": "Tenure Cohort",
                "backgroundcolor": "rgba(22,38,70,0.65)",
                "gridcolor": "rgba(176,198,255,0.16)",
            },
            "zaxis": {
                "title": "Churn Rate (%)",
                "range": [0, 100],
                "backgroundcolor": "rgba(22,38,70,0.65)",
                "gridcolor": "rgba(176,198,255,0.16)",
            },
            "camera": {"eye": {"x": 1.55, "y": 1.25, "z": 0.85}},
        },
    )
    return apply_common_layout(fig)


def build_app() -> Dash:
    df, model, metadata = load_assets()

    clv_q1, clv_q2, clv_q3 = df["total_charges"].quantile([0.25, 0.50, 0.75]).tolist()
    region_values = sorted(df["region"].dropna().unique().tolist())
    subscription_values = sorted(df["subscription_type"].dropna().unique().tolist())

    app = Dash(__name__, title="Subscription Churn Analytics")

    app.layout = html.Div(
        id="page-root",
        className="page",
        children=[
            html.Div(className="bg-orb orb-a"),
            html.Div(className="bg-orb orb-b"),
            html.Div(className="bg-orb orb-c"),
            html.Div(
                className="hero hero-panel",
                children=[
                    html.Div(
                        className="hero-copy",
                        children=[
                            html.H1("Churn Intelligence Command Center"),
                            html.P(
                                "Modern retention analytics with interactive 3D exploration and live churn scoring."
                            ),
                            html.P(
                                f"Best model: {metadata.get('best_model_name', 'N/A')} | Dataset: {len(df):,} customers"
                            ),
                        ],
                    ),
                    html.Div(
                        className="hero-badges",
                        children=[
                            html.Div([html.Span("Models"), html.Strong("2 active")]),
                            html.Div([html.Span("Dimensions"), html.Strong("3D enabled")]),
                            html.Div([html.Span("Refresh"), html.Strong("Real-time")]),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="filters glass-panel",
                children=[
                    html.Div(
                        className="filter-block",
                        children=[
                            html.Label("Region Filter"),
                            dcc.Dropdown(
                                id="region-filter",
                                options=[{"label": r, "value": r} for r in region_values],
                                value=region_values,
                                multi=True,
                            ),
                        ],
                    ),
                    html.Div(
                        className="filter-block",
                        children=[
                            html.Label("Subscription Filter"),
                            dcc.Dropdown(
                                id="subscription-filter",
                                options=[{"label": s, "value": s} for s in subscription_values],
                                value=subscription_values,
                                multi=True,
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="theme-panel glass-panel",
                children=[
                    html.H4("Theme Colors"),
                    html.P("Pick colors directly from each wheel."),
                    html.Div(
                        className="theme-controls",
                        children=[
                            html.Div(
                                className="theme-wheel-item",
                                children=[
                                    dcc.Graph(
                                        id="wheel-primary",
                                        figure=build_color_wheel_figure(DEFAULT_THEME["primary"], "Primary"),
                                        config={"displayModeBar": False},
                                        className="theme-wheel-graph",
                                    ),
                                    html.Div(id="theme-primary-label", className="theme-color-label"),
                                ],
                            ),
                            html.Div(
                                className="theme-wheel-item",
                                children=[
                                    dcc.Graph(
                                        id="wheel-secondary",
                                        figure=build_color_wheel_figure(DEFAULT_THEME["secondary"], "Secondary"),
                                        config={"displayModeBar": False},
                                        className="theme-wheel-graph",
                                    ),
                                    html.Div(id="theme-secondary-label", className="theme-color-label"),
                                ],
                            ),
                            html.Div(
                                className="theme-wheel-item",
                                children=[
                                    dcc.Graph(
                                        id="wheel-accent",
                                        figure=build_color_wheel_figure(DEFAULT_THEME["accent"], "Accent"),
                                        config={"displayModeBar": False},
                                        className="theme-wheel-graph",
                                    ),
                                    html.Div(id="theme-accent-label", className="theme-color-label"),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            dcc.Store(id="theme-colors-store", data=DEFAULT_THEME),
            html.Div(
                className="kpi-grid",
                children=[
                    html.Div(className="kpi-card tilt-card", children=[html.H4("Churn Rate"), html.H2(id="kpi-churn")]),
                    html.Div(
                        className="kpi-card tilt-card",
                        children=[html.H4("Avg Monthly Revenue"), html.H2(id="kpi-revenue")],
                    ),
                    html.Div(
                        className="kpi-card tilt-card",
                        children=[html.H4("Monthly Revenue at Risk"), html.H2(id="kpi-lost")],
                    ),
                ],
            ),
            html.Div(
                className="chart-grid",
                children=[
                    html.Div(className="chart-card", children=[dcc.Graph(id="chart-churn-sub", config={"displayModeBar": False})]),
                    html.Div(
                        className="chart-card",
                        children=[dcc.Graph(id="chart-churn-region", config={"displayModeBar": False})],
                    ),
                    html.Div(
                        className="chart-card",
                        children=[dcc.Graph(id="chart-tenure-churn", config={"displayModeBar": False})],
                    ),
                ],
            ),
            html.Div(
                className="three-d-panel glass-panel",
                children=[
                    html.H3("3D Insights Lab"),
                    html.P("Rotate, zoom, and pan to inspect churn hotspots and segment geometry."),
                    html.Div(
                        className="three-d-grid",
                        children=[
                            html.Div(
                                className="chart-card depth-card",
                                children=[dcc.Graph(id="chart-3d-segmentation", config={"displayModeBar": False})],
                            ),
                            html.Div(
                                className="chart-card depth-card",
                                children=[dcc.Graph(id="chart-3d-risk-surface", config={"displayModeBar": False})],
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="prediction-section glass-panel",
                children=[
                    html.H3("Churn Prediction Simulator"),
                    html.Div(
                        className="form-grid",
                        children=[
                            html.Div(
                                [
                                    html.Label("Gender"),
                                    dcc.Dropdown(
                                        id="pred-gender",
                                        options=[
                                            {"label": "Male", "value": "Male"},
                                            {"label": "Female", "value": "Female"},
                                            {"label": "Non-Binary", "value": "Non-Binary"},
                                        ],
                                        value="Female",
                                        clearable=False,
                                    ),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Age"),
                                    dcc.Input(id="pred-age", type="number", value=34, min=18, max=90),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Region"),
                                    dcc.Dropdown(
                                        id="pred-region",
                                        options=[{"label": r, "value": r} for r in region_values],
                                        value="North",
                                        clearable=False,
                                    ),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Subscription Type"),
                                    dcc.Dropdown(
                                        id="pred-subscription",
                                        options=[
                                            {"label": "Basic", "value": "Basic"},
                                            {"label": "Standard", "value": "Standard"},
                                            {"label": "Premium", "value": "Premium"},
                                        ],
                                        value="Standard",
                                        clearable=False,
                                    ),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Tenure (months)"),
                                    dcc.Input(id="pred-tenure", type="number", value=12, min=1, max=120),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Monthly Charges ($)"),
                                    dcc.Input(id="pred-monthly-charges", type="number", value=65, min=0, max=500),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Support Tickets"),
                                    dcc.Input(id="pred-support-tickets", type="number", value=2, min=0, max=50),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Days Since Last Login"),
                                    dcc.Input(id="pred-days-login", type="number", value=15, min=0, max=365),
                                ]
                            ),
                        ],
                    ),
                    html.Button("Predict Churn Probability", id="predict-btn", n_clicks=0, className="predict-button"),
                    html.Div(id="prediction-output", className="prediction-output"),
                ],
            ),
        ],
    )

    @app.callback(
        Output("theme-colors-store", "data"),
        Output("wheel-primary", "figure"),
        Output("wheel-secondary", "figure"),
        Output("wheel-accent", "figure"),
        Output("theme-primary-label", "children"),
        Output("theme-secondary-label", "children"),
        Output("theme-accent-label", "children"),
        Input("wheel-primary", "clickData"),
        Input("wheel-secondary", "clickData"),
        Input("wheel-accent", "clickData"),
        State("theme-colors-store", "data"),
    )
    def update_theme(
        primary_click: dict | None,
        secondary_click: dict | None,
        accent_click: dict | None,
        stored_theme: dict | None,
    ):
        theme = {
            "primary": DEFAULT_THEME["primary"],
            "secondary": DEFAULT_THEME["secondary"],
            "accent": DEFAULT_THEME["accent"],
        }
        if isinstance(stored_theme, dict):
            theme["primary"] = normalize_hex_color(stored_theme.get("primary"), DEFAULT_THEME["primary"])
            theme["secondary"] = normalize_hex_color(stored_theme.get("secondary"), DEFAULT_THEME["secondary"])
            theme["accent"] = normalize_hex_color(stored_theme.get("accent"), DEFAULT_THEME["accent"])

        triggered = ctx.triggered_id
        if triggered == "wheel-primary":
            theme["primary"] = color_from_click(primary_click, theme["primary"])
        elif triggered == "wheel-secondary":
            theme["secondary"] = color_from_click(secondary_click, theme["secondary"])
        elif triggered == "wheel-accent":
            theme["accent"] = color_from_click(accent_click, theme["accent"])

        return (
            theme,
            build_color_wheel_figure(theme["primary"], "Primary"),
            build_color_wheel_figure(theme["secondary"], "Secondary"),
            build_color_wheel_figure(theme["accent"], "Accent"),
            theme["primary"].upper(),
            theme["secondary"].upper(),
            theme["accent"].upper(),
        )

    @app.callback(
        Output("kpi-churn", "children"),
        Output("kpi-revenue", "children"),
        Output("kpi-lost", "children"),
        Output("chart-churn-sub", "figure"),
        Output("chart-churn-region", "figure"),
        Output("chart-tenure-churn", "figure"),
        Output("chart-3d-segmentation", "figure"),
        Output("chart-3d-risk-surface", "figure"),
        Output("page-root", "style"),
        Input("region-filter", "value"),
        Input("subscription-filter", "value"),
        Input("theme-colors-store", "data"),
    )
    def update_dashboard(
        selected_regions: list[str],
        selected_subscriptions: list[str],
        theme_data: dict | None,
    ):
        regions = selected_regions if selected_regions else region_values
        subscriptions = selected_subscriptions if selected_subscriptions else subscription_values
        theme = theme_data if isinstance(theme_data, dict) else DEFAULT_THEME
        primary = normalize_hex_color(theme.get("primary"), DEFAULT_THEME["primary"])
        secondary = normalize_hex_color(theme.get("secondary"), DEFAULT_THEME["secondary"])
        accent = normalize_hex_color(theme.get("accent"), DEFAULT_THEME["accent"])
        color_map = {"Yes": accent, "No": primary}

        filtered = df[df["region"].isin(regions) & df["subscription_type"].isin(subscriptions)]
        if filtered.empty:
            filtered = df.copy()

        churn_rate = (filtered["churn"].eq("Yes").mean() * 100).round(2)
        avg_revenue = filtered["monthly_charges"].mean().round(2)
        revenue_lost = filtered.loc[filtered["churn"] == "Yes", "monthly_charges"].sum().round(2)

        by_sub = churn_rate_frame(filtered, "subscription_type")
        by_sub["churn_rate_pct"] = by_sub["churn_rate"] * 100
        fig_sub = px.bar(
            by_sub,
            x="subscription_type",
            y="churn_rate_pct",
            color="subscription_type",
            title="Churn Rate by Subscription Type",
            labels={"churn_rate_pct": "Churn Rate (%)", "subscription_type": "Subscription Type"},
            text=by_sub["churn_rate_pct"].round(2),
            color_discrete_map={"Basic": primary, "Standard": secondary, "Premium": accent},
        )
        fig_sub.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_sub.update_layout(showlegend=False, yaxis_range=[0, max(45, by_sub["churn_rate_pct"].max() * 1.18)])
        fig_sub = apply_common_layout(fig_sub)

        by_region = churn_rate_frame(filtered, "region")
        by_region["churn_rate_pct"] = by_region["churn_rate"] * 100
        fig_region = px.bar(
            by_region,
            x="region",
            y="churn_rate_pct",
            color="churn_rate_pct",
            color_continuous_scale=[primary, secondary, accent],
            title="Churn Rate by Region",
            labels={"churn_rate_pct": "Churn Rate (%)", "region": "Region"},
            text=by_region["churn_rate_pct"].round(2),
        )
        fig_region.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_region.update_layout(coloraxis_showscale=False)
        fig_region = apply_common_layout(fig_region)

        fig_tenure = px.violin(
            filtered,
            x="churn",
            y="tenure_months",
            color="churn",
            box=True,
            points="suspectedoutliers",
            color_discrete_map=color_map,
            title="Tenure Distribution by Churn",
            labels={"tenure_months": "Tenure (months)", "churn": "Churn"},
        )
        fig_tenure = apply_common_layout(fig_tenure)

        fig_3d_segmentation = build_3d_segmentation_figure(filtered, color_map=color_map)
        fig_3d_surface = build_3d_surface_figure(filtered, primary=primary, secondary=secondary, accent=accent)

        page_style = {
            "--theme-primary": primary,
            "--theme-secondary": secondary,
            "--theme-accent": accent,
            "--theme-primary-rgb": hex_to_rgb_string(primary),
            "--theme-secondary-rgb": hex_to_rgb_string(secondary),
            "--theme-accent-rgb": hex_to_rgb_string(accent),
        }

        return (
            f"{churn_rate:.2f}%",
            f"${avg_revenue:,.2f}",
            f"${revenue_lost:,.2f}",
            fig_sub,
            fig_region,
            fig_tenure,
            fig_3d_segmentation,
            fig_3d_surface,
            page_style,
        )

    @app.callback(
        Output("prediction-output", "children"),
        Input("predict-btn", "n_clicks"),
        State("pred-gender", "value"),
        State("pred-age", "value"),
        State("pred-region", "value"),
        State("pred-subscription", "value"),
        State("pred-tenure", "value"),
        State("pred-monthly-charges", "value"),
        State("pred-support-tickets", "value"),
        State("pred-days-login", "value"),
        State("theme-colors-store", "data"),
    )
    def predict_churn(
        n_clicks: int,
        gender: str,
        age: float,
        region: str,
        subscription_type: str,
        tenure_months: float,
        monthly_charges: float,
        support_tickets: float,
        days_since_login: float,
        theme_data: dict | None,
    ):
        if n_clicks == 0:
            return "Enter customer details and click Predict to score churn risk."

        theme = theme_data if isinstance(theme_data, dict) else DEFAULT_THEME
        primary = normalize_hex_color(theme.get("primary"), DEFAULT_THEME["primary"])
        secondary = normalize_hex_color(theme.get("secondary"), DEFAULT_THEME["secondary"])
        accent = normalize_hex_color(theme.get("accent"), DEFAULT_THEME["accent"])

        tenure_months = max(float(tenure_months or 1), 1.0)
        monthly_charges = max(float(monthly_charges or 0), 0.0)
        support_tickets = max(float(support_tickets or 0), 0.0)
        days_since_login = max(float(days_since_login or 0), 0.0)

        total_charges = round(monthly_charges * tenure_months, 2)
        monthly_avg_revenue = round(total_charges / tenure_months, 2)
        engagement_score = round(compute_engagement_score(days_since_login, support_tickets, tenure_months), 2)
        tenure_bin = compute_tenure_bin(tenure_months)
        clv_segment = compute_clv_segment(total_charges, clv_q1, clv_q2, clv_q3)

        sample = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "age": int(age),
                    "region": region,
                    "subscription_type": subscription_type,
                    "tenure_months": int(tenure_months),
                    "monthly_charges": monthly_charges,
                    "total_charges": total_charges,
                    "support_tickets": int(support_tickets),
                    "monthly_avg_revenue": monthly_avg_revenue,
                    "engagement_score": engagement_score,
                    "days_since_login": int(days_since_login),
                    "tenure_bin": tenure_bin,
                    "clv_segment": clv_segment,
                }
            ]
        )

        churn_probability = float(model.predict_proba(sample)[0, 1])
        risk_bucket = "High" if churn_probability >= 0.6 else "Medium" if churn_probability >= 0.35 else "Low"

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=churn_probability * 100,
                number={"suffix": "%", "font": {"size": 38, "color": "#eef3ff"}},
                title={"text": f"Predicted Churn Risk: {risk_bucket}"},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8fa3c9"},
                    "bar": {"color": accent},
                    "bgcolor": "rgba(20,33,61,0.5)",
                    "bordercolor": "rgba(127,153,214,0.4)",
                    "steps": [
                        {"range": [0, 35], "color": primary},
                        {"range": [35, 60], "color": secondary},
                        {"range": [60, 100], "color": accent},
                    ],
                },
            )
        )
        gauge.update_layout(
            height=320,
            margin={"l": 20, "r": 20, "t": 55, "b": 15},
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e7eeff", "family": "Avenir Next, Futura, Trebuchet MS, sans-serif"},
        )

        recommendation = (
            "Recommendation: enroll this customer in proactive retention outreach."
            if risk_bucket in {"High", "Medium"}
            else "Recommendation: maintain standard engagement cadence."
        )

        return html.Div(
            [
                dcc.Graph(figure=gauge, config={"displayModeBar": False}),
                html.P(
                    f"{recommendation} Prioritize support response and targeted incentives for rising risk profiles."
                ),
            ]
        )

    return app


if __name__ == "__main__":
    dash_app = build_app()
    dash_app.run(debug=True, host="127.0.0.1", port=8050)
