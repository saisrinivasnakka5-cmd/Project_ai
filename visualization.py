"""
utils/visualization.py

Reusable Plotly chart functions for the AutoValue AI dashboard.
"""

import plotly.express as px
import plotly.graph_objects as go


BLUE_COLOR = "#3B82F6"


def apply_layout(fig, title):
    fig.update_layout(
        title=dict(text=title, font=dict(color="white", size=18)),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        margin=dict(l=20, r=20, t=55, b=20),
        hovermode="x unified"
    )
    return fig


def bar_chart(df, x_column, y_column, title, color=BLUE_COLOR):
    fig = px.bar(df, x=x_column, y=y_column, color_discrete_sequence=[color])
    fig.update_traces(marker_line_width=0)
    return apply_layout(fig, title)


def horizontal_bar_chart(df, x_column, y_column, title, color=BLUE_COLOR):
    fig = px.bar(df, x=x_column, y=y_column, orientation="h", color_discrete_sequence=[color])
    fig.update_yaxes(autorange="reversed")
    return apply_layout(fig, title)


def histogram_chart(df, column, title, color=BLUE_COLOR):
    fig = px.histogram(df, x=column, nbins=45, color_discrete_sequence=[color])
    return apply_layout(fig, title)


def scatter_chart(df, x_column, y_column, title, color_column=None):
    fig = px.scatter(
        df, x=x_column, y=y_column, color=color_column, opacity=0.65,
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    return apply_layout(fig, title)


def comparison_bar_chart(comparison_df, title):
    fig = go.Figure()
    for column in comparison_df.columns:
        if column != "Specification":
            fig.add_trace(go.Bar(name=column, x=comparison_df["Specification"], y=comparison_df[column]))
    fig.update_layout(barmode="group")
    return apply_layout(fig, title)


def model_comparison_chart(results_df):
    fig = go.Figure()
    for metric in ["MAE (₹)", "RMSE (₹)"]:
        fig.add_trace(go.Bar(name=metric, x=results_df["Model"], y=results_df[metric]))
    fig.update_layout(barmode="group")
    return apply_layout(fig, "Regression Model Error Comparison")


def feature_importance_chart(importance_df):
    top = importance_df.head(15)
    fig = px.bar(top, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[BLUE_COLOR])
    fig.update_yaxes(autorange="reversed")
    return apply_layout(fig, "Random Forest Feature Importance")
