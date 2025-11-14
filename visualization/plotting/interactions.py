"""
Plotting utilities for visualizing higher-order feature interactions in a
text-interpretability web app.

Inputs are assumed to come from attribution utilities such as
`shapley_interactions(...)` or `banzhaf_interactions(...)`.
Outputs are Plotly Figure objects that can be rendered directly in Gradio/UI.
"""

import plotly.graph_objects as go
import numpy as np
from typing import List, Tuple, Dict

from .utils import format_feature_label, get_color_scale, create_legend


def plot_top_interactions(
    interactions: List[Tuple[Tuple[str, ...], float]],
    top_k: int = 10,
    order: int = 2,
    method: str = "shapley"
) -> go.Figure:
    """
    Visualize the top-k interactions as a bar chart.

    Args:
        interactions: List of interactions from shapley_interactions/banzhaf_interactions.
                      Each item is ((feature_name, ...), value).
        top_k: Number of top interactions to display.
        order: Interaction order (2 or 3).
        method: Attribution method label ("shapley" or "banzhaf").

    Returns:
        Plotly Figure.

    Example:
        # From attribution
        mobius = run_proxyspex(set_function, features, max_order=3)
        interactions = shapley_interactions(mobius, order=2, top_k=10)
        fig = plot_top_interactions(interactions, top_k=10, order=2, method="shapley")
    """
    if not interactions:
        return go.Figure().update_layout(
            title="No interactions available",
            template="plotly_white"
        )

    ranked = sorted(interactions, key=lambda item: abs(item[1]), reverse=True)[:top_k]
    labels = [
        format_feature_label(" · ".join(feats), max_length=40)
        for feats, _ in ranked
    ]
    values = [val for _, val in ranked]
    colors = ["#d73027" if v >= 0 else "#4575b4" for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors),
                text=[f"{v:.3f}" for v in values],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title=f"Top {len(labels)} order-{order} {method.title()} interactions",
        xaxis_title="Feature group",
        yaxis_title="Interaction value",
        template="plotly_white",
        hovermode="x unified",
        legend=create_legend(method, order),
    )
    return fig


def plot_interaction_network(
    features: List[str],
    interactions: List[Tuple[Tuple[str, ...], float]],
    threshold: float = 0.1
) -> go.Figure:
    """
    Visualize pairwise interactions as a network graph.

    Args:
        features: The full ordered feature list.
        interactions: Pairwise interactions [((feat_i, feat_j), value), ...].
        threshold: Only show interactions with absolute value greater than this threshold.

    Returns:
        Plotly Figure (network-style visualization).
    """
    if not interactions:
        return go.Figure().update_layout(
            title="No pairwise interactions available",
            template="plotly_white"
        )

    filtered = [
        item for item in interactions if abs(item[1]) >= threshold
    ]
    if not filtered:
        return go.Figure().update_layout(
            title=f"No interactions exceed threshold ({threshold})",
            template="plotly_white"
        )

    n = len(features)
    angles = np.linspace(0, 2 * np.pi, max(n, 1), endpoint=False)
    positions = {
        feat: (float(np.cos(theta)), float(np.sin(theta)))
        for feat, theta in zip(features, angles)
    }

    max_abs = max(abs(val) for _, val in filtered) or 1.0
    traces = []

    for (feat_a, feat_b), value in filtered:
        if feat_a not in positions or feat_b not in positions:
            continue
        (x0, y0), (x1, y1) = positions[feat_a], positions[feat_b]
        color = "#d73027" if value >= 0 else "#4575b4"
        width = 1 + 4 * abs(value) / max_abs
        label = f"{feat_a} <-> {feat_b}: {value:.3f}"
        traces.append(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color=color, width=width),
                hoverinfo="text",
                text=[label, label],
                showlegend=False,
            )
        )

    node_trace = go.Scatter(
        x=[positions[f][0] for f in features if f in positions],
        y=[positions[f][1] for f in features if f in positions],
        mode="markers+text",
        marker=dict(size=14, color="#4a4a4a", line=dict(width=2, color="#ffffff")),
        text=[format_feature_label(f, 18) for f in features if f in positions],
        textposition="bottom center",
        hoverinfo="text",
    )

    fig = go.Figure(data=traces + [node_trace])
    fig.update_layout(
        title="Pairwise interaction network",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        template="plotly_white",
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_interaction_matrix(
    features: List[str],
    interactions: List[Tuple[Tuple[int, int], float]]
) -> go.Figure:
    """
    Visualize pairwise interactions as a matrix heatmap.

    Args:
        features: Ordered feature list (labels for axes).
        interactions: List of ((i, j), value) where i/j are feature indices.

    Returns:
        Plotly Figure (heatmap).
    """
    n = len(features)
    if n == 0:
        return go.Figure().update_layout(
            title="Interaction matrix (no features)",
            template="plotly_white"
        )

    matrix = np.zeros((n, n), dtype=float)
    for (i, j), value in interactions:
        if 0 <= i < n and 0 <= j < n:
            matrix[i, j] = value
            matrix[j, i] = value

    heatmap = go.Heatmap(
        z=matrix,
        x=[format_feature_label(f, 18) for f in features],
        y=[format_feature_label(f, 18) for f in features],
        colorscale=get_color_scale("shapley"),
        colorbar=dict(title="Interaction value"),
        hovertemplate=" %{y} vs %{x}<br>value=%{z:.4f}<extra></extra>",
    )

    fig = go.Figure(data=[heatmap])
    fig.update_layout(
        title="Pairwise interaction matrix",
        xaxis=dict(side="top"),
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        margin=dict(l=80, r=20, t=80, b=80),
    )
    return fig


def plot_3rd_order_interactions(
    interactions: List[Tuple[Tuple[str, ...], float]],
    top_k: int = 5
) -> go.Figure:
    """
    Visualize third-order (triplet) interactions.

    Uses grouped or stacked bars to show the top-k triplets.

    Args:
        interactions: Triplet interactions [((f1, f2, f3), value), ...].
        top_k: Number of top triplets to plot.

    Returns:
        Plotly Figure.
    """
    if not interactions:
        return go.Figure().update_layout(
            title="No third-order interactions available",
            template="plotly_white"
        )

    ranked = sorted(interactions, key=lambda item: abs(item[1]), reverse=True)[:top_k]
    labels = [
        format_feature_label(" · ".join(feats), max_length=40)
        for feats, _ in ranked
    ]
    values = [val for _, val in ranked]
    colors = ["#d73027" if v >= 0 else "#4575b4" for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors),
                text=[f"{v:.3f}" for v in values],
                textposition="auto",
            )
        ]
    )

    fig.update_layout(
        title=f"Top {len(labels)} third-order interactions",
        xaxis_title="Feature triplet",
        yaxis_title="Interaction value",
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=100),
    )
    return fig
