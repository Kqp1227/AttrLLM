"""
Utilities to render attribution visualizations for a text-interpretability web app.
Uses Plotly for heatmaps and inline HTML for text-based visualizations.
"""

import plotly.graph_objects as go
import numpy as np
from html import escape
from typing import List, Dict, Optional, Tuple

try:  # optional dependencies for SHAP heatmap rendering
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None  # type: ignore

try:  # matplotlib is required to capture SHAP plots
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover
    plt = None  # type: ignore

from .utils import get_color_scale, format_feature_label


def create_attribution_heatmap(
    features: List[str],
    attributions: Dict[str, float],
    method: str = "shapley",
    title: Optional[str] = None
) -> go.Figure:
    """
    Create a feature-level attribution heatmap.

    Args:
        features: Ordered feature list (from mask_text or tokenizer).
        attributions: Mapping from feature -> attribution value
                      (e.g., from mobius_to_shapley/banzhaf).
        method: "shapley" or "banzhaf" (used in the caption/labeling).
        title: Optional chart title.

    Returns:
        A Plotly Figure object.

    Example:
        attrs = compute_attributions(model, context, answer, "shapley")
        fig = create_attribution_heatmap(attrs["features"], attrs["values"], "shapley")
    """
    values = np.array([attributions.get(f, 0.0) for f in features], dtype=float)

    if shap is not None and plt is not None:
        explanation = shap.Explanation(
            values=np.array([values]),
            base_values=np.zeros(1),
            data=np.array([features], dtype=object),
            feature_names=features,
        )
        try:
            fig, ax = plt.subplots(
                figsize=(4, max(4, len(features) * 0.25)),
                constrained_layout=True,
            )
            shap.plots.heatmap(explanation, show=False, ax=ax)
            fig.canvas.draw()
            image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)

            plotly_fig = go.Figure(go.Image(z=image))
            plotly_fig.update_xaxes(visible=False)
            plotly_fig.update_yaxes(visible=False)
            plotly_fig.update_layout(
                title=title or f"{method.title()} token attributions (SHAP heatmap)",
                margin=dict(l=0, r=0, t=60, b=0),
            )
            return plotly_fig
        except ValueError:
            plt.close("all")

    order = np.argsort(-np.abs(values))
    sorted_features = [features[i] for i in order]
    sorted_values = values[order]

    max_abs = float(np.max(np.abs(sorted_values))) if sorted_values.size else 1.0
    max_abs = max(max_abs, 1e-6)
    colorscale = get_color_scale("shapley" if method == "shapley" else method)

    heatmap = go.Heatmap(
        z=sorted_values[:, None],
        x=["Attribution"],
        y=[format_feature_label(f, max_length=30) for f in sorted_features],
        colorscale=colorscale,
        zmid=0.0,
        zmin=-max_abs,
        zmax=max_abs,
        colorbar=dict(title=f"{method.title()} value"),
        hovertemplate="%{y}<br>%{x}: %{z:.4f}<extra></extra>",
        showscale=True,
        text=[f"{v:.3f}" for v in sorted_values],
        texttemplate="%{text}",
        textfont={"color": "black"},
    )

    fig = go.Figure(data=[heatmap])
    fig.update_layout(
        title=title or f"{method.title()} token attributions",
        xaxis=dict(showticklabels=False),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=120, r=40, t=60, b=40),
        height=max(300, 20 * len(sorted_features)),
    )
    return fig


def create_interactive_text_heatmap(
    text: str,
    feature_spans: List[Tuple[int, int]],  # [(start, end), ...]
    attributions: List[float],
    method: str = "shapley"
) -> str:
    """
    Create an interactive inline text heatmap (HTML).

    Hovering over spans shows exact attribution values.

    Args:
        text: The original source text.
        feature_spans: Character spans for features in the original text
                       (e.g., from MaskingInfo).
        attributions: Attribution values aligned with feature_spans.
        method: Attribution method label ("shapley" or "banzhaf").

    Returns:
        An HTML string that can be displayed directly in Gradio or a web view.
    """
    if len(feature_spans) != len(attributions):
        raise ValueError("feature_spans and attributions must have the same length")

    max_abs = max((abs(v) for v in attributions), default=0.0)
    max_abs = max_abs or 1.0

    def value_to_rgba(value: float) -> str:
        norm = value / max_abs
        intensity = min(1.0, abs(norm))
        alpha = 0.15 + 0.6 * intensity
        if norm >= 0:
            base = (220, 57, 18)  # reddish
        else:
            base = (30, 136, 229)  # bluish
        return f"rgba({base[0]}, {base[1]}, {base[2]}, {alpha:.3f})"

    parts: List[str] = [
        '<div class="text-heatmap" style="line-height:1.6; font-family:inherit;">'
    ]
    cursor = 0
    text_len = len(text)

    for (start, end), value in zip(feature_spans, attributions):
        start = max(0, min(text_len, start))
        end = max(start, min(text_len, end))
        if cursor < start:
            parts.append(escape(text[cursor:start]))
        highlight = escape(text[start:end]) or "&nbsp;"
        color = value_to_rgba(value)
        tooltip = escape(f"{method.title()} attribution: {value:.4f}")
        parts.append(
            f'<span title="{tooltip}" style="background-color:{color}; padding:0 2px;">{highlight}</span>'
        )
        cursor = end

    if cursor < text_len:
        parts.append(escape(text[cursor:]))

    parts.append("</div>")
    return "".join(parts)


def normalize_attributions(
    attributions: Dict[str, float],
    method: str = "minmax"
) -> Dict[str, float]:
    """
    Normalize attribution values for visualization.

    Args:
        attributions: Raw attribution dict {feature: value}.
        method: Normalization mode: "minmax" or "zscore".

    Returns:
        A dict with normalized values using the same keys as the input.
    """
    if not attributions:
        return {}

    values = np.array(list(attributions.values()), dtype=float)

    if method == "zscore":
        mean = float(values.mean())
        std = float(values.std())
        if std == 0:
            std = 1.0
        normalized = (values - mean) / std
    else:  # default to min-max
        v_min = float(values.min())
        v_max = float(values.max())
        if v_max - v_min == 0:
            normalized = np.zeros_like(values)
        else:
            normalized = (values - v_min) / (v_max - v_min)
            normalized = normalized * 2 - 1  # center at 0 for diverging scales

    return {key: float(val) for key, val in zip(attributions.keys(), normalized)}
