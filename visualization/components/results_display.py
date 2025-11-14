"""
Results display components for the interpretability app.

What this module provides
-------------------------
- create_results_display(): builds a compact results area (tabs) containing:
    * Heatmap (Plotly)
    * Interactions (Plotly)
    * Inline Text Heatmap (HTML)
    * Interactions Table (DataFrame)
    * Meta payload (JSON)
  It returns a dict of Gradio components you can wire as outputs.

- update(figs, tables, meta, html=None): packs values for returning from
  event handlers (app.py) in the same order as the created components.

Data contracts (expected keys)
------------------------------
figs: Dict[str, go.Figure]
    - "heatmap": 1×N attribution heatmap (Plotly Figure)
    - "interactions": bar/network/etc. for interactions (Plotly Figure)

tables: Dict[str, Any]
    - "interactions": tabular interactions (list[dict] or pandas.DataFrame)
      columns suggested: ["feature(s)", "value", "order"]

meta: Dict
    - Arbitrary payload to help debugging or exporting, e.g.:
      {"model":"medium","method":"shapley","order":2,"top_k":10, ...}

html: Optional[str]
    - Inline text heatmap HTML (from create_interactive_text_heatmap)
"""

from typing import Dict, Any, Tuple, Optional
import gradio as gr


def create_results_display() -> Dict[str, gr.Component]:
    """
    Build the results UI (group of tabs) and return component handles.

    Returns:
        Dict with typed Gradio components:
        {
            "heatmap": gr.Plot,
            "interactions": gr.Plot,
            "text_html": gr.HTML,
            "table": gr.Dataframe,
            "meta": gr.JSON,
        }
    """
    with gr.Group():
        with gr.Tabs():
            with gr.Tab("Heatmap"):
                heatmap = gr.Plot(label="Token/Span Attributions")

            with gr.Tab("Interactions"):
                interactions = gr.Plot(label="Top Interactions")

            with gr.Tab("Text View"):
                text_html = gr.HTML(label="Inline Text Heatmap")

            with gr.Tab("Table"):
                table = gr.Dataframe(
                    headers=["feature(s)", "value", "order"],
                    datatype=["str", "number", "number"],
                    wrap=True,
                    label="Interactions (tabular)"
                )

            with gr.Tab("Meta"):
                meta = gr.JSON(label="Raw Payload / Debug")

    return {
        "heatmap": heatmap,
        "interactions": interactions,
        "text_html": text_html,
        "table": table,
        "meta": meta,
    }


def update(
    figs: Optional[Dict[str, Any]] = None,
    tables: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
    html: Optional[str] = None,
) -> Tuple[Any, Any, Any, Any, Any]:
    """
    Package values for returning from a Gradio event handler.

    Args:
        figs: dict with optional keys {"heatmap", "interactions"} -> Plotly Figures
        tables: dict with optional key {"interactions"} -> list[dict] | DataFrame
        meta: arbitrary dict to display in JSON tab
        html: HTML string for the inline text heatmap

    Returns:
        Tuple ordered as:
            (heatmap_value, interactions_value, text_html_value, table_value, meta_value)
        This matches the components returned by create_results_display().
    """
    figs = figs or {}
    tables = tables or {}
    return (
        figs.get("heatmap", None),
        figs.get("interactions", None),
        html or None,
        tables.get("interactions", None),
        meta or None,
    )
