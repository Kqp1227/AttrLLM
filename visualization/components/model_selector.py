"""
Gradio widget builders for the interpretability app.

This module provides small UI factory functions:
- create_model_selector: dropdown for selecting a model size/name.
- create_feature_level_selector: radio control for feature granularity (word/sentence/paragraph).
- create_attribution_method_toggle: radio control for attribution method (Shapley/Banzhaf).
"""

import gradio as gr
from typing import List


def create_model_selector() -> gr.Dropdown:
    """
    Create a dropdown for model selection.

    Usage:
        models = list_models()  # from loader/models.py (optional API)
    """
    return gr.Dropdown(
        choices=["small", "medium", "large"],
        value="medium",
        label="Model Size",
        interactive=True,
        elem_id="model-selector",
    )


def create_feature_level_selector() -> gr.Radio:
    """Create the feature granularity selector."""
    return gr.Radio(
        choices=["word", "sentence", "paragraph"],
        value="sentence",
        label="Feature Level",
        interactive=True,
    )


def create_attribution_method_toggle() -> gr.Radio:
    """Create the attribution method toggle."""
    return gr.Radio(
        choices=["shapley", "banzhaf"],
        value="shapley",
        label="Attribution Method",
        interactive=True,
    )
