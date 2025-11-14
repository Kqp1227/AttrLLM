import os
from pathlib import Path
from typing import Dict, Any, List, Tuple

_DEFAULT_GRADIO_DIR = Path(os.environ.get("GRADIO_TEMP_DIR", Path.cwd() / ".gradio_tmp"))
os.environ.setdefault("GRADIO_TEMP_DIR", str(_DEFAULT_GRADIO_DIR))
_DEFAULT_GRADIO_DIR.mkdir(parents=True, exist_ok=True)

import gradio as gr

from .components.model_selector import (
    create_model_selector,
    create_feature_level_selector,
    create_attribution_method_toggle,
)
from .components.example_browser import create_dataset_selector, create_example_browser
from .components.results_display import create_results_display, update
from .plotting.heatmap import (
    create_attribution_heatmap,
    create_interactive_text_heatmap,
)
from .plotting.interactions import (
    plot_top_interactions,
    plot_interaction_network,
    plot_interaction_matrix,
    plot_3rd_order_interactions,
)

# backend API imports
try:
    from ..loader.data import (
        get_example_by_id,
        get_result_by_id,
        get_examples,
        list_datasets,
    )
    from ..loader.models import get_model
    from ..attribution.masker import get_masker, mask_text
    from ..attribution.proxyspex import run_proxyspex
    from ..attribution.utils import (
        mobius_to_shapley,
        shapley_interactions,
        mobius_to_banzhaf,
        banzhaf_interactions,
    )
except Exception:  # pragma: no cover - optional at runtime
    get_example_by_id = None
    get_result_by_id = None
    get_examples = None
    list_datasets = None
    get_model = None
    get_masker = None
    mask_text = None
    run_proxyspex = None
    mobius_to_shapley = None
    shapley_interactions = None
    mobius_to_banzhaf = None
    banzhaf_interactions = None


def on_select_example(dataset, ex_id, model_size, order, method):
    """
    Public mode handler: load a precomputed example and render figures.

    Args:
        dataset (str): dataset name
        ex_id (str): example id
        model_size (str): "small" | "medium" | "large"
        order (int): interaction order (2 or 3)
        method (str): "shapley" | "banzhaf"

    Returns:
        tuple: (context, prompt, correct_answer, heatmap_fig, interactions_fig)
    """
    ex = get_example_by_id(dataset, ex_id)
    result = get_result_by_id(model_size, dataset, ex_id)  # precomputed payload
    payload = result[method]  # expected keys: {marginals, interactions_2/3, features, ...}

    heat = create_attribution_heatmap(payload["features"], payload["marginals"], method)
    inter = plot_top_interactions(payload[f"interactions_{order}"], order=order, method=method)
    return ex["context"], ex["prompt"], ex["correct_answer"], heat, inter


def on_click_compute(context, prompt, correct_answer, model_size, level, method, order, progress=gr.Progress()):
    """
    Developer mode handler: compute attributions live and render figures.

    Args:
        context (str): input context
        prompt (str): prompt text
        correct_answer (str): reference/target answer (if used by scoring)
        model_size (str): "small" | "medium" | "large"
        level (str): "word" | "sentence" | "paragraph"
        method (str): "shapley" | "banzhaf"
        order (int): interaction order (2 or 3)
        progress (gr.Progress): Gradio progress reporter

    Returns:
        tuple: ("", heatmap_fig, interactions_fig)
               (optionally also return raw payload for caching)
    """
    model = get_model(model_size)
    masker = get_masker(level)
    features, spans = mask_text(context, masker)

    # Define the set function for ProxySPEX (use score_continuation internally).
    def set_function(S):
        ...
    mobius = run_proxyspex(set_function, features, max_order=max(2, order), progress_cb=progress)

    if method == "shapley":
        marg = mobius_to_shapley(mobius)
        inters = shapley_interactions(mobius, order=order)
    else:
        marg = mobius_to_banzhaf(mobius)
        inters = banzhaf_interactions(mobius, order=order)

    heat = create_attribution_heatmap(features, marg, method)
    inter = plot_top_interactions(inters, order=order, method=method)
    return "", heat, inter  # optionally also return raw payload for caching


# ---------------------------------------------------------------------------
# Demo helpers (used to quickly validate visualization components locally)
# ---------------------------------------------------------------------------

_DEMO_TEXT = "The quick brown fox jumps over the lazy dog in a sunny meadow."
_DEMO_FEATURES = ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "in", "a", "sunny", "meadow"]
_DEMO_SPANS = [
    (0, 3), (4, 9), (10, 15), (16, 19), (20, 25), (26, 30), (31, 34),
    (35, 39), (40, 43), (44, 46), (47, 48), (49, 54), (55, 61)
]
_DEMO_ATTRIBUTIONS: Dict[str, Dict[str, float]] = {
    "shapley": {
        "The": -0.04,
        "quick": 0.18,
        "brown": 0.12,
        "fox": 0.27,
        "jumps": 0.15,
        "over": 0.05,
        "the": -0.02,
        "lazy": -0.11,
        "dog": -0.07,
        "in": 0.03,
        "a": 0.02,
        "sunny": 0.09,
        "meadow": 0.21,
    }
}
_DEMO_ATTRIBUTIONS["banzhaf"] = {
    token: round(value * 0.8, 3)
    for token, value in _DEMO_ATTRIBUTIONS["shapley"].items()
}

_DEMO_INTERACTIONS_2: List[Tuple[Tuple[str, ...], float]] = [
    (("quick", "fox"), 0.24),
    (("fox", "jumps"), 0.19),
    (("sunny", "meadow"), 0.22),
    (("lazy", "dog"), -0.17),
    (("the", "lazy"), -0.12),
]

_DEMO_INTERACTIONS_3: List[Tuple[Tuple[str, ...], float]] = [
    (("quick", "brown", "fox"), 0.28),
    (("fox", "jumps", "over"), 0.18),
    (("sunny", "meadow", "dog"), 0.11),
    (("the", "lazy", "dog"), -0.21),
]

_DEMO_INTERACTION_MATRIX: List[Tuple[Tuple[int, int], float]] = [
    ((1, 3), 0.23),
    ((3, 4), 0.17),
    ((7, 8), -0.18),
    ((11, 12), 0.2),
    ((2, 5), 0.09),
]

_DEMO_DATASETS = {
    "squad_demo": [
        [
            "The quick brown fox jumps over the lazy dog.",
            "Who jumps over the dog?",
            "The quick brown fox",
        ],
        [
            "AttrLLM explains attributions for large language models.",
            "What does AttrLLM explain?",
            "Attributions",
        ],
    ],
    "truthfulqa_demo": [
        [
            "Water boils at 100 degrees Celsius at sea level.",
            "At what temperature does water boil?",
            "100 degrees Celsius",
        ]
    ],
}


def _demo_interactions_table(data: List[Tuple[Tuple[str, ...], float]]) -> List[Dict[str, Any]]:
    return [
        {
            "feature(s)": " · ".join(feats),
            "value": round(value, 4),
            "order": len(feats),
        }
        for feats, value in data
    ]


def _render_demo(method: str = "shapley", order: int = 2):
    method = (method or "shapley").lower()
    order = int(order or 2)
    attributions = _DEMO_ATTRIBUTIONS.get(method, _DEMO_ATTRIBUTIONS["shapley"])
    interactions = _DEMO_INTERACTIONS_3 if order == 3 else _DEMO_INTERACTIONS_2

    heatmap_fig = create_attribution_heatmap(_DEMO_FEATURES, attributions, method)
    interactions_fig = plot_top_interactions(interactions, order=order, method=method)
    text_html = create_interactive_text_heatmap(
        _DEMO_TEXT,
        _DEMO_SPANS,
        [attributions[token] for token in _DEMO_FEATURES],
        method=method,
    )

    meta = {
        "method": method,
        "order": order,
        "feature_count": len(_DEMO_FEATURES),
    }

    return update(
        figs={"heatmap": heatmap_fig, "interactions": interactions_fig},
        tables={"interactions": _demo_interactions_table(interactions)},
        meta=meta,
        html=text_html,
    )


def _render_additional_plots(method: str = "shapley", order: int = 2):
    pairwise = _DEMO_INTERACTIONS_2
    return (
        plot_interaction_network(_DEMO_FEATURES, pairwise, threshold=0.05),
        plot_interaction_matrix(_DEMO_FEATURES, _DEMO_INTERACTION_MATRIX),
        plot_3rd_order_interactions(_DEMO_INTERACTIONS_3, top_k=4),
    )


def _available_datasets() -> List[str]:
    if list_datasets is not None:
        try:
            datasets = list_datasets()
            if datasets:
                return datasets
        except Exception:
            pass
    return list(_DEMO_DATASETS.keys())


def _format_examples(records: List[Dict[str, Any]]) -> List[List[str]]:
    formatted = []
    for rec in records:
        formatted.append([
            rec.get("context", ""),
            rec.get("prompt", ""),
            rec.get("correct_answer")
            or rec.get("answer")
            or rec.get("target")
            or "",
        ])
    return formatted


def _load_examples(dataset_name: str):
    if get_examples is not None:
        try:
            records = get_examples(dataset_name, n=10)
            formatted = _format_examples(records)
            if formatted:
                return formatted
        except KeyError:
            pass
        except Exception:
            pass
    return _DEMO_DATASETS.get(dataset_name, [])


def build_demo_app() -> gr.Blocks:
    datasets = _available_datasets()
    default_dataset = datasets[0] if datasets else "demo"

    with gr.Blocks(title="AttrLLM Visualization Demo") as demo:
        gr.Markdown(
            "## AttrLLM Visualization Demo\n"
            "Use the controls below to preview the attribution widgets before wiring real backends."
        )

        with gr.Row():
            with gr.Column(scale=1):
                dataset_selector = create_dataset_selector()
                dataset_selector.choices = [(d, d) for d in datasets]
                dataset_selector.value = default_dataset

                example_browser = create_example_browser()
            with gr.Column(scale=1):
                model_selector = create_model_selector()
                feature_level_selector = create_feature_level_selector()
                method_toggle = create_attribution_method_toggle()
                order_radio = gr.Radio(
                    choices=[2, 3],
                    value=2,
                    label="Interaction Order",
                    interactive=True,
                )

        dataset_selector.change(
            fn=_load_examples,
            inputs=dataset_selector,
            outputs=example_browser,
        )
        demo.load(
            fn=_load_examples,
            inputs=[dataset_selector],
            outputs=[example_browser],
        )

        render_button = gr.Button("Render Demo Visuals", variant="primary")

        outputs = create_results_display()
        extra_network = gr.Plot(label="Interaction Network (demo)")
        extra_matrix = gr.Plot(label="Interaction Matrix (demo)")
        extra_triplets = gr.Plot(label="3rd-order Interactions (demo)")

        render_button.click(
            fn=_render_demo,
            inputs=[method_toggle, order_radio],
            outputs=[
                outputs["heatmap"],
                outputs["interactions"],
                outputs["text_html"],
                outputs["table"],
                outputs["meta"],
            ],
        )

        render_button.click(
            fn=_render_additional_plots,
            inputs=[method_toggle, order_radio],
            outputs=[extra_network, extra_matrix, extra_triplets],
        )

    return demo


def launch_demo(**kwargs):
    demo = build_demo_app()
    demo.launch(**kwargs)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    launch_demo(server_name="0.0.0.0", server_port=port, show_error=True)
