# defines lightweight data contracts for the visualization layer
# of a text-interpretability web app.

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Literal

@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    model_size: Literal["small", "medium", "large"]
    feature_level: Literal["word", "sentence", "paragraph"]
    attribution_method: Literal["shapley", "banzhaf"]
    interaction_order: int = 2  # 2 or 3
    top_k_interactions: int = 10

@dataclass
class AttributionData:
    """Data received from the attribution module."""
    features: List[str]  # Tokenized features in order
    marginal_values: Dict[str, float]  # Mapping: feature -> marginal attribution value
    interactions: List[Tuple[Tuple[str, ...], float]]  # List of ((feature,...), value)
    method: Literal["shapley", "banzhaf"]  # Attribution method used

@dataclass
class ExampleData:
    """Example record used by the app."""
    dataset: str
    ex_id: str
    context: str
    prompt: str
    correct_answer: str
    model_answer: Optional[str] = None

@dataclass
class ComputationProgress:
    """Progress information for long-running computations."""
    current_step: int
    total_steps: int
    message: str
    percentage: float
