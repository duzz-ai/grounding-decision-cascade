"""Official GUI grounding benchmark loaders, scorers, and runner."""

from .datasets import (
    ALL_DATASETS,
    default_data_dir,
    eval_hit,
    is_point_in_polygon,
    load_benchmark,
    sample_stratified,
)

__all__ = [
    "ALL_DATASETS",
    "default_data_dir",
    "eval_hit",
    "is_point_in_polygon",
    "load_benchmark",
    "sample_stratified",
]
