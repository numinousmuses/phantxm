"""Phantxm model compiler: splits any open-weight HF dense model into server & client bundles."""

from .splitter import LinearOpSpec, ModelSplitPlan, plan_model_split
from .builder import build_bundle

__all__ = ["LinearOpSpec", "ModelSplitPlan", "plan_model_split", "build_bundle"]
