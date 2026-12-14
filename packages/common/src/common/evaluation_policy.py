"""Versioned comparison profiles shared by evaluation and promotion."""

# The canonical RAGAS metric set, in canonical order. Single home on
# purpose: the pipeline compile validates deployment metric-subset
# overlays against it, and the evals scorer/gate freeze the subset into
# the manifest and bind the evidence to exactly this set. evals.composite
# re-exports it under the same name.
RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

# Metrics every valid subset must keep: the promotion policy's absolute
# checks index them unconditionally (comparison_gate._absolute_checks,
# bootstrap ABSOLUTE_CHECKS), so a subset dropping one would crash the
# gate with a KeyError after hours of scoring instead of being rejected
# at compile/preflight time.
REQUIRED_RAGAS_METRICS = ("faithfulness",)

STRICT_RUBRIC = "noka-three-way-v1"
DEMO_RUBRIC = "noka-three-way-demo-v2"
RUBRICS = {"strict": STRICT_RUBRIC, "demo": DEMO_RUBRIC}
COMPOSITE_FLOORS = {STRICT_RUBRIC: 0.70, DEMO_RUBRIC: 0.45}
