"""In-cluster OSFT trainer for the network-operations-knowledge-assistant.

Produces an HF-format (safetensors) fine-tuned checkpoint of the served
base model from the SDG training data, and uploads it to the raw
(ungated) S4 checkpoint prefix. The promotion gate
(``packages/bootstrap`` ``checkpoint_sync``) — not this trainer — decides
whether a checkpoint is ever staged to the serving prefix and registered
in MLflow.
"""
