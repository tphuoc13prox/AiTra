"""Receipt reader: Qwen2-VL-2B (+ optional LoRA adapter) reads a receipt photo into ``aitra.schema.Receipt``.

Plan: docs/experiments/reader-ft-plan.md. Decision: docs/adr/0001-reader-approach.md.
"""

import os

# Amendment 2026-12-10b: every reader run is offline. The pinned revision is in the local HF cache, and a
# network drop must not break a night run. Set here, before huggingface_hub/transformers are imported.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
