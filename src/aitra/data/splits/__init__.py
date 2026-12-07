"""Synthetic split-instruction data: (items, sentence) → SplitInstruction pairs.

Pipeline (docs/experiments/split-data-gen-plan.md):

1. ``items``      — receipt item lists (S2's synthetic receipts, or a dish list).
2. ``seeds``      — Phuoc's seed patterns + names: the only source of wording.
3. ``sample``     — fill a pattern; ``families`` computes the answer by code.
4. ``paraphrase`` — an open-weight model rewrites the filled sentence (GPU, milestone 2).
5. ``verify``     — keep a pair only if the sentence still means the computed answer.
6. ``generate``   — CLI writing JSONL + manifest under D:/AiTraData/synthetic/splits/.

``label_dsl`` converts Phuoc's short test labels to SplitInstruction.
"""
