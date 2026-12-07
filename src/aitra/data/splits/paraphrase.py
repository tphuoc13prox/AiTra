"""Stage 2: paraphrase a filled seed sentence with a local open-weight model.

Only the prompt builder lives here for now. The model runner (transformers + bitsandbytes NF4,
batched generation) is written in milestone 2, after the plan review and the download OK.

The instruction below is a prompt, not training data. The style examples shown to the model are
Phuoc's own seed patterns (filled), so the wording the model imitates is Phuoc's. Only the model's
output (open-weight text) can enter the training set, and only after ``verify``.
"""

from __future__ import annotations

PARAPHRASE_INSTRUCTION = (
    "Bạn viết lại một câu tiếng Việt mà một người gõ vào app chia tiền sau bữa ăn với bạn bè. "
    "Viết lại theo cách nói tự nhiên khác (văn nói, có thể viết tắt, có thể chen tiếng Anh như "
    "người Việt hay nói), nhưng PHẢI giữ nguyên ý nghĩa: ai ăn/uống món nào, ai trả cho ai, số "
    "lượng, ai chia phần còn lại. Giữ nguyên tên người, các con số và cách gọi tên món. Không thêm "
    "người, món hay số mới. Chỉ trả về đúng một câu, không giải thích."
)


def paraphrase_messages(sentence: str, style_examples: list[str]) -> list[dict[str, str]]:
    """Chat messages for one paraphrase. ``style_examples`` are filled seed patterns by Phuoc."""
    system = PARAPHRASE_INSTRUCTION
    if style_examples:
        system += "\nVí dụ về cách người dùng hay viết:\n" + "\n".join(f"- {s}" for s in style_examples)
    return [{"role": "system", "content": system}, {"role": "user", "content": sentence}]
