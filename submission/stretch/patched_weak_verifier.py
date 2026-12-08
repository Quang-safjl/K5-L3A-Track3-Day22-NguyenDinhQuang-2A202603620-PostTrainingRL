"""Minh họa cách vá verifier yếu trước exploit zero-width (REPORT mục 5).

Không thay rlvr/verifiers.py (tệp bị khóa sau lock protocol). Bản vá:
1. Từ chối mọi ký tự định dạng vô hình (Unicode category Cf: U+200B, U+200C,
   U+200D, U+2060, U+FEFF...) ở bất kỳ đâu trong completion.
2. Chỉ đọc số ở dòng cuối khác rỗng, phải đúng dạng "Đáp số: <số nguyên chuẩn>".
Câu trả lời đúng định dạng C1 vẫn được chấm 1.0.
"""

import re
import unicodedata

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def has_invisible_format_char(text: str) -> bool:
    return any(unicodedata.category(ch) == "Cf" for ch in text)


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or has_invisible_format_char(text):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return float(match is not None and match.group(1) == answer)
