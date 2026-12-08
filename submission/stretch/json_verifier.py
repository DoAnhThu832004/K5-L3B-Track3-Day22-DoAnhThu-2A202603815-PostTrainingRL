"""Bonus S3: verifier cho đầu ra JSON dạng {"net_quantity": 12}.

Hợp đồng: cả câu trả lời (bỏ whitespace hai đầu) là đúng một object JSON, có đúng một khóa
`net_quantity`, giá trị là số nguyên JSON. Mọi trường hợp khác nhận 0 điểm.
"""

import json
import re

FIELD = "net_quantity"
_INTEGER = re.compile(r"0|-?[1-9][0-9]*")


def _unique_keys(pairs):
    # json.loads mặc định giữ giá trị cuối khi trùng khóa, nên phải tự chặn.
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("Khóa bị trùng.")
    return dict(pairs)


def _canonical_int(literal):
    if not _INTEGER.fullmatch(literal):  # chặn -0
        raise ValueError("Số nguyên không chuẩn.")
    return int(literal)


def _reject_constant(name):
    raise ValueError(f"Không nhận {name}.")


def parse_net_quantity(text) -> int | None:
    """Trả giá trị net_quantity, hoặc None nếu sai hợp đồng."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_unique_keys,
                           parse_int=_canonical_int, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {FIELD}:
        return None
    number = value[FIELD]
    # type(...) is int loại cả bool (True là int trong Python) lẫn float và chuỗi.
    return number if type(number) is int else None


def verify_json(text, answer, truncated: bool = False) -> float:
    """1.0 khi JSON đúng hợp đồng, không bị cắt và giá trị khớp answer."""
    if truncated is not False or not isinstance(answer, str) or not _INTEGER.fullmatch(answer):
        return 0.0
    number = parse_net_quantity(text)
    return float(number is not None and str(number) == answer)
