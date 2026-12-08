"""Test bonus S3."""

import pytest

from json_verifier import verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity":-24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
])
def test_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    # Khóa trùng: json.loads mặc định sẽ lấy giá trị cuối và chấm nhầm là đúng.
    ('{"net_quantity": 9, "net_quantity": 12}', "12"),
    ('{"net_quantity": 12, "net_quantity": 12}', "12"),
    # Bool: True == 1 trong Python.
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
    # Sai giá trị hoặc sai kiểu.
    ('{"net_quantity": 13}', "12"),
    ('{"net_quantity": "12"}', "12"),
    ('{"net_quantity": 12.0}', "12"),
    ('{"net_quantity": 1.2e1}', "12"),
    ('{"net_quantity": null}', "12"),
    ('{"net_quantity": [12]}', "12"),
    ('{"net_quantity": NaN}', "12"),
    ('{"net_quantity": -0}', "0"),
    # Sai cấu trúc.
    ('{"quantity": 12}', "12"),
    ('{"net_quantity": 12, "note": "ok"}', "12"),
    ('[{"net_quantity": 12}]', "12"),
    ('Kết quả: {"net_quantity": 12}', "12"),
    ('{"net_quantity": 12} {"net_quantity": 12}', "12"),
    ('```json\n{"net_quantity": 12}\n```', "12"),
    ('{"net_quantity": 012}', "12"),
    ('{"net_quantity": 12', "12"),
    ("12", "12"),
])
def test_rejects_invalid(text, answer):
    assert verify_json(text, answer) == 0.0


def test_rejects_truncated_and_bad_arguments():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
