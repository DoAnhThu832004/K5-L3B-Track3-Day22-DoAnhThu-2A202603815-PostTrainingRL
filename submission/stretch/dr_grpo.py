"""Bonus S4: biến thể Dr. GRPO (GRPO bỏ hai nguồn thiên lệch).

So với GRPO ở rlvr/objectives.py:
1. Advantage chỉ trừ trung bình nhóm, không chia std. Chia std làm bài rất dễ hoặc rất khó
   (std nhỏ) được trọng số lớn hơn bài trung bình.
2. Loss của mỗi completion là tổng loss token chia cho một hằng số (độ dài tối đa), không chia
   cho độ dài của chính nó. Chia theo độ dài riêng làm completion sai mà dài bị phạt nhẹ đi.
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage = reward trừ trung bình nhóm."""
    return group_advantages(rewards, G, scale="none")[0]


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Trung bình theo completion của (tổng loss token được giữ / max_len)."""
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    aggregate_loss(per_token, mask, "grpo")  # dùng lại phần kiểm tra hình dạng, kiểu và mask
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len.")
    if not per_token:
        return 0.0
    totals = [math.fsum(v for v, m in zip(row, flags) if m) / max_len
              for row, flags in zip(per_token, mask)]
    return math.fsum(totals) / len(totals)
