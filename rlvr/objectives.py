"""Scalar exercises for grouped policy objectives."""

import math
import statistics


def _is_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sample_std(values) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_finite(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn.")
    if type(G) is not int or G <= 0 or len(rewards) % G:
        raise ValueError("G phải dương và chia hết độ dài rewards.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale không hợp lệ.")
    if not _is_finite(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn và không âm.")
    if not rewards:
        return [], 0.0

    batch_std = _sample_std(rewards) if scale == "batch" else 0.0
    advantages, zero_groups = [], 0
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        mean = statistics.mean(group)
        std = batch_std if scale == "batch" else _sample_std(group)
        zero_groups += std <= 1e-8
        denominator = 1.0 if scale == "none" else std + eps
        advantages.extend(float((r - mean) / denominator) if denominator else 0.0
                          for r in group)
    return advantages, zero_groups / (len(rewards) // G)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if eps_high is None:
        eps_high = eps_low
    if not all(_is_finite(v) for v in (ratio, adv, eps_low, eps_high)):
        raise ValueError("Tham số phải là số hữu hạn.")
    if ratio < 0 or eps_low < 0 or eps_high < 0:
        raise ValueError("ratio và epsilon không được âm.")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return float(-min(ratio * adv, clipped * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")
    kept = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Mỗi hàng phải trùng kích thước.")
        if not all(_is_finite(v) for v in losses):
            raise ValueError("Token loss phải là số hữu hạn.")
        if not all(type(m) is int and m in (0, 1) for m in flags):
            raise ValueError("mask chỉ gồm 0 hoặc 1.")
        kept.append([v for v, m in zip(losses, flags) if m])

    if loss_type == "grpo":
        means = [math.fsum(row) / len(row) if row else 0.0 for row in kept]
        return math.fsum(means) / len(means) if means else 0.0
    count = sum(len(row) for row in kept)
    return math.fsum(v for row in kept for v in row) / count if count else 0.0
