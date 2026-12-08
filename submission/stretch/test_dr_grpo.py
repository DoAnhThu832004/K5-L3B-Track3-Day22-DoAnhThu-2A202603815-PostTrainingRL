"""Test bonus S4: các số kỳ vọng được tính tay, ghi ngay trong comment."""

import pytest

from dr_grpo import dr_grpo_advantages, dr_grpo_loss
from rlvr.objectives import aggregate_loss, group_advantages


def test_advantage_hand_example():
    # Bài khó [1,0,0,0]: mean = 0,25; std mẫu = sqrt((0,75² + 3·0,25²)/3) = 0,5.
    # Bài vừa [1,1,0,0]: mean = 0,5;  std mẫu = sqrt(4·0,5²/3) = 0,57735.
    rewards = [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    grpo, _ = group_advantages(rewards, 4)
    dr = dr_grpo_advantages(rewards, 4)
    # GRPO: 0,75/0,5001 và 0,5/0,57745.
    assert grpo[0] == pytest.approx(0.75 / 0.5001)
    assert grpo[4] == pytest.approx(0.865875430)
    # Dr. GRPO: chỉ trừ mean.
    assert dr == pytest.approx([0.75, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.5])


def test_loss_hand_example():
    # Completion A: 1 token loss -1. Completion B: 3 token loss 1. max_len = 4.
    losses, mask = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert aggregate_loss(losses, mask, "grpo") == pytest.approx(0.0)   # (-1 + 1) / 2
    assert aggregate_loss(losses, mask, "dapo") == pytest.approx(0.5)   # (-1 + 3) / 4
    assert dr_grpo_loss(losses, mask, 4) == pytest.approx(0.25)         # (-1/4 + 3/4) / 2


def test_no_length_bias():
    # Cùng loss mỗi token, completion dài gấp 3 đóng góp gấp 3 (GRPO coi như bằng nhau).
    short = dr_grpo_loss([[1.0]], [[1]], 4)
    long = dr_grpo_loss([[1.0, 1.0, 1.0]], [[1, 1, 1]], 4)
    assert (short, long) == (0.25, 0.75)


def test_mask_and_bad_input():
    assert dr_grpo_loss([[1.0, 5.0]], [[1, 0]], 4) == 0.25
    assert dr_grpo_loss([], [], 4) == 0.0
    for args in (([[1.0]], [[1]], 0), ([[1.0, 1.0]], [[1, 1]], 1), ([[1.0]], [[1, 1]], 4)):
        with pytest.raises(ValueError):
            dr_grpo_loss(*args)
