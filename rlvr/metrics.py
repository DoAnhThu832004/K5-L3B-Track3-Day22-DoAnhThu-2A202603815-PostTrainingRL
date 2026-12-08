"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(type(v) is int for v in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 ≤ k ≤ n và 0 ≤ c ≤ n.")
    # math.comb trả 0 khi n - c < k.
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    if not a or not a.keys() == b.keys() == families.keys():
        raise ValueError("Ba dict phải có cùng tập ID và không rỗng.")
    if not all(isinstance(key, str) and key for key in a):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(type(v) in (int, float) and math.isfinite(v) for d in (a, b) for v in d.values()):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(isinstance(name, str) and name for name in families.values()):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if type(iters) is not int or iters <= 0 or type(seed) is not int:
        raise ValueError("iters phải là int dương, seed là int.")

    groups = {}
    for task_id in sorted(a):
        groups.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    strata = [groups[name] for name in sorted(groups)]
    total = len(a)
    rng = random.Random(seed)
    means = sorted(
        math.fsum(deltas[rng.randrange(len(deltas))]
                  for deltas in strata for _ in range(len(deltas))) / total
        for _ in range(iters)
    )
    point = math.fsum(delta for deltas in strata for delta in deltas) / total
    # Phân vị nearest-rank 2.5% và 97.5%, tính bằng số nguyên để tránh sai số float.
    lo, hi = (means[-(-permille * iters // 1000) - 1] for permille in (25, 975))
    return point, lo, hi


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("checkpoint", "family", "id"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"{key} phải là str khác rỗng.")
    for key in ("sample_idx", "length"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"{key} phải là int không âm.")
    for key in ("greedy", "formatted", "truncated"):
        if type(row.get(key)) is not bool:
            raise ValueError(f"{key} phải là bool.")
    if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
        raise ValueError("correct phải là 0 hoặc 1.")


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def _scores(pairs: list[list[dict]], k_list: list[int]) -> dict:
    """Tính các chỉ số cho một nhóm bài; mỗi phần tử của pairs là các dòng của một ID."""
    rows = [row for pair in pairs for row in pair]
    result = {}
    for k in k_list:
        values = []
        for pair in pairs:
            sampled = [row["correct"] for row in pair if not row["greedy"]]
            values.append(pass_at_k(len(sampled), sum(sampled), k))
        result[f"pass_at_{k}"] = _mean(values)
    result["greedy_accuracy"] = _mean(row["correct"] for row in rows if row["greedy"])
    result["format_rate"] = _mean(row["formatted"] for row in rows)
    result["truncation_rate"] = _mean(row["truncated"] for row in rows)
    result["mean_length"] = _mean(row["length"] for row in rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    k_list = list(k_list)
    if not all(type(k) is int and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải gồm các int dương không trùng.")
    pairs = {}
    for row in rows:
        _check_row(row)
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)

    checkpoints = {}
    for (checkpoint, _), pair in sorted(pairs.items()):
        sampled = sum(not row["greedy"] for row in pair)
        if len({row["family"] for row in pair}) != 1:
            raise ValueError("Một ID chỉ thuộc một họ.")
        if len(pair) - sampled != 1 or sampled < 1:
            raise ValueError("Mỗi ID cần đúng một greedy và ít nhất một mẫu thường.")
        if len({row["sample_idx"] for row in pair}) != len(pair):
            raise ValueError("sample_idx bị trùng.")
        if any(k > sampled for k in k_list):
            raise ValueError("k lớn hơn số mẫu thường.")
        checkpoints.setdefault(checkpoint, []).append(pair)

    result = {}
    for checkpoint, group in checkpoints.items():
        families = {}
        for pair in group:
            families.setdefault(pair[0]["family"], []).append(pair)
        result[checkpoint] = _scores(group, k_list) | {
            "by_family": {name: _scores(families[name], k_list) for name in sorted(families)}
        }
    return result
