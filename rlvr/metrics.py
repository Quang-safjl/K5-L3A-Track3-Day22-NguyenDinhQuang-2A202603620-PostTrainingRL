"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_finite(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_int(value, low=0) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= low


def _check_row(row):
    """Kiểm schema một dòng completion đã chấm."""
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict")
    for key in ("checkpoint", "family", "id"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"{key} phải là str khác rỗng")
    for key in ("greedy", "formatted", "truncated"):
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool")
    if not _is_int(row.get("sample_idx")):
        raise ValueError("sample_idx phải là int không âm")
    if not _is_int(row.get("length")):
        raise ValueError("length phải là int không âm")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    for value, name in ((n, "n"), (c, "c"), (k, "k")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là int")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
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
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng")
    if not all(isinstance(i, str) and i for i in ids):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_finite(a[i]) and _is_finite(b[i]) for i in ids):
        raise ValueError("a, b phải chứa số hữu hạn")
    if not all(isinstance(families[i], str) and families[i] for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters phải là int dương")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed phải là int")
    delta = {i: a[i] - b[i] for i in ids}
    strata: dict[str, list[str]] = {}
    for i in sorted(ids):
        strata.setdefault(families[i], []).append(i)
    groups = [[delta[i] for i in strata[f]] for f in sorted(strata)]
    total = len(ids)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for values in groups:
            m = len(values)
            for _ in range(m):
                acc += values[rng.randrange(m)]
        means.append(acc / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    point = sum(delta[i] for i in sorted(ids)) / total
    return point, lo, hi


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
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    k_list = tuple(k_list) if isinstance(k_list, (list, tuple)) else None
    if not k_list or len(set(k_list)) != len(k_list) or not all(
            not isinstance(k, bool) and isinstance(k, int) and k >= 1 for k in k_list):
        raise ValueError("k_list phải là dãy int dương duy nhất")
    if not rows:
        return {}
    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        _check_row(row)
        key = (row["checkpoint"], row["id"])
        pair = pairs.setdefault(key, {"family": row["family"], "sampled": [], "greedy": [], "idx": set()})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ")
        if row["sample_idx"] in pair["idx"]:
            raise ValueError(f"Trùng sample_idx cho {key}")
        pair["idx"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "sampled"].append(row)
    for key, pair in pairs.items():
        if len(pair["greedy"]) != 1 or not pair["sampled"]:
            raise ValueError(f"{key} cần đúng một greedy và ít nhất một mẫu thường")
        if max(k_list) > len(pair["sampled"]):
            raise ValueError(f"k lớn hơn số mẫu thường của {key}")

    def block(selected):
        all_rows = [r for pair in selected for r in pair["sampled"] + pair["greedy"]]
        out = {}
        for k in k_list:
            out[f"pass_at_{k}"] = sum(
                pass_at_k(len(p["sampled"]), sum(r["correct"] for r in p["sampled"]), k)
                for p in selected) / len(selected)
        out["greedy_accuracy"] = sum(p["greedy"][0]["correct"] for p in selected) / len(selected)
        out["format_rate"] = sum(r["formatted"] for r in all_rows) / len(all_rows)
        out["truncation_rate"] = sum(r["truncated"] for r in all_rows) / len(all_rows)
        out["mean_length"] = sum(r["length"] for r in all_rows) / len(all_rows)
        return out

    result = {}
    for checkpoint in sorted({c for c, _ in pairs}):
        selected = [pairs[key] for key in sorted(pairs) if key[0] == checkpoint]
        summary = block(selected)
        summary["by_family"] = {
            family: block([p for p in selected if p["family"] == family])
            for family in sorted({p["family"] for p in selected})
        }
        result[checkpoint] = summary
    return result
