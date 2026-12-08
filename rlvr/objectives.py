"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite(value) -> bool:
    """Số thực hữu hạn, không nhận bool."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _sample_std(values) -> float:
    """Std mẫu (chia N - 1); một phần tử cho 0."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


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
    # Pseudo-code
    # 1. Kiểm tra miền tham số -> ValueError. rewards rỗng -> ([], 0.0).
    # 2. Nếu scale="batch": batch_std = std mẫu (n - 1) của toàn bộ rewards.
    # 3. Với mỗi nhóm G phần tử liên tiếp:
    #        mean_g, std_g = trung bình và std mẫu của nhóm
    #        nếu std (theo scale) <= 1e-8: đếm là nhóm zero-std
    #        mẫu số: group -> std_g + eps, batch -> batch_std + eps, none -> 1
    #        advantage_i = (r_i - mean_g) / mẫu số   (mẫu số = 0 -> 0)
    # 4. return (advantages, số nhóm zero-std / số nhóm)
    if not isinstance(rewards, (list, tuple)) or not all(_is_finite(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int dương")
    if len(rewards) % G:
        raise ValueError("Độ dài rewards phải là bội của G")
    if not _is_finite(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn và không âm")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là group, batch hoặc none")
    if not rewards:
        return [], 0.0
    batch_std = _sample_std(rewards) if scale == "batch" else None
    advantages, zero_std = [], 0
    n_groups = len(rewards) // G
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        mean = sum(group) / G
        group_std = _sample_std(group)
        std = batch_std if scale == "batch" else group_std
        if std <= 1e-8:
            zero_std += 1
        denom = 1.0 if scale == "none" else std + eps
        advantages.extend(0.0 if denom == 0 else (r - mean) / denom for r in group)
    return advantages, zero_std / n_groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError. eps_high None -> dùng eps_low.
    # 2. clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    # 3. return -min(ratio * adv, clipped * adv)
    if not _is_finite(ratio) or ratio < 0:
        raise ValueError("ratio phải hữu hạn, không âm")
    if not _is_finite(adv):
        raise ValueError("adv phải hữu hạn")
    if not _is_finite(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải hữu hạn, không âm")
    if eps_high is None:
        eps_high = eps_low
    if not _is_finite(eps_high) or eps_high < 0:
        raise ValueError("eps_high phải hữu hạn, không âm")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return -min(ratio * adv, clipped * adv)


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
    # Pseudo-code
    # 1. Kiểm tra hình dạng, kiểu, mask chỉ 0/1, loss_type -> ValueError.
    # 2. kept_i = các token loss của completion i có mask = 1
    # 3. grpo: trung bình mỗi completion (rỗng -> 0), rồi trung bình các completion
    #    dapo: tổng mọi token giữ lại / tổng số token giữ lại (0 token -> 0.0)
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo")
    if not isinstance(per_token, (list, tuple)) or not isinstance(mask, (list, tuple)) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng")
    kept_rows = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, (list, tuple)) or not isinstance(flags, (list, tuple)) or len(losses) != len(flags):
            raise ValueError("Mỗi hàng loss và mask phải cùng độ dài")
        if not all(_is_finite(v) for v in losses):
            raise ValueError("Token loss phải là số hữu hạn")
        if not all(type(f) is int and f in (0, 1) for f in flags):
            raise ValueError("mask chỉ gồm int 0 hoặc 1")
        kept_rows.append([v for v, f in zip(losses, flags) if f == 1])
    if not kept_rows:
        return 0.0
    if loss_type == "grpo":
        return sum(sum(row) / len(row) if row else 0.0 for row in kept_rows) / len(kept_rows)
    count = sum(len(row) for row in kept_rows)
    return sum(sum(row) for row in kept_rows) / count if count else 0.0
