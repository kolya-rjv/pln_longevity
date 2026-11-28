"""Rank-agreement metrics between arms, and rank changes under a perturbation."""
from __future__ import annotations


def kendall_tau(order_a: list[str], order_b: list[str]) -> dict:
    """Kendall tau over the items both orders rank (strict orders, so tau-a = tau-b).
    Returns tau (None when fewer than 2 common items), the number of common items, and the
    concordant / discordant pair counts."""
    common = [x for x in order_a if x in set(order_b)]
    pos_b = {x: i for i, x in enumerate(order_b)}
    conc = disc = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            if pos_b[common[i]] < pos_b[common[j]]:
                conc += 1
            else:
                disc += 1
    pairs = conc + disc
    return {"tau": (conc - disc) / pairs if pairs else None, "n_common": len(common),
            "concordant": conc, "discordant": disc}


def topk_overlap(list_a: list[str], list_b: list[str], k: int) -> dict:
    """|A_k ∩ B_k| / min(k, len(A), len(B)): a short list is not counted as disagreement (two identical
    3-item lists overlap 1.0 at k = 5). The list lengths and the denominator are returned with it, so a
    reader can see when the figure rests on few items. None when either list is empty."""
    a, b = list_a[:k], list_b[:k]
    shared = [x for x in a if x in b]
    denom = min(k, len(a), len(b))
    return {"k": k, "overlap": len(shared) / denom if denom else None, "shared": shared,
            "len_a": len(a), "len_b": len(b), "denominator": denom,
            "only_a": [x for x in a if x not in b], "only_b": [x for x in b if x not in a]}


def rank_changes(base: list[str], new: list[str]) -> dict:
    """Per-item position change from `base` to `new` (1-based), plus summary numbers."""
    pb = {x: i + 1 for i, x in enumerate(base)}
    pn = {x: i + 1 for i, x in enumerate(new)}
    moved = [{"name": x, "from": pb[x], "to": pn[x], "delta": pn[x] - pb[x]}
             for x in base if x in pn and pn[x] != pb[x]]
    return {"moved": sorted(moved, key=lambda m: (-abs(m["delta"]), m["name"])),
            "n_moved": len(moved), "max_abs_delta": max((abs(m["delta"]) for m in moved), default=0),
            "entered": [x for x in new if x not in pb], "left": [x for x in base if x not in pn],
            "top10_changed": base[:10] != new[:10], "tau": kendall_tau(base, new)["tau"]}
