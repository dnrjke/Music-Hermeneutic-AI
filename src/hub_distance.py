"""§10-p — **거리를 겨냥한 hub 조작.** 선언은 HANDOFF §30에 잠겨 있다.

## 무엇이 남았나

§10-o는 *"순서를 깨면 배율이 오른다"*를 세웠다. **그런데 두 surrogate 다 전역
순서를 깬다** — *"어느 거리의 순서를 쓰는가"*는 안 물었다.

## 계기 — 국소 순열

    단위 벡터를 크기 `W` 블록으로 나누고 **블록 안에서만** 순열한다
      → 거리 < W 의 순서는 **깨지고**, 거리 > W 의 순서는 **보존된다**
      → W = N 이면 §10-o의 `unit_shuffle`과 같다 (CK의 자기 정합 검사)

`Δ(W)`가 어디서 멎는가 — 멎는 자리가 **이 통계가 실제로 쓰는 거리**다.

**파형을 안 만든다.** `X0`의 순열이라 log-mel 재계산이 없다 — §10-l의 비용
전부가 그것이었으므로 이 판은 싸다.

## 예측 (HANDOFF §30)

    CK  관문      W=N이 §10-o와 0.02 안에서 일치 · 잡음 셀은 **뺀다** · 12칸 이상
    CL  본        Δ(W)가 W에 단조 증가 — 셀별 Spearman > 0, 부호 검정 p < 0.05
    CM  본 2      전역 Δ의 절반에 닿는 W½가 존재하고 W½ < N — 12칸 이상
    CN  보고만    W½의 초 단위 · 190 s와의 거리

⚠ **누적 곡선이다** — 블록의 **순서**는 보존되므로 `Δ(W)`는 *"거리 < W를
깼을 때"*이지 *"거리 W만 깼을 때"*가 아니다.

용법:

    python src/hub_distance.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hub_diagnosis as hd         # noqa: E402
import hub_scale as hs             # noqa: E402
import hub_retrial as hr           # noqa: E402
import multirate as mr             # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

W_SWEEP = (2, 4, 8, 16, 32, 64, 128)    # + 전역(N). 선언에 잠김
K_SWEEP = (3, 5, 10, 20)                # §10-k~§10-o와 **같은 칸**
JUDGE_SCALE = "beat"
N_DRAW = 50
N_NULLSEED = 20
IQR_FRAC = 3.0
MIN_KEPT = 12                           # [L-53] — 셀 배제 하한
AGREE_TOL = 0.02                        # CK ① 자기 정합
HALF = 0.5                              # CM — 전역 Δ의 절반
SEED0 = 20260801


def local_shuffle(X: np.ndarray, W: int, rng) -> np.ndarray:
    """**블록 안에서만** 순열. `W >= len(X)`면 전역 순열과 같다."""
    n = len(X)
    idx = np.arange(n)
    for a in range(0, n, W):
        b = min(a + W, n)
        idx[a:b] = rng.permutation(idx[a:b])
    return X[idx]


def run_track(path: Path, device: str) -> dict:
    built = mr.build_track(path, device=device, scales=[JUDGE_SCALE])
    s = built.get(JUDGE_SCALE)
    if s is None:
        return {}
    y = hs.load_full(path)
    X0 = hs.fold(hd.logmel(y, hd.FMAX), np.asarray(s.edges, dtype=float))
    n = len(X0)
    widths = [w for w in W_SWEEP if w < n] + [n]
    per_k = {}
    for k in K_SWEEP:
        g0 = hs.gini_ratio(X0, k, seed=SEED0)
        if g0 is None:
            continue
        noise = [hs.gini_ratio(X0, k, seed=SEED0 + 500 + j)
                 for j in range(N_NULLSEED)]
        row = {"original": g0["ratio"], "n_units": n,
               "unit_s": round(float(s.unit_s), 4),
               "original_null_sd": float(np.std(
                   [g["ratio"] for g in noise if g is not None], ddof=1)),
               "by_W": {}}
        for w in widths:
            rng = np.random.default_rng(SEED0 + 13 * w)
            v = []
            for j in range(N_DRAW):
                g = hs.gini_ratio(local_shuffle(X0, w, rng), k, seed=SEED0 + 7 + j)
                if g is not None:
                    v.append(g["ratio"])
            if v:
                row["by_W"][str(w)] = {
                    "median": float(np.median(v)),
                    "iqr": float(np.subtract(*np.percentile(v, [75, 25]))),
                    "delta": float(np.median(v)) - g0["ratio"],
                    "n": len(v), "global": bool(w == n)}
        per_k[str(k)] = row
    return {"n_units": n, "unit_s": round(float(s.unit_s), 4),
            "widths": widths, "by_k": per_k}


# ─────────────────────────────────────────────────────────── 채점

def cells(doc: dict, keep: set | None = None):
    for tr, per in doc.items():
        for k, row in per.get("by_k", {}).items():
            if keep is not None and (tr, k) not in keep:
                continue
            yield tr, k, row


def score_ck(doc: dict, prev: dict) -> dict:
    """CK — 자기 정합 + 잡음. **[L-53]대로 못 넘은 셀은 뺀다.**"""
    rows, keep = {}, []
    for tr, k, row in cells(doc):
        g = row["by_W"].get(str(row["n_units"]))
        if g is None:
            continue
        ref = None
        pk = prev.get("track", {}).get(tr, {}).get(JUDGE_SCALE, {}).get("by_k", {})
        if k in pk and pk[k].get("unit_shuffle"):
            ref = float(np.median(pk[k]["unit_shuffle"])) - pk[k]["original"]
        agree = abs(g["delta"] - ref) if ref is not None else None
        # ⚠ **잡음 한계는 「재려는 효과의 척도」에서 받는다** (§10-q 수정).
        #    첫 판본은 **모든 `W`의 IQR 중 최솟값**을 썼는데, `W`=2는 설계상
        #    거의 안 움직이는 조건이라(Δ ≈ −0.0003) 그 IQR은 효과의 척도가
        #    아니다. 그 탓에 16셀 전부가 관문에서 죽었다. 척도는 **전역 조건**이다.
        lim = g["iqr"] / IQR_FRAC if g["iqr"] > 0 else 0.0
        ok = (row["original_null_sd"] < lim
              and (agree is None or agree <= AGREE_TOL))
        rows[f"{tr[:20]}/k={k}"] = {
            "global_delta": round(g["delta"], 4),
            "prev_unit_shuffle_delta": None if ref is None else round(ref, 4),
            "agree": None if agree is None else round(agree, 4),
            "null_sd": round(row["original_null_sd"], 5),
            "limit": round(lim, 5), "ok": bool(ok)}
        if ok:
            keep.append((tr, k))
    if not rows:
        return {"undecidable": "셀이 없다 [D-19]"}
    return {"per_cell": rows, "n_cells": len(rows), "n_kept": len(keep),
            "kept": [f"{t}|{k}" for t, k in keep],
            "excluded": [c for c, v in rows.items() if not v["ok"]],
            "min_kept": MIN_KEPT, "agree_tol": AGREE_TOL,
            "rule": f"W=N이 §10-o와 {AGREE_TOL} 안에서 일치 · null sd < IQR/"
                    f"{IQR_FRAC:g} · 남는 셀 {MIN_KEPT}칸 이상",
            "verdict": ("성립" if len(keep) >= MIN_KEPT else
                        "불성립 — 아래 전부 판정 불가")}


def score_cl(doc: dict, keep: set) -> dict:
    from scipy.stats import binomtest, spearmanr

    rhos = {}
    for tr, k, row in cells(doc, keep):
        ws = sorted(int(w) for w in row["by_W"])
        ds = [row["by_W"][str(w)]["delta"] for w in ws]
        if len(ws) < 4:
            continue
        rhos[f"{tr[:20]}/k={k}"] = round(float(spearmanr(ws, ds).statistic), 4)
    if not rhos:
        return {"undecidable": "셀이 없다 [D-19]"}
    pos = sum(1 for v in rhos.values() if v > 0)
    p = float(binomtest(pos, len(rhos), 0.5, alternative="greater").pvalue)
    return {"per_cell": rhos, "n_positive": pos, "n": len(rhos),
            "sign_test_p": round(p, 6),
            "median_rho": round(float(np.median(list(rhos.values()))), 4),
            "rule": "셀별 Spearman(W, Δ) > 0, 부호 검정 p < 0.05",
            "verdict": ("성립" if p < 0.05 else
                        "불성립 — 거리와 무관하다. 이 통계는 거리를 안 쓴다")}


def score_cm(doc: dict, keep: set) -> dict:
    rows, found = {}, 0
    for tr, k, row in cells(doc, keep):
        n = row["n_units"]
        gd = row["by_W"][str(n)]["delta"]
        ws = sorted(int(w) for w in row["by_W"])
        half = None
        for w in ws:
            if w < n and row["by_W"][str(w)]["delta"] >= HALF * gd:
                half = w
                break
        rows[f"{tr[:20]}/k={k}"] = {
            "global_delta": round(gd, 4), "W_half": half,
            "W_half_s": None if half is None else round(half * row["unit_s"], 2),
            "n_units": n}
        found += half is not None
    if not rows:
        return {"undecidable": "셀이 없다 [D-19]"}
    hs_ = [v["W_half_s"] for v in rows.values() if v["W_half_s"] is not None]
    return {"per_cell": rows, "n_found": found, "n": len(rows),
            "min_kept": MIN_KEPT,
            "W_half_s_median": round(float(np.median(hs_)), 2) if hs_ else None,
            "W_half_s_range": [round(min(hs_), 2), round(max(hs_), 2)] if hs_ else None,
            "rule": f"전역 Δ의 {HALF:g}에 닿는 W½ < N 인 셀이 {MIN_KEPT}칸 이상",
            "verdict": ("성립" if found >= MIN_KEPT else
                        "불성립 — 끝까지 자란다. 특성 거리가 없고 전역 순서를 쓴다")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§10-p 거리를 겨냥한 hub 조작")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prev", default="hub_retrial2.json")
    ap.add_argument("--json", default="hub_distance.json")
    args = ap.parse_args()

    print("§10-p — 거리를 겨냥한 hub 조작. 선언은 HANDOFF §30\n")
    print("⚠ 국소 순열 — 블록 **안에서만** 섞는다. W=N이면 §10-o의 unit_shuffle")
    print(f"⚠ W 스윕 {list(W_SWEEP)} + 전역 · k {list(K_SWEEP)} · 판정 {JUDGE_SCALE}")
    print("⚠ **누적 곡선이다** — 「거리 < W를 깼을 때」이지 「거리 W만」이 아니다")
    print("⚠ 주석의 190 s는 스윕 밖이고 **판정에 안 쓴다** (선언 §30)\n")

    prev = json.loads((OUT / args.prev).read_text(encoding="utf-8"))
    doc = {}
    for p in mr.target_paths(None):
        doc[p.stem] = run_track(p, args.device)
        r = doc[p.stem]
        print(f"▸ {p.stem[:30]:32}{r.get('n_units', 0)}u × {r.get('unit_s', 0):.2f}s "
              f"· W {r.get('widths')}")

    ck = score_ck(doc, prev)
    print(f"\n━━ CK (관문) → **{ck.get('verdict', ck.get('undecidable'))}**")
    if "n_kept" in ck:
        print(f"   남은 셀 {ck['n_kept']}/{ck['n_cells']} (하한 {ck['min_kept']}) "
              f"· 뺀 셀 {ck['excluded'] or '없음'}")
        ag = [v["agree"] for v in ck["per_cell"].values() if v["agree"] is not None]
        if ag:
            print(f"   §10-o 자기 정합 |Δ 차| 최대 {max(ag):.4f} (허용 {AGREE_TOL})")

    res = {"declared": "HANDOFF §30", "W_sweep": list(W_SWEEP),
           "k_sweep": list(K_SWEEP), "n_draw": N_DRAW,
           "judge_scale": JUDGE_SCALE, "track": doc, "CK": ck}

    if not ck.get("verdict", "").startswith("성립"):
        res["CL"] = res["CM"] = {"undecidable": "CK 불성립"}
    else:
        keep = {tuple(x.split("|")) for x in ck["kept"]}
        cl = score_cl(doc, keep)
        print(f"\n━━ CL (본) → **{cl.get('verdict', cl.get('undecidable'))}**")
        if "sign_test_p" in cl:
            print(f"   Spearman(W, Δ) > 0 인 셀 {cl['n_positive']}/{cl['n']} "
                  f"· 부호 검정 p = {cl['sign_test_p']:.3g} "
                  f"· ρ 중앙 {cl['median_rho']:+.4f}")
        cm = score_cm(doc, keep)
        print(f"\n━━ CM (본 2 · 특성 거리) → **{cm.get('verdict', cm.get('undecidable'))}**")
        if "n_found" in cm:
            print(f"   W½ < N 인 셀 {cm['n_found']}/{cm['n']} (하한 {cm['min_kept']})")
            if cm["W_half_s_median"] is not None:
                print(f"   **W½ 중앙 {cm['W_half_s_median']:.2f} s** "
                      f"· 범위 {cm['W_half_s_range']} s")
        res.update({"CL": cl, "CM": cm})

        print("\n━━ CN (보고만) — Δ(W) 곡선, k=5")
        for tr, per in doc.items():
            row = per.get("by_k", {}).get("5")
            if not row:
                continue
            ws = sorted(int(w) for w in row["by_W"])
            print(f"   {tr[:24]:26} " + " ".join(
                f"{w}:{row['by_W'][str(w)]['delta']:+.3f}" for w in ws))
        print("   ⚠ 190 s는 스윕 밖이다 — **판정에 안 쓴다**")
        res["CN"] = {"status": "**보고만.** 190 s는 스윕 밖 (선언 §30)"}

    (OUT / args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
