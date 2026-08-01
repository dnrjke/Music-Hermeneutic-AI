"""§10-f — **안 읽은 수치 전수 점검.** 선언은 HANDOFF §20에 잠겨 있다.

## 왜

주석자 지적 — *"`H_x`처럼 만들어진 수치도 미검증한 것들은 싹 해봐야 할 수 있음."*
전수 조사에서 **`predictor.py` 밖에서 아무도 안 읽는 키**가 나왔다:

    B_ceiling · B_mode_collapse · H_x_hi · lens_index · sigma
    H_w_norm · S      ← report_bundle만 읽는다 (판정에 안 씀)

**`H_w_norm`이 걸린다.** `predictor.py:611-613`이 직접 적어 뒀다 —

> *"`H_w`/천장이 0에 붙으면 혼합이 붕괴한 것이고 **그때 `B`는 「분포가
> 바뀌었나」가 아니라 「최빈값이 바뀌었나」를 잰다**"*

`B`는 [M-22]가 정한 (d) 층 **주 트리거**이고 §8-r 이래 모든 언급 규칙이 그 위에
서 있다. **전제가 확인된 적이 없다.**

## 예측 (HANDOFF §20)

    BU  천장·관문   0 ≤ H_w ≤ ceiling · H_w_norm ∈ [0,1] · B ≥ 0 · B ≤ B_ceiling
                   **각 위반율 < 5%**   ([M-43] 형태)
    BV  본         **언급 자리가 붕괴 지점에 몰려 있지 않다** —
                   §8-r 언급 시각의 H_w_norm 중앙 ≥ 전체 중앙 × 0.8
    BW  대조·포화   B / B_ceiling 중앙 < 0.5
    BX  보고만     S · H_x_hi · lens_index · sigma 상태

## 점검이지 수리가 아니다

어긋난 것이 나오면 **적고 멈춘다.** 고치는 것은 다음 선언이다 ([D-13]).

용법:

    python src/unread.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CURVES = OUT / "predictor"

VIOLATION_MAX = 0.05      # BU. 선언에 잠김
BV_RATIO = 0.8            # BV. 선언에 잠김
BW_MAX = 0.5              # BW. 선언에 잠김
LENS_MAIN = "L_spectral"  # §8-r 언급이 선 렌즈 (citation.LENS). BV 대조용


def relations(d) -> dict:
    """BU — **이론 관계 넷.** 각각 유한한 자리에서만 센다 ([D-19])."""
    out = {}
    hw, ceil = d["H_w"], d["H_w_ceiling"]
    hwn, B, bc = d["H_w_norm"], d["B"], d["B_ceiling"]

    def frac(mask_ok, cond):
        n = int(mask_ok.sum())
        return {"n": n, "n_violate": int((mask_ok & ~cond).sum()),
                "frac": round(float((mask_ok & ~cond).sum() / max(n, 1)), 5)}

    ok = np.isfinite(hw) & np.isfinite(ceil)
    out["0 <= H_w <= ceiling"] = frac(ok, (hw >= -1e-6) & (hw <= ceil + 1e-6))
    ok = np.isfinite(hwn)
    out["H_w_norm in [0,1]"] = frac(ok, (hwn >= -1e-6) & (hwn <= 1 + 1e-6))
    ok = np.isfinite(B)
    out["B >= 0"] = frac(ok, B >= -1e-6)
    ok = np.isfinite(B) & np.isfinite(bc)
    out["B <= B_ceiling"] = frac(ok, B <= bc + 1e-6)
    return out


def load(p: Path) -> dict | None:
    d = np.load(p, allow_pickle=True)
    need = ("H_w", "H_w_ceiling", "H_w_norm", "B", "B_ceiling",
            "B_mode_collapse", "times", "S", "H_x_hi", "H_x", "H_x_lo")
    if any(k not in d for k in need):
        return None
    out = {k: np.asarray(d[k], dtype=np.float64).ravel() for k in need}
    out["lens_index"] = d["lens_index"] if "lens_index" in d else None
    out["sigma"] = float(d["sigma"]) if "sigma" in d else None
    return out


def score_bu(rows: list[dict]) -> dict:
    keys = list(rows[0]["rel"])
    agg = {}
    for k in keys:
        nv = sum(r["rel"][k]["n_violate"] for r in rows)
        n = sum(r["rel"][k]["n"] for r in rows)
        worst = max(rows, key=lambda r: r["rel"][k]["frac"])
        agg[k] = {"n": n, "n_violate": nv,
                  "frac": round(nv / max(n, 1), 5),
                  "worst_curve": worst["key"],
                  "worst_frac": worst["rel"][k]["frac"]}
    bad = [k for k, v in agg.items() if v["frac"] >= VIOLATION_MAX]
    return {"relations": agg, "threshold": VIOLATION_MAX, "violated": bad,
            "rule": f"네 관계 각각 위반율 < {VIOLATION_MAX:.0%}",
            "verdict": ("성립" if not bad else
                        "불성립 — 눈금 문제다 ([M-43]). 그 관계를 쓰는 항목은 판정 불가")}


def score_bv(rows: list[dict], grad: dict) -> dict:
    """BV — **언급 자리의 `H_w_norm`이 전체보다 낮지 않은가.**"""
    men_v, all_v, per = [], [], {}
    for r in rows:
        if r["scale"] != "frame" or r["lens"] != LENS_MAIN:
            continue
        g = grad.get(r["track"])
        if not g or "mentions" not in g:
            continue
        t, hwn = r["d"]["times"], r["d"]["H_w_norm"]
        ok = np.isfinite(hwn)
        if ok.sum() < 100:
            continue
        mt = np.array([m["t"] for m in g["mentions"]], dtype=float)
        idx = np.searchsorted(t, mt).clip(0, len(t) - 1)
        v = hwn[idx]
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        per[r["track"]] = {"n_mentions": int(len(v)),
                           "median_at_mentions": round(float(np.median(v)), 4),
                           "median_all": round(float(np.median(hwn[ok])), 4)}
        men_v.append(v)
        all_v.append(hwn[ok])
    if not men_v:
        return {"undecidable": "언급과 곡선을 못 맞췄다 [D-19]"}
    m_med = float(np.median(np.concatenate(men_v)))
    a_med = float(np.median(np.concatenate(all_v)))
    ratio = m_med / a_med if a_med > 1e-12 else float("nan")
    return {"lens": LENS_MAIN, "per_track": per,
            "median_at_mentions": round(m_med, 4),
            "median_all": round(a_med, 4), "ratio": round(ratio, 4),
            "threshold": BV_RATIO,
            "rule": f"언급 자리 H_w_norm 중앙 ≥ 전체 중앙 × {BV_RATIO} (풀링)",
            "verdict": ("성립" if ratio >= BV_RATIO else
                        "불성립 — 언급은 「해석 갱신」이 아니라 「최빈값 이동」이다. "
                        "관측은 남기고 해석 줄을 고친다 [D-24]")}


def score_bw(rows: list[dict]) -> dict:
    vals, per = [], {}
    for r in rows:
        B, bc = r["d"]["B"], r["d"]["B_ceiling"]
        ok = np.isfinite(B) & np.isfinite(bc) & (bc > 1e-9)
        if ok.sum() < 30:
            continue
        v = B[ok] / bc[ok]
        per[r["key"]] = round(float(np.median(v)), 4)
        vals.append(v)
    if not vals:
        return {"undecidable": "쓸 곡선이 없다 [D-19]"}
    med = float(np.median(np.concatenate(vals)))
    pv = np.array(list(per.values()))
    return {"pooled_median": round(med, 4), "threshold": BW_MAX,
            "per_curve_median_range": [round(float(pv.min()), 4),
                                       round(float(pv.max()), 4)],
            "n_curves": len(per),
            "rule": f"B / B_ceiling 중앙 < {BW_MAX}",
            "verdict": ("성립" if med < BW_MAX else
                        "불성립 — B가 천장에 붙었다. 사다리 위쪽이 천장을 잰다")}


def score_bx(rows: list[dict]) -> dict:
    """BX — 보고만. **[M-43] 검산을 각각에.**"""
    S = np.concatenate([r["d"]["S"][np.isfinite(r["d"]["S"])] for r in rows])
    hi_eq = []
    for r in rows:
        d = r["d"]
        ok = np.isfinite(d["H_x_hi"]) & np.isfinite(d["H_w"]) & np.isfinite(d["H_x_lo"])
        if ok.sum():
            hi_eq.append(float(np.max(np.abs(d["H_x_hi"][ok]
                                             - (d["H_w"][ok] + d["H_x_lo"][ok])))))
    sig = sorted({r["d"]["sigma"] for r in rows if r["d"]["sigma"] is not None})
    li = [r["key"] for r in rows if r["d"]["lens_index"] is None]
    return {
        "S": {"n": int(len(S)), "median": round(float(np.median(S)), 4),
              "range": [round(float(S.min()), 3), round(float(S.max()), 3)],
              "frac_negative": round(float((S < 0).mean()), 4),
              "note": "[M-22]가 트리거에서 뺀 축. **온전성만 본다** — "
                      "−log p는 밀도라 음수가 정상이다"},
        "H_x_hi": {"max_abs_diff_from_Hw_plus_lo": round(float(max(hi_eq)), 9)
                   if hi_eq else None,
                   "note": "**= H_w + H_x_lo 항등식.** 독립 정보가 없다 (§10-d 확인)"},
        "sigma": {"distinct_values": len(sig),
                  "range": [round(min(sig), 5), round(max(sig), 5)] if sig else None,
                  "note": "렌즈별 보정값. 곡선 안에서는 상수여야 한다"},
        "lens_index": {"n_curves_missing": len(li), "note": "메타데이터"},
        "status": "**보고만.** 판정에 안 쓴다 (HANDOFF §20)"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§10-f 안 읽은 수치 전수 점검")
    ap.add_argument("--json", default="unread.json")
    args = ap.parse_args()

    print("§10-f — 안 읽은 수치 전수 점검. 선언은 HANDOFF §20\n")
    print("⚠ **점검이지 수리가 아니다** — 어긋난 것이 나오면 적고 멈춘다 ([D-13])")
    print("⚠ BU → BV → BW 순. BX는 보고만\n")

    grad = json.loads((OUT / "gradient.json").read_text("utf-8"))["track"]
    rows = []
    for p in sorted(CURVES.glob("*.npz")):
        try:
            track, scale, lens = p.stem.split("__")
        except ValueError:
            continue
        d = load(p)
        if d is None:
            continue
        rows.append({"key": p.stem, "track": track, "scale": scale,
                     "lens": lens, "d": d, "rel": relations(d)})
    print(f"곡선 {len(rows)}개\n")

    bu = score_bu(rows)
    print(f"━━ BU (천장·관문) → **{bu['verdict']}**")
    for k, v in bu["relations"].items():
        print(f"   {k:24} 위반 {v['frac']:8.4%}  (n = {v['n']:,}"
              f" · 최악 곡선 {v['worst_frac']:.2%})")

    doc = {"declared": "HANDOFF §20", "n_curves": len(rows), "BU": bu}
    if not bu["verdict"].startswith("성립"):
        doc["BV"] = doc["BW"] = {"undecidable": "BU 불성립 [M-43]"}
        doc["BX"] = score_bx(rows)
        OUT.mkdir(exist_ok=True)
        (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                                default=float), encoding="utf-8")
        print("\nBU가 죽었다 — BV·BW 판정 불가")
        print(f"\n→ out/{args.json}")
        return

    bv = score_bv(rows, grad)
    print(f"\n━━ BV (본) → **{bv.get('verdict', bv.get('undecidable'))}**")
    if "ratio" in bv:
        print(f"   언급 자리 중앙 {bv['median_at_mentions']:.4f} vs 전체 중앙 "
              f"{bv['median_all']:.4f} → 비 {bv['ratio']:.4f} (문턱 {BV_RATIO})")
        for tr, v in bv["per_track"].items():
            print(f"   {tr[:28]:30} 언급 {v['median_at_mentions']:.4f} "
                  f"/ 전체 {v['median_all']:.4f}  (n = {v['n_mentions']})")

    bw = score_bw(rows)
    print(f"\n━━ BW (대조·포화) → **{bw.get('verdict', bw.get('undecidable'))}**")
    if "pooled_median" in bw:
        print(f"   B / B_ceiling 풀링 중앙 {bw['pooled_median']:.4f} "
              f"(문턱 {BW_MAX}) · 곡선별 중앙 범위 "
              f"[{bw['per_curve_median_range'][0]:.4f}, "
              f"{bw['per_curve_median_range'][1]:.4f}]")

    bx = score_bx(rows)
    print("\n━━ BX (보고만)")
    print(f"   S            중앙 {bx['S']['median']:+.4f} · 범위 {bx['S']['range']} "
          f"· 음수 {bx['S']['frac_negative']:.1%}")
    print(f"   H_x_hi       |H_x_hi − (H_w + H_x_lo)| 최대 "
          f"{bx['H_x_hi']['max_abs_diff_from_Hw_plus_lo']:.2e}  ← 항등식")
    print(f"   sigma        고유값 {bx['sigma']['distinct_values']}종 "
          f"· 범위 {bx['sigma']['range']}")
    print("   ⚠ **판정에 안 쓴다**")

    doc.update({"BV": bv, "BW": bw, "BX": bx})
    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
