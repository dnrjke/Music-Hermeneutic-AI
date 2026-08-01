"""§10-c — **`H_x`를 읽는다.** 선언은 HANDOFF §16에 잠겨 있다.

## [M-22]가 적어 둔 것

> *"`H_w`와 `H_x`의 괴리를 명시 출력으로 삼는다 — `H_w` 높음 + `H_x` 낮음 =
> 「출처는 모호하나 다음은 확신」 = **진짜 유예** 상태."*

곡선은 2026-07-30부터 npz에 있는데 **한 번도 안 읽었다.**

## ⚠ 먼저: 상하한이 목적을 달성 못 하고 있었다

`H_x`는 상위 k 위 **ELK 근사**이고 이것은 참 엔트로피의 **하한**이다. 성분이
**하나뿐일 때조차** 참값보다 `D/2·log(e/2)`만큼 아래에 앉는다. 그런데 `H_x_lo`는
**참 엔트로피의 바닥**(`D/2·log(2πeσ²)`)이다. **비교 가능한 양이 아니었다** —
그래서 80개 곡선 전부에서 「하한 위반 100%」가 나온다.

    보정   H_x* = H_x + D/2·log(e/2)
    괴리   G = 1 − (H_x* − lo) / H_w      ∈ [0, 1]

    G ≈ 1   H_w는 높은데 예측은 바닥 = 성분들이 한 점에 겹친다 = **진짜 유예**
    G ≈ 0   가설의 모호함이 그대로 예측 불확실로 넘어간다

## ⚠ [L-49]의 처방 ①을 이 판에 건다

`G`와 `H_w`는 **같은 `w`에서 나온다.** 구성상 얽혀 있으면 *"새 축을 얻었다"*가
아니라 *"`H_w`를 다시 그렸다"*이다. **그것이 본 예측 BR이다.**

## 예측 (HANDOFF §16)

    BP  계기 점검   보정 상수가 −D/2·log(e/2)다. **예측이 아니다** — 바닥 계산
    BQ  천장·관문   G∈[0,1] 과반 · IQR > 0.05 · H_w<0.1 탈락이 절반 미만
    BR  본          |Spearman(G, H_w)| < 0.7, 풀링
    BS  대조·재현   렌즈 쌍 G의 Spearman 중앙 > 0, 위상 surrogate 바닥 초과
    BT  보고만      G 상위 구간이 주석 사건·언급과 어디에 앉는가

용법:

    python src/hesitation.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod      # noqa: E402
import multirate as mr            # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CURVES = OUT / "predictor"

HW_FLOOR = 0.1                # `G`가 정의되는 최소 `H_w` (nat). 선언에 잠김
IQR_MIN = 0.05                # BQ ②
RHO_MAX = 0.7                 # BR
N_SURR = 200                  # BS 위상 surrogate
SEED = 20260801
ELK_OFFSET_COEF = 0.5 * np.log(np.e / 2.0)    # D를 곱하면 보정 상수


def load_curve(p: Path) -> dict | None:
    d = np.load(p, allow_pickle=True)
    if "H_x" not in d or "H_w" not in d:
        return None
    out = {k: np.asarray(d[k], dtype=np.float64).ravel()
           for k in ("H_x", "H_x_lo", "H_w", "B", "times")}
    out["D"] = int(len(d["feature_names"])) if "feature_names" in d else None
    return out


def gap(c: dict, D: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """보정 → `G`. **`H_w < HW_FLOOR`는 정의 안 됨으로 뺀다** ([D-19])."""
    hx = c["H_x"] + D * ELK_OFFSET_COEF
    ok = np.isfinite(hx) & np.isfinite(c["H_x_lo"]) & np.isfinite(c["H_w"])
    small = ok & (c["H_w"] < HW_FLOOR)
    use = ok & (c["H_w"] >= HW_FLOOR)
    g = np.full(len(hx), np.nan)
    g[use] = 1.0 - (hx[use] - c["H_x_lo"][use]) / c["H_w"][use]
    return g, use, {"n_finite": int(ok.sum()),
                    "n_dropped_small_Hw": int(small.sum()),
                    "frac_dropped": round(float(small.sum() / max(ok.sum(), 1)), 4)}


def infer_D(c: dict) -> int:
    """`lo = D/2·(log2π + 1 + 2·log σ) + jac`에서 `D`를 되찾을 수 없으므로,
    **`H_w → 0` 프레임의 `H_x − lo`가 `−D/2·log(e/2)`라는 사실**로 잰다.

    특징 이름 수가 렌즈 부분공간이 아니라 **전체 차원**이라는 것을 §10-c 계기
    점검이 확인했다 — 그래도 파일에서 직접 받는 쪽이 안전하다.
    """
    m = np.isfinite(c["H_x"]) & np.isfinite(c["H_x_lo"]) & (c["H_w"] < 0.01)
    if m.sum() >= 5:
        return int(round(-float(np.median((c["H_x"] - c["H_x_lo"])[m]))
                         / ELK_OFFSET_COEF))
    return c["D"] or 20


def surrogate_rho(a: np.ndarray, b: np.ndarray, rng, n: int) -> float:
    """위상 surrogate 바닥 — `a`의 위상을 섞어 같은 상관을 다시 잰다."""
    from scipy.stats import spearmanr

    fa = np.fft.rfft(a - a.mean())
    out = np.empty(n)
    for i in range(n):
        ph = rng.uniform(0, 2 * np.pi, len(fa))
        ph[0] = 0.0
        s = np.fft.irfft(np.abs(fa) * np.exp(1j * ph), n=len(a))
        out[i] = spearmanr(s, b).statistic
    return float(np.nanpercentile(out, 95))


# ─────────────────────────────────────────────────────────── 채점

def score_bq(rows: list[dict]) -> dict:
    g = np.concatenate([r["g"][r["use"]] for r in rows]) if rows else np.array([])
    if not len(g):
        return {"undecidable": "정의된 프레임이 없다 [D-19]"}
    q1, q3 = np.percentile(g, [25, 75])
    inrange = float(np.mean((g >= 0.0) & (g <= 1.0)))
    drop = float(np.mean([r["drop"]["frac_dropped"] for r in rows]))
    ok = inrange > 0.5 and (q3 - q1) > IQR_MIN and drop < 0.5
    return {"n_frames": int(len(g)), "frac_in_unit_range": round(inrange, 4),
            "iqr": round(float(q3 - q1), 4),
            "median_G": round(float(np.median(g)), 4),
            "q1": round(float(q1), 4), "q3": round(float(q3), 4),
            "frac_dropped_small_Hw": round(drop, 4),
            "rule": f"G∈[0,1] 과반 · IQR > {IQR_MIN} · H_w<{HW_FLOOR} 탈락 < 50%",
            "verdict": "성립" if ok else "불성립 — 괴리를 수로 못 적는다"}


def score_br(rows: list[dict]) -> dict:
    """BR — **`G`가 `H_w`의 되풀이가 아닌가.** [L-49] 처방 ①."""
    from scipy.stats import spearmanr

    per, gs, hs = {}, [], []
    for r in rows:
        g, hw = r["g"][r["use"]], r["H_w"][r["use"]]
        if len(g) < 30:
            continue
        per[r["key"]] = round(float(spearmanr(g, hw).statistic), 4)
        gs.append(g)
        hs.append(hw)
    if not gs:
        return {"undecidable": "쓸 곡선이 없다 [D-19]"}
    rho = float(spearmanr(np.concatenate(gs), np.concatenate(hs)).statistic)
    vals = np.array(list(per.values()))
    return {"pooled_spearman": round(rho, 4), "abs": round(abs(rho), 4),
            "per_curve_median": round(float(np.median(vals)), 4),
            "per_curve_range": [round(float(vals.min()), 4),
                                round(float(vals.max()), 4)],
            "n_curves": len(per), "threshold": RHO_MAX,
            "rule": f"|Spearman(G, H_w)| < {RHO_MAX} (풀링)",
            "verdict": ("성립" if abs(rho) < RHO_MAX else
                        "불성립 — G는 H_w를 다시 그린 것이고 새 축이 아니다")}


def score_bs(rows: list[dict], rng, n_surr: int) -> dict:
    """BS — **`G`가 렌즈 특유가 아닌가.** 같은 트랙·스케일의 렌즈 쌍."""
    from scipy.stats import spearmanr

    by = defaultdict(dict)
    for r in rows:
        by[(r["track"], r["scale"])][r["lens"]] = r
    obs, floors, pairs = [], [], 0
    for (_tr, _sc), lens in by.items():
        names = sorted(lens)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = lens[names[i]], lens[names[j]]
                m = a["use"] & b["use"]
                if m.sum() < 30:
                    continue
                x, y = a["g"][m], b["g"][m]
                obs.append(float(spearmanr(x, y).statistic))
                if n_surr:
                    floors.append(surrogate_rho(x, y, rng, n_surr))
                pairs += 1
    if not obs:
        return {"undecidable": "렌즈 쌍이 없다 [D-19]"}
    med = float(np.median(obs))
    fl = float(np.median(floors)) if floors else None
    ok = med > 0 and (fl is None or med > fl)
    return {"n_pairs": pairs, "median_rho": round(med, 4),
            "rho_range": [round(min(obs), 4), round(max(obs), 4)],
            "surrogate_p95_median": round(fl, 4) if fl is not None else None,
            "rule": "렌즈 쌍 Spearman 중앙 > 0 이고 위상 surrogate p95 초과",
            "verdict": ("성립" if ok else
                        "불성립 — G는 렌즈마다 다른 것을 잰다. (d)에 못 싣는다")}


def diag_bs_inherited(rows: list[dict]) -> dict:
    """⚠ **진단 — BS의 재현성이 `H_w`에서 상속된 것인가.** 채점 아님 ([D-24]).

    [L-49]가 요구한 독립성 항을 **BS에도** 건다. `G`가 `H_w`의 되풀이라면
    (BR 불성립) `G`의 렌즈 간 일치는 **`H_w`의 렌즈 간 일치를 물려받은 것**일
    수 있다. 같은 쌍에서 `H_w`끼리도 재 본다 — 안 보면 *"`G`가 재현된다"*와
    *"`H_w`가 재현된다"*를 섞는다 ([D-19]).
    """
    from scipy.stats import spearmanr

    by = defaultdict(dict)
    for r in rows:
        by[(r["track"], r["scale"])][r["lens"]] = r
    g_rho, h_rho = [], []
    for _k, lens in by.items():
        names = sorted(lens)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = lens[names[i]], lens[names[j]]
                m = a["use"] & b["use"]
                if m.sum() < 30:
                    continue
                g_rho.append(float(spearmanr(a["g"][m], b["g"][m]).statistic))
                h_rho.append(float(spearmanr(a["H_w"][m], b["H_w"][m]).statistic))
    if not g_rho:
        return {"undecidable": "쌍이 없다"}
    return {"n_pairs": len(g_rho),
            "G_median_rho": round(float(np.median(g_rho)), 4),
            "H_w_median_rho": round(float(np.median(h_rho)), 4),
            "diff_median": round(float(np.median(np.array(g_rho)
                                                 - np.array(h_rho))), 4),
            "note": "**진단이고 채점이 아니다** — BS가 H_w의 재현성을 "
                    "물려받았는지를 본다 ([L-49] 처방 ①)"}


def score_bt(rows: list[dict], reg: dict, grad: dict) -> dict:
    """BT — **보고만.** `G` 상위가 주석 사건·언급과 어디에 앉는가."""
    out = {}
    for r in rows:
        if r["scale"] != "frame":
            continue
        a = reg.get(r["source_file"])
        if a is None:
            continue
        g, t = r["g"], r["times"]
        m = r["use"]
        if m.sum() < 50:
            continue
        hi = g[m] >= np.percentile(g[m], 90)
        tt = t[m]
        ev = np.array([e.t for e in a.events], dtype=float)
        men = np.array([x["t"] for x in grad.get(r["track"], {}).get("mentions", [])],
                       dtype=float)
        d_ev = ([float(np.min(np.abs(ev - x))) for x in tt[hi]]
                if len(ev) else [])
        d_all = [float(np.min(np.abs(ev - x))) for x in tt] if len(ev) else []
        d_mn = ([float(np.min(np.abs(men - x))) for x in tt[hi]]
                if len(men) else [])
        out.setdefault(r["track"], {})[r["lens"]] = {
            "median_dist_to_event_top10": round(float(np.median(d_ev)), 2)
            if d_ev else None,
            "median_dist_to_event_all": round(float(np.median(d_all)), 2)
            if d_all else None,
            "median_dist_to_mention_top10": round(float(np.median(d_mn)), 2)
            if d_mn else None}
    return {"per_track": out,
            "status": "**보고만.** 사후 선택이고 [D-13]에 걸린다 (HANDOFF §16)"}


# ─────────────────────────────────────────────────────────── 실행

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§10-c H_x를 읽는다")
    ap.add_argument("--json", default="hesitation.json")
    ap.add_argument("--n-surr", type=int, default=N_SURR)
    args = ap.parse_args()

    print("§10-c — H_x를 읽는다. 선언은 HANDOFF §16\n")
    print("⚠ H_x(ELK)와 H_x_lo는 눈금이 다르다 — 보정 D/2·log(e/2)를 넣는다")
    print("⚠ G = 1 − (H_x* − lo)/H_w. G≈1이 [M-22]의 「진짜 유예」")
    print(f"⚠ H_w < {HW_FLOOR}는 정의 안 됨으로 뺀다 ([D-19])")
    print("⚠ 스케일도 렌즈도 안 고른다 ([R-27]). 판정은 풀링\n")

    rng = np.random.default_rng(SEED)
    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    grad = json.loads((OUT / "gradient.json").read_text(encoding="utf-8"))["track"]
    stem2file = {p.stem: p.name for p in mr.target_paths(None)}

    rows, dcheck = [], []
    for p in sorted(CURVES.glob("*.npz")):
        try:
            track, scale, lens = p.stem.split("__")
        except ValueError:
            continue
        c = load_curve(p)
        if c is None:
            continue
        D = infer_D(c)
        g, use, drop = gap(c, D)
        if use.sum() < 10:
            continue
        m0 = np.isfinite(c["H_x"]) & (c["H_w"] < 0.01)
        if m0.sum() >= 5:
            dcheck.append(float(np.median((c["H_x"] - c["H_x_lo"])[m0])
                                + D * ELK_OFFSET_COEF))
        rows.append({"key": p.stem, "track": track, "scale": scale, "lens": lens,
                     "source_file": stem2file.get(track, track),
                     "g": g, "use": use, "H_w": c["H_w"], "times": c["times"],
                     "drop": drop, "D": D})

    print(f"곡선 {len(rows)}개 · 프레임 {sum(int(r['use'].sum()) for r in rows):,}개 "
          f"(정의된 것만)\n")

    # ── BP. 예측이 아니라 바닥 계산이다
    bp = {"offset_coef": round(float(ELK_OFFSET_COEF), 6),
          "n_curves_checked": len(dcheck),
          "residual_median": round(float(np.median(dcheck)), 6) if dcheck else None,
          "residual_max_abs": round(float(np.max(np.abs(dcheck))), 6)
          if dcheck else None,
          "D_seen": sorted({r["D"] for r in rows}),
          "status": "**예측이 아니다** — [D-18]이 요구한 바닥 계산 (HANDOFF §16)"}
    print(f"━━ BP (계기 점검) — 보정 뒤 H_w→0에서 잔차 중앙 "
          f"{bp['residual_median']:+.2e} · 최대 |잔차| {bp['residual_max_abs']:.2e} "
          f"· D = {bp['D_seen']}")

    bq = score_bq(rows)
    print(f"\n━━ BQ (천장·관문) → **{bq.get('verdict', bq.get('undecidable'))}**")
    if "iqr" in bq:
        print(f"   G∈[0,1] {bq['frac_in_unit_range']:.1%} · IQR {bq['iqr']:.4f} "
              f"· 중앙 {bq['median_G']:+.4f} (Q1 {bq['q1']:+.3f} / Q3 {bq['q3']:+.3f})")
        print(f"   H_w<{HW_FLOOR} 탈락 {bq['frac_dropped_small_Hw']:.1%} "
              f"· 프레임 {bq['n_frames']:,}")

    doc = {"declared": "HANDOFF §16", "hw_floor": HW_FLOOR, "seed": SEED,
           "n_curves": len(rows), "BP": bp, "BQ": bq}

    if not bq.get("verdict", "").startswith("성립"):
        doc["BR"] = doc["BS"] = {"undecidable": "BQ 불성립 [L-30]"}
        OUT.mkdir(exist_ok=True)
        (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                                default=float), encoding="utf-8")
        print("\nBQ가 죽었다 — BR·BS 판정 불가 [L-30]")
        print(f"\n→ out/{args.json}")
        return

    br = score_br(rows)
    print(f"\n━━ BR (본) → **{br.get('verdict', br.get('undecidable'))}**")
    if "pooled_spearman" in br:
        print(f"   풀링 ρ = {br['pooled_spearman']:+.4f} (|ρ| {br['abs']:.4f} "
              f"vs 문턱 {RHO_MAX}) · 곡선별 중앙 {br['per_curve_median']:+.4f} "
              f"· 범위 [{br['per_curve_range'][0]:+.3f}, {br['per_curve_range'][1]:+.3f}]")

    bs = score_bs(rows, rng, args.n_surr)
    print(f"\n━━ BS (대조·재현) → **{bs.get('verdict', bs.get('undecidable'))}**")
    if "median_rho" in bs:
        fl = bs["surrogate_p95_median"]
        print(f"   렌즈 쌍 {bs['n_pairs']}개 · ρ 중앙 {bs['median_rho']:+.4f} "
              f"· surrogate p95 중앙 "
              + ("없음" if fl is None else f"{fl:+.4f}"))

    dg = diag_bs_inherited(rows)
    print("\n━━ 진단 (채점 아님) — BS의 재현성이 H_w에서 온 것인가")
    print(f"   같은 쌍에서  G  ρ 중앙 {dg['G_median_rho']:+.4f}"
          f"  ·  H_w ρ 중앙 {dg['H_w_median_rho']:+.4f}"
          f"  ·  차 중앙 {dg['diff_median']:+.4f}")

    bt = score_bt(rows, reg, grad)
    print("\n━━ BT (보고만) — G 상위 10%가 어디에 앉는가")
    for tr, per in bt["per_track"].items():
        for ln, v in per.items():
            if v["median_dist_to_event_top10"] is None:
                continue
            print(f"   {tr[:26]:28} {ln:11} 사건까지 상위10% {v['median_dist_to_event_top10']:6.2f}s "
                  f"vs 전체 {v['median_dist_to_event_all']:6.2f}s")
    print("   ⚠ **판정에 안 쓴다**")

    doc.update({"BR": br, "BS": bs, "diag_bs_inherited": dg, "BT": bt})
    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
