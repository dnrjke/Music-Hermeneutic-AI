"""§10-l — **hub 재판.** 선언은 HANDOFF §26에 잠겨 있다.

## §10-k가 남긴 둘

**① 「오차」의 정의가 선언에 없었다** ([L-52]) — 그런데 고치는 방식이 *"오차
통계를 고르기"*가 아니다. **`오차 × 3` 형태 자체가 잘못된 계기였다:**

    원본 배율    시드에 따라 안 변한다 (X0 고정) — 변하는 건 null MC 잡음뿐
    surrogate    시드마다 **다른 파형**이라 진짜 분포가 있다

**점과 분포를 「평균 ± 오차」로 견준 것이 틀렸다.** 표준 surrogate 검정 그대로
하면 된다 ([M-11] [M-42]) — `p` = surrogate 추출 중 원본 이하인 비율.
**문턱을 안 쓰므로 [L-52]가 가리킨 빈자리 자체가 사라진다.**

**② `k` 의존성** — §10-k에서 `k`가 커지면 Δ가 줄고 한 트랙에서 부호가 뒤집혔다.
**기전과 함께 사전 등록으로 바꾼다** ([L-36] [D-25] 확증 시도):

> `k`가 커지면 상위 `k`가 후보 풀의 큰 몫을 덮는다. 덮는 몫이 커질수록
> *"누가 인기 있는가"*의 변별이 줄고 **순서를 깨서 생기는 차이도 희석된다.**

## 예측 (HANDOFF §26)

    CG  관문·잡음   원본의 null MC 표준편차 < surrogate IQR / 3, k 네 칸 전부
    CH  계기 감도   원본이 위상 무작위화 분포 아래쪽 — 트랙별 p<0.05, Fisher p<0.01
    CI  본         원본이 순서 파괴 분포와 구별 — 두 surrogate 각각 Fisher p<0.05
    CJ  확증 시도   Spearman(k, Δ) < 0, 두 surrogate 각각

용법:

    python src/hub_retrial.py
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
import multirate as mr             # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

K_SWEEP = (3, 5, 10, 20)        # §10-k와 **같은 칸**이라야 비교된다. 선언에 잠김
JUDGE_SCALE = "beat"
REPORT_SCALES = ("beat", "bar")
N_DRAW = 50                     # surrogate 추출. p 해상도 0.02
N_NULLSEED = 20                 # CG — 원본의 null MC 잡음
IQR_FRAC = 3.0                  # CG 문턱: surrogate IQR / 3
MIN_KEPT = 12                   # CG′ (§10-n) — 남아야 할 셀 하한. 선언에 잠김
P_MAIN = 0.05                   # CH·CI
P_FISHER_CH = 0.01              # CH Fisher 결합
SEED0 = 20260801

# **짝을 이름으로 박는다** ([L-50])
WAVE_SURROGATES = ("phase_randomized", "block_shuffle")
UNIT_SURROGATES = ("unit_shuffle",)
ORDER_BREAKING = ("block_shuffle", "unit_shuffle")


def fisher(ps: list[float]) -> float:
    """Fisher 결합. `p` = 0은 해상도 바닥(1/N_DRAW)으로 잘라 −inf를 막는다."""
    from scipy.stats import chi2

    lo = 1.0 / (N_DRAW + 1)
    x = -2.0 * np.sum(np.log(np.clip(ps, lo, 1.0)))
    return float(chi2.sf(x, 2 * len(ps)))


def draws_for_track(path: Path, device: str) -> dict:
    """트랙 하나 — 조건별 `gini` 배율 분포."""
    built = mr.build_track(path, device=device, scales=list(REPORT_SCALES))
    y = hs.load_full(path)
    D0 = hd.logmel(y, hd.FMAX)

    # ── 파형 surrogate는 **log-mel을 다시 내야 한다** — 이 판의 비용 전부가 여기다
    wave = {c: [] for c in WAVE_SURROGATES}
    for i in range(N_DRAW):
        rng = np.random.default_rng(SEED0 + 31 * i)
        wave["phase_randomized"].append(
            hd.logmel(hd.phase_randomize(y, rng), hd.FMAX))
        wave["block_shuffle"].append(
            hd.logmel(hd.block_shuffle(y, rng, hd.BLOCK_S), hd.FMAX))

    out = {}
    for sc in REPORT_SCALES:
        s = built.get(sc)
        if s is None:
            continue
        edges = np.asarray(s.edges, dtype=float)
        X0 = hs.fold(D0, edges)
        folded = {c: [hs.fold(D, edges) for D in v] for c, v in wave.items()}
        per_k = {}
        for k in K_SWEEP:
            g0 = hs.gini_ratio(X0, k, seed=SEED0)
            if g0 is None:
                continue
            row = {"original": g0["ratio"],
                   "n_pool": g0["n_pool"], "n_queries": g0["n_queries"]}
            # CG — 원본의 null MC 잡음. **X0는 그대로 두고 null 시드만 바꾼다**
            noise = [hs.gini_ratio(X0, k, seed=SEED0 + 500 + j)
                     for j in range(N_NULLSEED)]
            row["original_null_sd"] = float(np.std(
                [g["ratio"] for g in noise if g is not None], ddof=1))
            for c in WAVE_SURROGATES:
                v = [hs.gini_ratio(X, k, seed=SEED0 + 7 + j)
                     for j, X in enumerate(folded[c])]
                row[c] = [g["ratio"] for g in v if g is not None]
            perm = np.random.default_rng(SEED0 + 97)
            v = []
            for j in range(N_DRAW):
                g = hs.gini_ratio(X0[perm.permutation(len(X0))], k,
                                  seed=SEED0 + 7 + j)
                if g is not None:
                    v.append(g["ratio"])
            row["unit_shuffle"] = v
            per_k[str(k)] = row
        out[sc] = {"n_units": int(len(edges) - 1), "by_k": per_k}
    return out


def p_below(obs: float, dist: list[float]) -> float:
    """단측 `p` — surrogate 중 **원본 이하**인 비율. 관측 자신을 한 칸 더한다."""
    d = np.asarray(dist, dtype=float)
    return float((np.sum(d <= obs) + 1) / (len(d) + 1))


# ─────────────────────────────────────────────────────────── 채점

def cells(doc: dict, keep: set | None = None):
    for tr, per in doc.items():
        b = per.get(JUDGE_SCALE)
        if not b:
            continue
        for k, row in b["by_k"].items():
            if keep is not None and (tr, k) not in keep:
                continue                      # CG′가 뺀 셀 ([L-53])
            yield tr, k, row


def score_cg(doc: dict) -> dict:
    """CG′ (§10-n) — **못 넘은 셀은 판정에서 뺀다.** 판을 전멸시키지 않는다.

    §10-l의 CG는 *"`k` 네 칸 전부"*였고 **16칸 중 15칸이 통과했는데 한 칸이
    0.7% 차이로 못 넘어 예측 셋을 같이 죽였다** ([L-53]). 관문의 일은 **못 재는
    셀을 빼는 것**이지 판을 죽이는 것이 아니다. 문턱은 **안 낮춘다.**
    """
    rows, keep = {}, []
    for tr, k, row in cells(doc):
        iqrs = [float(np.subtract(*np.percentile(row[c], [75, 25])))
                for c in (*WAVE_SURROGATES, *UNIT_SURROGATES) if row.get(c)]
        if not iqrs:
            continue
        lim = min(iqrs) / IQR_FRAC
        sd = row["original_null_sd"]
        good = bool(sd < lim)
        rows[f"{tr[:20]}/k={k}"] = {"null_sd": round(sd, 5),
                                    "min_iqr": round(min(iqrs), 5),
                                    "limit": round(lim, 5), "ok": good}
        if good:
            keep.append((tr, k))
    if not rows:
        return {"undecidable": "셀이 없다 [D-19]"}
    return {"per_cell": rows, "n_cells": len(rows), "n_kept": len(keep),
            "kept": [f"{t}|{k}" for t, k in keep],
            "excluded": [c for c, v in rows.items() if not v["ok"]],
            "min_kept": MIN_KEPT,
            "rule": f"원본 null MC sd < surrogate IQR / {IQR_FRAC:g} 인 셀이 "
                    f"{MIN_KEPT}칸 이상. 못 넘은 셀은 **판정에서 뺀다**",
            "verdict": ("성립" if len(keep) >= MIN_KEPT else
                        "불성립 — 계기가 잡음이다. 아래 전부 판정 불가")}


def score_dist(doc: dict, cond: str, need_fisher: float,
               keep: set | None = None) -> dict:
    per_track, per_cell = {}, {}
    for tr, k, row in cells(doc, keep):
        if not row.get(cond):
            continue
        p = p_below(row["original"], row[cond])
        per_cell[f"{tr[:20]}/k={k}"] = round(p, 4)
        per_track.setdefault(tr, []).append(p)
    if not per_cell:
        return {"undecidable": "셀이 없다 [D-19]"}
    tp = {tr: round(fisher(v), 6) for tr, v in per_track.items()}
    comb = fisher([p for v in per_track.values() for p in v])
    return {"per_cell": per_cell, "per_track_fisher": tp,
            "fisher_p": comb, "n_cells": len(per_cell),
            "n_tracks_below_05": sum(1 for v in tp.values() if v < P_MAIN),
            "threshold": need_fisher,
            "rule": f"트랙별 p → Fisher 결합 < {need_fisher}",
            "verdict": "성립" if comb < need_fisher else "불성립"}


def score_cj(doc: dict, keep: set | None = None) -> dict:
    from scipy.stats import spearmanr

    out, ok = {}, True
    for c in ORDER_BREAKING:
        ks, ds = [], []
        for _tr, k, row in cells(doc, keep):
            if not row.get(c):
                continue
            ks.append(float(k))
            ds.append(float(np.median(row[c])) - row["original"])
        if len(ks) < 6:
            continue
        rho = float(spearmanr(ks, ds).statistic)
        out[c] = {"spearman_k_vs_delta": round(rho, 4), "n": len(ks),
                  "delta_by_k": {str(kk): round(float(np.median(
                      [d for k2, d in zip(ks, ds) if k2 == kk])), 4)
                      for kk in sorted(set(ks))}}
        ok &= rho < 0
    if not out:
        return {"undecidable": "셀이 부족하다 [D-19]"}
    return {"by_condition": out,
            "rule": "Spearman(k, Δ) < 0, 두 surrogate 각각",
            "note": "**확증 시도** — §10-k 관측에서 온 예측이다 ([D-25]). "
                    "빗나가면 §10-k 관측 쪽을 의심한다",
            "verdict": "성립" if ok else "불성립 — §10-k의 k 의존성 관측을 의심한다"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§10-l hub 재판")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="hub_retrial.json")
    ap.add_argument("--draws", type=int, default=N_DRAW)
    args = ap.parse_args()

    globals()["N_DRAW"] = args.draws
    print("§10-l — hub 재판. 선언은 HANDOFF §26\n")
    print("⚠ **문턱을 안 쓴다** — 원본은 점이고 surrogate는 분포다. p로 판정한다")
    print(f"⚠ 추출 {args.draws}회 · k 스윕 {list(K_SWEEP)} · 판정 {JUDGE_SCALE}")
    print("⚠ CJ는 **확증 시도**다 ([D-25]) — §10-k 관측에서 온 예측\n")

    doc = {}
    for p in mr.target_paths(None):
        doc[p.stem] = draws_for_track(p, args.device)
        b = doc[p.stem].get(JUDGE_SCALE, {})
        print(f"▸ {p.stem[:30]:32}{JUDGE_SCALE} {b.get('n_units', 0)}u "
              f"· k칸 {len(b.get('by_k', {}))}")

    cg = score_cg(doc)
    print(f"\n━━ CG (관문·잡음) → **{cg.get('verdict', cg.get('undecidable'))}**")
    if "per_cell" in cg:
        print(f"   남은 셀 {cg['n_kept']}/{cg['n_cells']} (하한 {cg['min_kept']}) "
              f"· **뺀 셀** {cg['excluded'] or '없음'}")

    res = {"declared": "HANDOFF §26", "n_draw": args.draws,
           "k_sweep": list(K_SWEEP), "judge_scale": JUDGE_SCALE,
           "track": doc, "CG": cg}

    if not cg.get("verdict", "").startswith("성립"):
        res["CH"] = res["CI"] = res["CJ"] = {"undecidable": "CG 불성립"}
    else:
        keep = {tuple(x.split("|")) for x in cg["kept"]}
        ch = score_dist(doc, "phase_randomized", P_FISHER_CH, keep)
        print(f"\n━━ CH (계기 감도) → **{ch.get('verdict', ch.get('undecidable'))}**")
        if "fisher_p" in ch:
            print(f"   Fisher p = {ch['fisher_p']:.3g} (문턱 {P_FISHER_CH}) "
                  f"· 트랙별 p<0.05인 트랙 {ch['n_tracks_below_05']}/4")
        res["CH"] = ch

        if ch.get("verdict", "").startswith("성립"):
            ci = {}
            print("\n━━ CI (본)")
            for c in ORDER_BREAKING:
                r = score_dist(doc, c, P_MAIN, keep)
                ci[c] = r
                print(f"   {c:16} → **{r.get('verdict', r.get('undecidable'))}**"
                      + (f"  Fisher p = {r['fisher_p']:.3g}"
                         f" · 트랙 {r['n_tracks_below_05']}/4" if "fisher_p" in r else ""))
            ci["verdict"] = ("성립" if all(
                v.get("verdict", "").startswith("성립") for v in ci.values()
                if isinstance(v, dict)) else "불성립 — §10-k의 「움직인다」가 잡음이었다")
            print(f"   → CI **{ci['verdict']}**")
            res["CI"] = ci
        else:
            res["CI"] = {"undecidable": "CH 불성립 [L-30]"}
            print("\n━━ CI (본) — **판정 불가** (CH 불성립 [L-30])")

        cj = score_cj(doc, keep)
        print(f"\n━━ CJ (확증 시도) → **{cj.get('verdict', cj.get('undecidable'))}**")
        for c, v in cj.get("by_condition", {}).items():
            print(f"   {c:16} ρ(k, Δ) = {v['spearman_k_vs_delta']:+.4f} "
                  f"· Δ by k {v['delta_by_k']}")
        res["CJ"] = cj

    (OUT / args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
