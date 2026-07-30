"""렌즈 유효성 + `w_τ` 자신감 진단 — **§4와 (c) 사이의 안정화 단계.**

(c) 교란 실험에서 이상한 결과가 나왔을 때 **"입력이 약해서인가 · 혼합이
문제인가 · 실험 효과인가"**를 가를 수 있게, 층별로 먼저 재 둔다.

```
L0  오디오
L1  렌즈 부분공간   ← 서로 다른 것을 보고 있는가        §B 상보성
L2  커널 → w_τ      ← 얼마나 좁혀지는가                §A 자신감
L3  예측            ← 그 정보가 예측에 남는가          §C 기여도
```

## ⚠ 이 파일이 만들어진 계기 — `H_w/천장`은 나쁜 통계였다

§4-d가 *"`H_w`/천장이 0.70~0.999라 가설 분포가 거의 균일하다"*고 적었다.
**프레임 스케일에서 그 진술은 틀렸다.**

천장이 `log(후보 수)`라 후보가 많아지면 비율이 자동으로 1에 붙는다. 유효 후보
수(perplexity)를 후보 수로 나눠 보면 반대다:

```
Viyella frame · L_timbre    후보 24,996 → 유효 211      1.5%   (118배 집중)
cry     4bar  · L_spectral  후보     11 → 유효  10.4   99.6%   (사실상 균일)
```

**균일한 것은 거친 스케일과 `L_rhythm`뿐이고, 프레임은 60~120배 집중돼 있다.**
그래서 여기서는 `H_w/천장`을 쓰지 않고 **유효/후보 비**를 쓴다. 교훈은 [L-22].

## 못 재는 것을 먼저 적는다 ([D-19])

렌즈 검증의 표준 항목 중 **재현성**("같은 구조면 같은 값")과 **분별력**("다른
구조면 다른 값")은 **이 코퍼스에서 잴 수 없다.** 둘 다 "같은 구조"의 정답이
있어야 하는데, 그 정답을 만들려면 분절기·라벨러가 필요하고 그 순간 [L-03]과
[M-17]이 그대로 재현된다 — D3이 정확히 거기서 죽었다.

**우리에게 있는 유일한 "이건 저것의 반복" 정답은 사전 등록된 `(t, τ)` 쌍
다섯뿐이고, [M-24]가 이미 렌즈별로 그걸 채점한다.** 분별력 검사의 실행 가능한
판본은 그것이며 `src/predictor_score.py`에 있다. 여기서 다시 만들지 않는다.

## 기여도는 **렌즈를 빼는** 것이 아니라 **특징군을 빼는** 것이다

leave-one-lens-out은 이 구조에 대상이 없다. [R-06]에서 렌즈는 **합쳐지지
않는다** — 각 렌즈가 독립적으로 자기 `w_τ`를 내고 같은 전체 벡터를 예측한다.
앙상블이 없으니 하나를 빼도 뺄 점수가 없다.

대신 `L_all`(전체 벡터 검색, 실제로 늘 최고)에서 **특징군 하나씩 뺀다.**
`L_all` − `L_timbre`의 이득이 얼마나 떨어지는가가 그 군의 기여도다.

> **⚠ [D-13] — 결과를 보고 렌즈를 빼지 않는다.** 이 절은 **보고 전용**이다.
> `Slice01.md` §4가 렌즈 4종을 사전 고정했고, 성능을 보고 고르는 순간 그
> 고정의 의미가 사라진다. 기여도가 0으로 나와도 여기서는 기록만 한다.

## 상보성에는 함정이 있다 — 자격과 **짝으로** 본다

`Slice01.md` §10이 자생 렌즈에 걸어 둔 두 조건이 그대로 손 렌즈에도 걸린다.

```
제약: 각 렌즈는 held-out log-loss에서 베이스라인을 이겨야 한다   ← [M-33]
목표: 자격 통과한 렌즈들 사이에서 발산 최대화 (중복 최소화)      ← 이 파일 §B
```

**발산만 최대화하면 안 된다.** 고차원에서 무상관 랜덤 투영 두 개는 어디서나
불일치한다 — **최대 발산 = 최대 노이즈**다. 그래서 §B의 표는 상보성 옆에
반드시 자격(`gain_over_uniform`)을 나란히 놓는다.

사용:
  python src/lens_diagnosis.py                 # A·B는 npz만, C는 재계산
  python src/lens_diagnosis.py --no-ablation   # A·B만. 즉시 끝난다
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod    # noqa: E402
import multirate as mr          # noqa: E402
import predictor as pred        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CURVES = OUT / "predictor"

SHARP = 0.10       # 유효/후보가 이보다 낮으면 "좁혀졌다"
FLAT = 0.90        # 이보다 높으면 "사실상 균일"
_NAME = re.compile(r"^(?P<track>.+)__(?P<scale>[^_]+)__(?P<lens>L_[a-z]+)\.npz$")


def load_curves() -> dict:
    out: dict = {}
    for p in sorted(CURVES.glob("*.npz")):
        m = _NAME.match(p.name)
        if not m:
            continue
        out.setdefault(m["track"], {}).setdefault(m["scale"], {})[m["lens"]] = \
            np.load(p, allow_pickle=False)
    return out


def _q(v, qs=(10, 50, 90)) -> dict:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    return {f"p{q}": float(np.percentile(v, q)) for q in qs}


# ─────────────────────────────────────────────────── §A 자신감 프로파일

def confidence(z) -> dict:
    """`w_τ`가 실제로 얼마나 좁혀졌는가.

    **`H_w`/천장을 쓰지 않는다.** 천장이 `log(후보 수)`라 후보가 많으면 비율이
    자동 포화한다([L-22]). 대신 `유효 후보 수 / 후보 수`를 본다.

    | 값 | 뜻 |
    |---|---|
    | `eff_ratio` | `exp(H_w) / 후보 수`. 1.0 = 균일, 0.01 = 100배 집중 |
    | `w_max` | 최대 가중치. 균일이면 `1/후보 수` |
    | `w_max_over_uniform` | 그 배율. **후보 수에 안 흔들리는 값** |
    | `blobs` | 상위 k가 과거 **몇 군데**에서 왔나 ([M-09]) |

    **`blobs`가 없으면 프레임 스케일을 잘못 읽는다.** `n_fft=2048`/`hop=256`은
    창 겹침 87.5%라 이웃 프레임이 거의 중복이다 — "유효 후보 211개"가 곧
    "과거 211곳"이 아니다. D1이 같은 이유로 이 값을 세었다.
    """
    Hw, ceil = z["H_w"], z["H_w_ceiling"]
    fin = np.isfinite(Hw) & np.isfinite(ceil)
    Hw, ceil = Hw[fin], ceil[fin]
    n_elig = np.exp(ceil.astype(np.float64))
    eff = np.exp(Hw.astype(np.float64))
    ratio = eff / np.maximum(n_elig, 1.0)

    w = z["topk_w"].astype(np.float64)[fin]
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-30)
    idx = z["topk_idx"][fin]
    m = max(int(z["m_units"]), 1)
    srt = np.sort(np.where(idx >= 0, idx, np.iinfo(np.int32).max), axis=1)
    valid = (idx >= 0).sum(1)
    gaps = np.diff(srt, axis=1)
    blobs = 1 + (np.where(np.arange(gaps.shape[1])[None, :] < (valid - 1)[:, None],
                          gaps, 0) > m).sum(1)

    return {
        "n_units": int(fin.sum()),
        "n_elig_median": float(np.median(n_elig)),
        "eff_ratio": _q(ratio),
        "w_max": _q(w[:, 0]),
        "w_max_over_uniform": _q(w[:, 0] * n_elig),
        "top1_minus_top2": _q(w[:, 0] - w[:, 1]),
        "n_over_10pct": _q((w > 0.1).sum(1)),
        "blobs": _q(blobs),
        # 분포의 모양 — "항상 0.9"인지 "절반은 날카롭고 절반은 평평"한지
        "frac_sharp": float((ratio < SHARP).mean()),
        "frac_flat": float((ratio > FLAT).mean()),
    }


# ─────────────────────────────────────────────────── §B 상보성

def overlap(za, zb, m_units: int) -> dict:
    """두 렌즈의 `w_τ`가 **같은 과거를 가리키는가.**

    단위마다 상위 k 가중치를 정규화하고 `Σ_τ min(w_A, w_B)`를 잰다.
    0 = 완전히 다른 과거, 1 = 같은 곳에 같은 무게.

    **두 해상도로 낸다.** 프레임 스케일에서는 두 렌즈가 *같은 자리*를 가리켜도
    정확히 같은 프레임은 아닐 수 있다. 그래서 τ를 최소지연 폭(= 1마디)으로
    묶은 판본도 같이 낸다 — 그쪽이 "같은 곳을 봤나"에 대한 답이다.
    """
    from scipy import sparse

    def mat(z, binw: int):
        idx, w = z["topk_idx"], z["topk_w"].astype(np.float64)
        keep = idx >= 0
        w = np.where(keep, w, 0.0)
        w = w / np.maximum(w.sum(1, keepdims=True), 1e-30)
        rows = np.repeat(np.arange(idx.shape[0]), idx.shape[1])[keep.ravel()]
        cols = (idx.ravel()[keep.ravel()]) // binw
        return sparse.csr_matrix((w.ravel()[keep.ravel()], (rows, cols)),
                                 shape=(idx.shape[0], int(idx.max()) // binw + 2))

    out = {}
    for tag, binw in (("exact", 1), ("binned", max(m_units, 1))):
        A, B = mat(za, binw), mat(zb, binw)
        n = min(A.shape[1], B.shape[1])
        ov = np.asarray(A[:, :n].minimum(B[:, :n]).sum(axis=1)).ravel()
        out[tag] = _q(ov)
    # `B` 곡선이 없는 호출자도 있다 (`src/anchor_test.py`는 상위 k만 넘긴다)
    if "B" not in za or "B" not in zb:
        return out
    ba, bb = za["B"], zb["B"]
    fin = np.isfinite(ba) & np.isfinite(bb)
    if fin.sum() > 10:
        ra = np.argsort(np.argsort(ba[fin])).astype(float)
        rb = np.argsort(np.argsort(bb[fin])).astype(float)
        out["B_rank_corr"] = float(np.corrcoef(ra, rb)[0, 1])
    return out


def complementarity(curves: dict, cal: dict) -> dict:
    """렌즈 쌍의 중복도 + **자격**을 같은 표에 놓는다.

    자격 없이 상보성만 보면 `Slice01.md` §10의 목적함수 함정에 걸린다 —
    노이즈끼리는 항상 상보적이다.
    """
    res: dict = {"note": ("상보성은 자격(gain_over_uniform)과 짝으로 읽는다. "
                          "자격 없는 렌즈 사이의 발산은 노이즈다 — Slice01 §10"),
                 "pair": {}}
    for track, per in curves.items():
        for sc, lenses in per.items():
            g = ((cal.get(track, {}).get(sc) or {}).get("lens") or {})
            for i, a in enumerate(pred.LENS_ORDER):
                for b in pred.LENS_ORDER[:i]:
                    if a not in lenses or b not in lenses:
                        continue
                    key = f"{track}|{sc}|{b}~{a}"
                    o = overlap(lenses[b], lenses[a], int(lenses[a]["m_units"]))
                    res["pair"][key] = {
                        **o,
                        "gain_a": (g.get(a) or {}).get("gain_over_uniform"),
                        "gain_b": (g.get(b) or {}).get("gain_over_uniform"),
                        "both_qualified": bool(
                            ((g.get(a) or {}).get("gain_over_uniform") or 0) > 0
                            and ((g.get(b) or {}).get("gain_over_uniform") or 0) > 0),
                    }
    return res


# ─────────────────────────────────────────────────── §C 기여도 (ablation)

def ablation(track_path: Path, scales: list[str], device: str) -> dict:
    """`L_all`에서 특징군 하나씩 빼고 `gain_over_uniform`을 다시 잰다.

    **보정만 돌린다** — 곡선도 surrogate도 안 만든다. 필요한 것은 held-out
    log-loss 하나다.

    ⚠ 결과를 보고 렌즈를 빼지 않는다([D-13]). 이 함수는 보고 전용이다.
    """
    names = [pred.REFERENCE_LENS] + [f"{pred.REFERENCE_LENS}-{ln}"
                                     for ln in pred.LENS_ORDER]
    series = mr.build_track(track_path, device=device, scales=scales)
    out: dict = {}
    for sc in scales:
        s = series.get(sc)
        if s is None:
            continue
        st = pred.setup(s)
        if st is None:
            continue
        eng = pred.Engine(st, names)
        cal = pred.calibrate(eng)
        base = cal["baseline_uniform"]
        full = base - cal["lens"][pred.REFERENCE_LENS]["logloss_cal"]
        out[sc] = {
            "n_queries": int(len(st.queries)),
            "gain_L_all": full,
            "drop": {ln: full - (base - cal["lens"][f"{pred.REFERENCE_LENS}-{ln}"]
                                 ["logloss_cal"])
                     for ln in pred.LENS_ORDER},
            "n_features_dropped": {ln: len(pred.lens_index(s.names, ln))
                                   for ln in pred.LENS_ORDER},
        }
    return out


# ─────────────────────────────────────────────────── main

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="렌즈 유효성 + w_τ 자신감 진단")
    ap.add_argument("--track")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--json", default="lens_diagnosis.json")
    args = ap.parse_args()

    curves = load_curves()
    if not curves:
        print("out/predictor/*.npz 가 없다. 먼저 src/predictor.py를 돌린다")
        return
    doc = json.loads((OUT / "predictor.json").read_text(encoding="utf-8"))
    cal = {t["track"]: t["scales"] for t in doc["tracks"]}

    print("⚠ 재현성·분별력은 이 코퍼스에서 못 잰다 — '같은 구조'의 정답이 없다.")
    print("   실행 가능한 판본은 사전 등록 (t, τ) 쌍 다섯이고 [M-24]가 이미 한다\n")

    # ── A
    print("━━ §A · w_τ 자신감 — `H_w/천장`이 아니라 **유효/후보**로 읽는다 ([L-22])")
    print(f"   {'트랙|스케일|렌즈':46} {'후보':>7} {'유효/후보':>16} "
          f"{'w_max배율':>9} {'덩어리':>6} {'날카':>5} {'평평':>5}")
    prof: dict = {}
    for track, per in curves.items():
        for sc in mr.SCALES:
            for ln in pred.LENS_ORDER + [pred.REFERENCE_LENS]:
                z = per.get(sc, {}).get(ln)
                if z is None or "topk_w" not in z:
                    continue
                c = confidence(z)
                prof[f"{track}|{sc}|{ln}"] = c
                if ln not in ("L_rhythm", "L_timbre", "L_spectral"):
                    continue
                r = c["eff_ratio"]
                print(f"   {track[:18]:20}{sc:6}{ln:12} {c['n_elig_median']:7.0f} "
                      f"{r['p10']:.3f}/{r['p50']:.3f}/{r['p90']:.3f}  "
                      f"{c['w_max_over_uniform']['p50']:9.1f} "
                      f"{c['blobs']['p50']:6.1f} "
                      f"{c['frac_sharp']:5.2f} {c['frac_flat']:5.2f}")
    print("   유효/후보 = p10/p50/p90. 1.0 = 균일 · 0.01 = 100배 집중")
    print("   '날카' = 유효/후보 < 0.10인 단위 비율 · '평평' = > 0.90인 비율")

    # ── B
    comp = complementarity(curves, cal)
    print(f"\n━━ §B · 렌즈 상보성 — 두 렌즈가 **같은 과거**를 가리키는가")
    print("   자격(gain) 없이 상보성만 읽지 말 것. 노이즈끼리는 늘 상보적이다 (Slice01 §10)")
    print(f"   {'트랙':20}{'스케일':6}{'쌍':24} {'겹침':>6} {'B순위상관':>9} "
          f"{'gain':>13}")
    for key, v in comp["pair"].items():
        track, sc, pair = key.split("|")
        if sc not in ("bar", "frame"):
            continue
        mark = "" if v["both_qualified"] else "  ← 한쪽 자격 미달"
        a, b = pair.split("~")
        print(f"   {track[:18]:20}{sc:6}{b.replace('L_', '') + '~' + a.replace('L_', ''):24} "
              f"{v['binned'].get('p50', float('nan')):6.3f} "
              f"{v.get('B_rank_corr', float('nan')):9.3f} "
              f"{(v['gain_b'] or 0):+6.2f}/{(v['gain_a'] or 0):+6.2f}{mark}")
    print("   겹침 = Σ min(w_A, w_B), τ를 1마디 폭으로 묶은 값. "
          "1.0 = 같은 과거를 같은 무게로 · 0 = 완전히 다른 과거")

    # ── C
    abl: dict = {}
    if not args.no_ablation:
        reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
        print(f"\n━━ §C · 특징군 기여도 — `L_all`에서 하나씩 뺀다")
        print("   ⚠ leave-one-**lens**-out이 아니다. 렌즈는 합쳐지지 않는다 ([R-06])")
        print("   ⚠ 결과를 보고 렌즈를 빼지 않는다 ([D-13]). 보고 전용")
        print(f"   {'트랙|스케일':30} {'L_all 이득':>10}   빼면 떨어지는 몫")
        for p in mr.target_paths(args.track):
            if p.name not in reg:
                continue
            abl[p.stem] = ablation(p, ["frame", "beat", "bar", "4bar"], args.device)
            for sc, v in abl[p.stem].items():
                d = " · ".join(f"{ln.replace('L_', ''):8} {v['drop'][ln]:+.3f}"
                               for ln in pred.LENS_ORDER)
                print(f"   {p.stem[:18]:22}{sc:8} {v['gain_L_all']:10.3f}   {d}")

    (OUT / args.json).write_text(json.dumps(
        {"note": ("재현성·분별력은 못 잰다 ([D-19]). [M-24]가 실행 가능한 판본이다. "
                  "H_w/천장 대신 유효/후보를 쓴다 ([L-22])"),
         "confidence": prof, "complementarity": comp, "ablation": abl},
        ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
