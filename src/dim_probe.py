"""§4-k — 차원별 합성 교란. **오디오를 안 거친다.**

`X[:, d]`의 시간 순서만 셔플하고 `w_τ`가 원본과 같은 과거를 가리키는지 본다.
교란이 큰 차원이 **검색을 떠받치는 좌표**다.

## 왜 오디오를 안 거치나 — 네 판 연속 실패의 공통 기전

§4-h(D·E·G) · §4-i(G′) · §4-j(H)가 전부 실패했고 이유가 같다. **오디오 조작은
한 번에 여러 좌표를 크게 다른 크기로 움직인다.** 그러면 어떤 요약 통계를 만들어도
*"어느 방향"*이 아니라 *"얼마나"*가 지배한다 — §4-j에서 `Δfeat`가 632~964배
움직이는 동안 교란량은 6.6~9.8배만 움직였다([L-26]).

**오디오를 안 거치면 그 기전이 통째로 사라진다.**

## ⚠ "고정 크기 δ를 더한다"는 작동하지 않는다

```
거리 = (c_t[d] − c_τ[d])²
모든 단위에 같은 δ를 더하면 → 차이가 그대로 → w_τ가 하나도 안 바뀐다
```

상수 오프셋은 이 메트릭에 **보이지 않는다** — 예측기가 러닝 *위치*를 안 쓰고
*척도*만 쓰는 것과 같은 이유다. §4-j 끝에 그렇게 적었다가 §4-k에서 고쳤다.

## 셔플이 맞는 이유 — **넷 중 하나가 반증됐다 (§6-a, 2026-07-31)**

| | |
|---|---|
| ~~**크기가 파라미터가 아니다**~~ | ~~완전 파괴 한 번. 모든 차원에 동일한 강도가 구성상 보장된다~~ **틀렸다.** 아래 참조 |
| **주변 분포가 정확히 보존된다** | 순열은 다중집합을 보존 → 중앙값·MAD 불변 → 표준화 불변 |
| **방향이 하나다** | 한 번에 한 차원 |
| **오디오 교란이 없다** | 폭·ΔLUFS·필터 예리도·특징 커버리지 전부 해당 없음 |

**첫 줄이 자기 실행 결과로 반증됐다.** §4-k 실측에서 교란량과 차원 분산의
Spearman이 트랙별 0.905~0.959(풀링 **0.927**)였다. **연산이 균일한 것과 효과가
균일한 것은 다르다** — 순열은 모든 차원에 똑같이 가해지지만 그것이
`(c_t[d] − c_τ[d])²`를 얼마나 움직이는지는 그 차원의 분산에 비례한다.
**§4-k는 사실상 분산을 쟀다.**

§6-a가 그 자리를 고친다 — **목표 변위를 선언하고 α를 차원마다 푼다**
(`solve_alpha`). 목표 0.5·1.0에서 변동계수가 **0.0~0.1%**로 내려간다.

[M-30]을 지킨다 — 검증하려는 가설만 제거한다. D1의 블록 셔플을 **차원 축**에
적용한 것이다.

## 예측 I — 순환이 아니다

**`retrieval_proximity_d`가 높은 차원을 셔플할수록 교란이 크다.**

`retrieval_proximity_d`가 높은 이유는 둘일 수 있고, 셔플이 그 둘을 가른다:

```
(a) 뽑힌 과거들이 그 차원에서 **선택적으로** 가깝다  → 셔플하면 크게 무너진다
(b) 그 차원의 **분산이 애초에 작아** 전부 가깝다      → 거의 안 무너진다
```

그래서 **차원 분산과의 상관을 보조로 같이 낸다** — 분산이 교란량을 더 잘
예측하면 `retrieval_proximity`는 분산의 대리 지표일 뿐이다.

## 답하지 못하는 것 ([D-19])

**"어느 대역이 음악적으로 중요한가"에는 답하지 못한다.** 셔플된 특징 벡터에
대응하는 오디오가 없다. 답하는 것은 **"`retrieval_proximity`가 검색 민감도를 가리키는가"**
하나이고, §4-h~j의 질문은 **여전히 판정 불가로 남는다.**

사용:
  python src/dim_probe.py --target 1.0       # §6-a — 목표 변위로 α를 푼다
  python src/dim_probe.py                    # §4-k 호환 — 순수 셔플 (α=1)
  python src/dim_probe.py --track 03 --scale bar
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod     # noqa: E402
import lens_diagnosis as ld      # noqa: E402
import multirate as mr           # noqa: E402
import predictor as pred         # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CURVES = OUT / "predictor"
SEED = 20260731


def _prox(z):
    """`dim_retrieval_proximity`. 옛 산출물의 `dim_anchor`도 읽는다 ([L-27] 개명)."""
    for k in ("dim_retrieval_proximity", "dim_proximity", "dim_anchor"):
        if k in z:
            return z[k]
    return None


def shuffled(s: "mr.ScaleSeries", d: int, rng, alpha: float = 1.0):
    """차원 `d`를 **α만큼** 자기 순열 쪽으로 섞은 사본. `α=1`이면 순수 셔플이다.

    ## §6-a — 「크기가 파라미터가 아니다」가 **틀렸다**

    이 함수의 옛 docstring이 *"다중집합이 보존되므로 표준화가 안 바뀐다"* 와
    *"모든 차원에 동일한 강도가 구성상 보장된다"* 를 같이 적었다. **앞은
    맞고 뒤는 틀렸다.** §4-k 실측에서 교란량과 차원 분산의 Spearman이 트랙별
    0.905~0.959(풀링 **0.927**)였다.

    **연산이 균일한 것과 효과가 균일한 것은 다르다.** 순열은 모든 차원에 똑같이
    가해지지만, 그것이 `(c_t[d] − c_τ[d])²`를 얼마나 움직이는지는 **그 차원의
    분산에 비례한다.** 그래서 §4-k는 사실상 분산을 쟀다.

    ## 이번 연산

        u = x − med,  v = perm(u)
        y = med + c·[(1−α)u + αv],   c = 1/√((1−α)² + α²)
        그다음 (중앙값, MAD)를 원본과 **정확히 같도록** 되돌린다

    | | |
    |---|---|
    | `α=1` | `y = med + v` — **§4-k의 셔플이 특수경우로 중첩된다** |
    | 변위 | `E[(y−x)²]/Var(x) = (c(1−α)−1)² + c²α²` — **α만의 함수다.** 표준 단위로 재면 차원에 안 의존한다 |
    | 표준화 | 중앙값·MAD를 되돌리므로 러닝 표준화가 불변. **셔플의 미덕을 안 잃는다** |

    **세 번째가 두 번째를 근사로 만든다** — MAD 되돌리기가 분포 모양에 따라
    차원마다 조금씩 다르게 걸린다. 그래서 `realized_displacement()`가 실현
    변위를 재서 보고한다 (예측 N).
    """
    X = s.X.copy()
    x = X[:, d].astype(np.float64)
    med0 = float(np.median(x))
    mad0 = float(np.median(np.abs(x - med0)))
    u = x - med0
    v = rng.permutation(u)
    y = (v if alpha >= 1.0 else
         ((1.0 - alpha) * u + alpha * v)
         / float(np.sqrt((1.0 - alpha) ** 2 + alpha ** 2)))
    # (중앙값, MAD)를 원본에 정확히 맞춘다 — 러닝 표준화를 안 건드리려고
    m1 = float(np.median(y))
    d1 = float(np.median(np.abs(y - m1)))
    y = (y - m1) * (mad0 / d1 if d1 > 1e-12 else 1.0) + med0
    X[:, d] = y.astype(X.dtype)
    tag = "dim_shuffle" if alpha >= 1.0 else f"dim_mix(α={alpha:g})"
    return mr.ScaleSeries(
        track=s.track, scale=s.scale, X=X, edges=s.edges, names=s.names,
        unit_s=s.unit_s, m_units=s.m_units, causal=s.causal,
        noncausal_span_s=dict(s.noncausal_span_s),
        n_frames_per_unit=s.n_frames_per_unit,
        warnings=s.warnings + [f"{tag}: {s.names[d]}"])


def solve_alpha(s: "mr.ScaleSeries", d: int, target: float, seed: int,
                tol: float = 1e-3) -> tuple[float, float, bool]:
    """차원 `d`가 **목표 변위 `target`**(z 단위)에 닿는 `α`를 이분 탐색으로 푼다.

    ## 왜 필요한가 — 첫 구현이 선언한 성질을 **못 냈다**

    §6-a는 *"표준 단위 변위가 차원에 안 의존한다"*를 선언했고, 근거로
    `E[(y−x)²]/Var(x)`가 α만의 함수라는 해석식을 들었다. **그 식이 쓰는 것은
    분산인데 예측기가 표준화에 쓰는 것은 MAD다.** 둘의 비는 분포 모양에 따라
    다르므로, MAD를 되돌려도 z 공간 변위가 차원마다 갈린다. 계기 점검 실측
    (`cry of viyella`, frame, 20차원):

        α      변위 중앙   변동계수   변위↔분산 ρ
        0.25    0.427      63.7%      0.484
        0.50    0.983      53.7%      0.484
        1.00    1.901      55.8%      0.481

    **α를 바꿔도 분산 상관이 안 움직인다** — 상대 패턴이 α가 아니라 분포 모양으로
    정해지기 때문이다. 즉 첫 구현은 §6-a의 **의도**는 맞고 **연산**이 틀렸다.

    ## 고친 방식 — 목표를 선언하고 α를 푼다

    `target`은 **선언된 값**이고 α는 거기서 **유도된다.** 출력을 보고 고르는 것이
    아니므로 [D-21]에 안 걸린다 — [M-34]가 `T`·`σ`를 무차원 배수로 잡은 것과
    같은 형태다.

    반환 `(α, 실현 변위, 도달 여부)`. **α=1에서도 목표에 못 닿으면 그대로
    보고한다** — 목표를 낮춰 구제하지 않는다.
    """
    lo, hi = 0.0, 1.0
    top = realized_displacement(s, shuffled(s, d, np.random.default_rng(seed), 1.0), d)
    if not np.isfinite(top) or top < target:
        return 1.0, float(top), False
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        got = realized_displacement(
            s, shuffled(s, d, np.random.default_rng(seed), mid), d)
        if abs(got - target) < tol:
            return mid, float(got), True
        lo, hi = (mid, hi) if got < target else (lo, mid)
    mid = 0.5 * (lo + hi)
    return mid, float(realized_displacement(
        s, shuffled(s, d, np.random.default_rng(seed), mid), d)), True


def realized_displacement(s: "mr.ScaleSeries", s2: "mr.ScaleSeries", d: int) -> float:
    """**그 차원 자신의 표준 단위**로 잰 실현 변위. 예측 N ①이 이걸 본다.

    `√( mean((y−x)²) ) / MAD(x)`. 설계가 목표한 것이 성립하면 이 값이 차원
    간에 거의 같아야 한다 — **분산이 곱해 들어오면 안 된다.**
    """
    x = s.X[:, d].astype(np.float64)
    y = s2.X[:, d].astype(np.float64)
    mad = float(np.median(np.abs(x - np.median(x)))) * 1.4826
    if mad < 1e-12:
        return float("nan")
    return float(np.sqrt(np.mean((y - x) ** 2)) / mad)


def topk_of(series: "mr.ScaleSeries", lens: str, params: dict | None):
    """상위 k를 받는다. `params`가 있으면 **보정을 다시 안 한다.**

    셔플본에서 재보정하면 보정이 교란 효과를 흡수해 가린다. 그래서 원본의
    `T`·`σ`를 고정해서 쓴다 (§4-k 선언).
    """
    st = pred.setup(series)
    if st is None:
        return None, None
    eng = pred.Engine(st, [lens])
    if params is None:
        cal = pred.calibrate(eng)
        params = {lens: cal["lens"][lens]}
    r = pred.run(eng, params, keep_topk=True)
    out = {"topk_idx": r["topk"][lens]["idx"], "topk_w": r["topk"][lens]["w"],
            "m_units": np.int32(series.m_units)}
    # 차원 수만큼(20회) Engine을 새로 만드므로 GPU 텐서를 명시적으로 놓아 준다.
    # 안 하면 캐싱 할당자가 못 돌려주고 실제로 CUDA OOM이 났다
    import gc
    import torch
    del eng, r
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, params


def score_i(doc: dict) -> dict:
    """예측 I 채점 — **트랙을 블록으로 묶은 풀링 Spearman.** 규칙은 `a3ec7ea`에 고정."""
    from scipy.stats import rankdata, spearmanr

    keys = ("retrieval_proximity", "predicted", "variance")
    xs = {k: [] for k in keys}
    ys: list[float] = []
    per = {}
    for tr, v in doc["track"].items():
        dis = np.asarray(v["disruption"], dtype=float)
        ok = np.isfinite(dis)
        if ok.sum() < 5:
            continue
        row = {}
        for k in keys:
            a = np.asarray(v[k], dtype=float)
            m = ok & np.isfinite(a)
            rho, p = spearmanr(a[m], dis[m])
            row[k] = {"rho": float(rho), "p": float(p), "n": int(m.sum())}
            xs[k].extend(rankdata(a[m]).tolist())
        ys.extend(rankdata(dis[ok]).tolist())
        per[tr] = row

    out = {"per_track": per, "n": len(ys)}
    for k in keys:
        if len(xs[k]) == len(ys) and len(ys) >= 5:
            rho, p = spearmanr(xs[k], ys)
            out[k] = {"rho": float(rho), "p": float(p)}
    a = out.get("retrieval_proximity", {})
    out["verdict"] = ("성립" if a.get("rho", 0) > 0 and a.get("p", 1) < 0.05
                      else "불성립")
    out["rule"] = ("주 판정은 retrieval_proximity. 트랙 내 순위로 바꾼 뒤 풀링 Spearman. "
                   "ρ>0 & p<0.05면 성립. 커밋 a3ec7ea에 고정. "
                   "predicted·variance는 보조이고 판정에 안 쓴다")
    return out


def score_no(doc: dict, ref_rho: float = 0.927, ref_n: int = 80) -> dict:
    """§6-a 예측 **N**·**O** 채점. 선언은 커밋 `c8c16c6`에 잠겨 있다.

    **N 불성립이면 O는 판정 불가다** ([D-19]) — 설계가 목표한 것(분산 교란
    제거)을 못 했으면 O의 값을 해석할 수 없다.
    """
    from scipy.stats import norm, rankdata, spearmanr

    I = doc["I"]
    disp = [v for t in doc["track"].values()
            for v in np.asarray(t.get("displacement", []), dtype=float)
            if np.isfinite(v)]
    cv = (float(np.std(disp) / np.mean(disp)) if len(disp) and np.mean(disp) > 0
          else float("nan"))

    # N② — 분산 상관이 §4-k(0.927)보다 유의하게 낮은가. Fisher z 양표본
    rho = float(I.get("variance", {}).get("rho", np.nan))
    n = int(I.get("n", 0))
    # **선언은 `|ρ|`다** (§6-a 예측 N②). 부호 있는 ρ를 쓰면 관대해진다 —
    # 등크기 교란에서 상관이 음수로 뒤집힐 수 있고(저분산 차원이 더 크게
    # 무너진다), 그러면 "분산이 여전히 지배한다"를 "낮아졌다"로 읽게 된다
    if np.isfinite(rho) and n > 3 and ref_n > 3:
        z = ((np.arctanh(abs(rho)) - np.arctanh(abs(ref_rho)))
             / np.sqrt(1 / (n - 3) + 1 / (ref_n - 3)))
        pN = float(norm.cdf(z))          # 단측: |ρ|가 낮아졌는가
    else:
        z, pN = float("nan"), float("nan")
    N = {"displacement_cv": cv, "variance_rho": rho, "variance_abs_rho": abs(rho),
         "reference_rho": ref_rho,
         "fisher_z": float(z), "p": pN,
         "rule": "**|ρ|**가 §4-k의 0.927보다 유의하게 낮다 (Fisher z 단측 p<0.05)",
         "verdict": "성립" if np.isfinite(pN) and pN < 0.05 else "불성립"}

    # O — blocked Spearman < 0 + 트랙 내 순열 null
    # **렌즈 부분공간 밖 차원을 뺀다** ([L-30]). 그 차원들의 교란량은 해석적
    # 0이고 관측이 아니다 — 계기 점검의 재료지 상관의 재료가 아니다. 안 빼면
    # 상관이 "안/밖 구분"을 재고, 실제로 **부호가 뒤집혔다**:
    #
    #     L_spectral  전체 20차원 ρ=+0.664  →  렌즈 안 5차원 ρ=−0.325
    #     L_space     전체 20차원 ρ=+0.615  →  렌즈 안 3차원 ρ=−0.375
    #
    # `L_all`은 20차원 전부가 안이라 값이 안 바뀐다 — 그래서 주 조건에서는
    # 이 결함이 **안 보였다.**
    blocks, ys, per = [], [], {}
    for tr, v in doc["track"].items():
        a = np.asarray(v["retrieval_proximity"], dtype=float)
        b = np.asarray(v["disruption"], dtype=float)
        inside = np.zeros(len(a), dtype=bool)
        inside[pred.lens_index(list(v["names"]), doc["lens"])] = True
        m = np.isfinite(a) & np.isfinite(b) & inside
        if m.sum() < 3:
            continue
        blocks.append(rankdata(a[m]))
        ys.extend(rankdata(b[m]).tolist())
        per[tr] = float(spearmanr(a[m], b[m]).statistic)
    if blocks:
        xs = np.concatenate(blocks)
        obs = float(spearmanr(xs, ys).statistic)
        # null은 **트랙 안에서만** 섞는다 — 트랙 간 순위를 섞으면 트랙 효과가
        # 귀무분포에 섞여 들어가 검정이 관대해진다
        rng = np.random.default_rng(SEED)
        null = np.array([
            spearmanr(np.concatenate([rng.permutation(bl) for bl in blocks]),
                      ys).statistic
            for _ in range(2000)])
        pO = float((null <= obs).mean())            # 단측: 음수 방향
    else:
        obs, pO = float("nan"), float("nan")
    neg = sum(v < 0 for v in per.values())
    O = {"blocked_rho": obs, "perm_null_p": pO, "per_track": per,
         "n_negative": neg, "n_tracks": len(per), "n_dims_scored": len(ys),
         "note": "렌즈 부분공간 안 차원만 센다 — 밖은 해석적 0이라 관측이 아니다 [L-30]",
         "rule": "blocked Spearman < 0 + 순열 null 단측 p<0.05. 보조로 부호 4/4",
         "verdict": ("판정 불가 — N이 불성립이다 [D-19]" if N["verdict"] != "성립"
                     else "성립" if np.isfinite(obs) and obs < 0 and pO < 0.05
                     else "불성립"),
         "if_null": ("불성립이면 §4-k 부분상관 −0.360이 분산 잔재였다는 기록이 "
                     "되고, §4-l 개명에 붙은 해석을 취소한다. 이름은 안 되돌린다")}
    return {"N": N, "O": O}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="§4-k/§6-a 차원별 합성 교란")
    ap.add_argument("--track")
    ap.add_argument("--scale", default="frame")
    ap.add_argument("--lens", default=pred.REFERENCE_LENS)
    ap.add_argument("--target", type=float, default=None,
                    help="§6-a 목표 변위(z 단위). 주면 α를 차원마다 푼다")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="§4-k 호환 — 고정 혼합 계수. 1.0이면 순수 셔플")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="dim_probe.json")
    args = ap.parse_args()

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    print("⚠ 이 검사는 **`retrieval_proximity`가 검색 민감도를 가리키는가**에만 답한다 ([D-19]).")
    print("   \"어느 대역이 음악적으로 중요한가\"는 여전히 판정 불가다 —")
    print("   셔플된 특징 벡터에 대응하는 오디오가 없다\n")

    doc: dict = {"note": ("차원별 교란. **§4-k의 '모든 차원에 동일한 강도가 "
                          "구성상 보장된다'는 자기 실행 결과로 반증됐다** "
                          "(교란량~분산 ρ=0.927). §6-a는 목표 변위를 선언하고 "
                          "α를 차원마다 풀어 z 공간 변위를 맞춘다"),
                 "scale": args.scale, "lens": args.lens, "seed": SEED,
                 "target_displacement": args.target,
                 "alpha_fixed": (None if args.target is not None else args.alpha),
                 "track": {}}

    for p in mr.target_paths(args.track):
        if p.name not in reg:
            continue
        series = mr.build_track(p, device=args.device, scales=[args.scale])
        s = series.get(args.scale)
        if s is None:
            continue
        base, params = topk_of(s, args.lens, None)
        if base is None:
            print(f"▸ {p.name} — {args.scale}를 못 돌린다")
            continue

        z = CURVES / f"{p.stem}__{args.scale}__{args.lens}.npz"
        zz = np.load(z, allow_pickle=False) if z.exists() else None
        anc = (np.nanmean(_prox(zz), axis=0) if zz is not None and _prox(zz) is not None else np.full(s.X.shape[1], np.nan))
        prd = (np.nanmean(zz["dim_predicted"], axis=0) if zz is not None
               and "dim_predicted" in zz else np.full(s.X.shape[1], np.nan))
        # 차원의 표준화 분산 — (b) 기전의 직접 검사
        med = np.median(s.X, axis=0)
        mad = np.median(np.abs(s.X - med), axis=0) * 1.4826
        sc = np.maximum(mad, pred.SCALE_FLOOR_REL * np.abs(med)).clip(min=1e-9)
        var = np.var(np.clip((s.X - med) / sc, -pred.Z_CLIP, pred.Z_CLIP), axis=0)

        # 계기 점검용 — 이 렌즈의 부분공간 **밖** 차원은 교란량이 정확히 0이어야
        # 한다. 해석적 0이고, 아니면 구현 결함이다 ([M-38] `mono_fold` 형태)
        inside = set(pred.lens_index(list(s.names), args.lens).tolist())

        dis, disp, alphas, reach = [], [], [], []
        for d in range(s.X.shape[1]):
            if args.target is None:
                a = args.alpha
                ok = True
            else:
                a, _, ok = solve_alpha(s, d, args.target, SEED + d)
            alphas.append(a)
            reach.append(bool(ok))
            rng = np.random.default_rng(SEED + d)
            s2 = shuffled(s, d, rng, a)
            disp.append(realized_displacement(s, s2, d))
            got, _ = topk_of(s2, args.lens, params)
            if got is None:
                dis.append(np.nan)
                continue
            n = min(len(base["topk_idx"]), len(got["topk_idx"]))
            ov = ld.overlap({k: v[:n] if hasattr(v, "__len__") else v
                             for k, v in base.items()},
                            {k: v[:n] if hasattr(v, "__len__") else v
                             for k, v in got.items()}, int(s.m_units))
            dis.append(1.0 - ov["binned"]["p50"])

        out_dims = [i for i in range(s.X.shape[1]) if i not in inside]
        leak = max((abs(dis[i]) for i in out_dims
                    if np.isfinite(dis[i])), default=0.0)
        doc["track"][p.stem] = {
            "names": list(s.names), "disruption": dis, "displacement": disp,
            "retrieval_proximity": anc.tolist(), "predicted": prd.tolist(),
            "variance": var.tolist(), "n_units": int(s.n),
            "n_dims_outside_lens": len(out_dims), "max_outside_leak": leak,
            "instrument_ok": bool(leak == 0.0),
            "alpha": alphas, "target_reached": reach,
            "target": args.target, "n_target_reached": int(sum(reach))}
        if out_dims:
            print(f"   계기 점검 — 렌즈 밖 {len(out_dims)}차원 최대 교란 "
                  f"{leak:.4f} {'✓' if leak == 0.0 else '← **구현 결함**'}")
        print(f"   실현 변위 (표준 단위) 중앙 {np.nanmedian(disp):.3f} · "
              f"변동계수 {np.nanstd(disp) / max(np.nanmean(disp), 1e-12):.1%}"
              + ("" if args.target is None
                 else f" · 목표 {args.target} 도달 {sum(reach)}/{len(reach)}"))

        order = np.argsort(-np.asarray(dis, dtype=float))
        print(f"▸ {p.name}   ({args.scale}, {args.lens}, {s.n} 단위)")
        print(f"   {'차원':16}{'교란':>8}{'근접도':>9}{'predicted':>11}{'분산':>8}")
        for i in order[:6]:
            print(f"   {s.names[i]:16}{dis[i]:8.3f}{anc[i]:9.3f}{prd[i]:11.3f}"
                  f"{var[i]:8.3f}")
        print(f"   {'…':16}")
        for i in order[-3:]:
            print(f"   {s.names[i]:16}{dis[i]:8.3f}{anc[i]:9.3f}{prd[i]:11.3f}"
                  f"{var[i]:8.3f}")
        print()

    doc["I"] = score_i(doc)
    h = doc["I"]
    print("━━ 예측 I — 검색 근접도가 높은 차원을 셔플할수록 교란이 큰가")
    print(f"   {'트랙':24}{'ρ(근접도)':>11}{'ρ(predicted)':>14}{'ρ(분산)':>10}")
    for tr, v in h["per_track"].items():
        print(f"   {tr[:22]:24}{v['retrieval_proximity']['rho']:11.3f}"
              f"{v['predicted']['rho']:14.3f}{v['variance']['rho']:10.3f}")
    for k, lab in (("retrieval_proximity", "**주 판정** 검색 근접도"), ("predicted", "보조 predicted"),
                   ("variance", "보조 분산")):
        if k in h:
            print(f"   {lab:24} n={h['n']}  ρ={h[k]['rho']:+.3f}  p={h[k]['p']:.4f}")
    print(f"   → **{h['verdict']}**\n")

    doc["NO"] = score_no(doc)
    N, O = doc["NO"]["N"], doc["NO"]["O"]
    print("━━ §6-a 예측 N — 크기 축이 실제로 사라졌는가 (선언 c8c16c6)")
    print(f"   실현 변위 변동계수 {N['displacement_cv']:.1%}")
    print(f"   분산 상관 |ρ|={N['variance_abs_rho']:.3f} (ρ={N['variance_rho']:+.3f}) "
          f"vs §4-k 0.927  Fisher z={N['fisher_z']:+.2f}  p={N['p']:.4g}"
          f" → **{N['verdict']}**")
    print("━━ §6-a 예측 O — retrieval_proximity가 검색 민감도를 가리키는가")
    print(f"   blocked ρ={O['blocked_rho']:+.3f}  순열 null p={O['perm_null_p']:.4f}"
          f"  부호 음수 {O['n_negative']}/{O['n_tracks']} → **{O['verdict']}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
