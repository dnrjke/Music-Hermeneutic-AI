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

## 셔플이 맞는 이유

| | |
|---|---|
| **크기가 파라미터가 아니다** | 완전 파괴 한 번. **모든 차원에 동일한 강도가 구성상 보장된다** |
| **주변 분포가 정확히 보존된다** | 순열은 다중집합을 보존 → 중앙값·MAD 불변 → 표준화 불변 |
| **방향이 하나다** | 한 번에 한 차원 |
| **오디오 교란이 없다** | 폭·ΔLUFS·필터 예리도·특징 커버리지 전부 해당 없음 |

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
  python src/dim_probe.py                    # 대상 4곡 × 20차원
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


def shuffled(s: "mr.ScaleSeries", d: int, rng) -> "mr.ScaleSeries":
    """차원 `d`의 시간 순서만 깬 사본. **다중집합이 보존되므로 표준화가 안 바뀐다.**"""
    X = s.X.copy()
    X[:, d] = X[rng.permutation(len(X)), d]
    return mr.ScaleSeries(
        track=s.track, scale=s.scale, X=X, edges=s.edges, names=s.names,
        unit_s=s.unit_s, m_units=s.m_units, causal=s.causal,
        noncausal_span_s=dict(s.noncausal_span_s),
        n_frames_per_unit=s.n_frames_per_unit,
        warnings=s.warnings + [f"dim_shuffle: {s.names[d]}"])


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


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="§4-k 차원별 합성 교란 — 예측 I")
    ap.add_argument("--track")
    ap.add_argument("--scale", default="frame")
    ap.add_argument("--lens", default=pred.REFERENCE_LENS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="dim_probe.json")
    args = ap.parse_args()

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    print("⚠ 이 검사는 **`retrieval_proximity`가 검색 민감도를 가리키는가**에만 답한다 ([D-19]).")
    print("   \"어느 대역이 음악적으로 중요한가\"는 여전히 판정 불가다 —")
    print("   셔플된 특징 벡터에 대응하는 오디오가 없다\n")

    doc: dict = {"note": ("차원별 시간 셔플. 크기가 파라미터가 아니라 모든 차원에 "
                          "동일한 강도가 구성상 보장된다"),
                 "scale": args.scale, "lens": args.lens, "seed": SEED, "track": {}}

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

        dis = []
        for d in range(s.X.shape[1]):
            rng = np.random.default_rng(SEED + d)
            got, _ = topk_of(shuffled(s, d, rng), args.lens, params)
            if got is None:
                dis.append(np.nan)
                continue
            n = min(len(base["topk_idx"]), len(got["topk_idx"]))
            ov = ld.overlap({k: v[:n] if hasattr(v, "__len__") else v
                             for k, v in base.items()},
                            {k: v[:n] if hasattr(v, "__len__") else v
                             for k, v in got.items()}, int(s.m_units))
            dis.append(1.0 - ov["binned"]["p50"])

        doc["track"][p.stem] = {
            "names": list(s.names), "disruption": dis,
            "retrieval_proximity": anc.tolist(), "predicted": prd.tolist(),
            "variance": var.tolist(), "n_units": int(s.n)}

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
    print(f"   → **{h['verdict']}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
