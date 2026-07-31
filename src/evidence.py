"""§4-h — 증거 분해. **차원 묶음을 받는다. "대역 분석기"가 아니다.**

`src/predictor.py`가 저장한 차원별 두 양을 읽어 임의의 묶음(대역·렌즈·개별
특징)으로 접는다. 대역은 그중 한 묶음일 뿐이다.

```
retrieval_proximity[t,d] = 1 − (Σ_τ w_τ · 컨텍스트거리²_d) / (후보 평균 컨텍스트거리²_d)
predicted[t,d] = 1 − (Σ_τ ρ_τ · 타깃오차²_d)     / (후보 평균 타깃오차²_d)
```

## ⚠ 관측과 해석을 나눠 적는다 ([D-24])

**관측 문장은 여기까지다:**

| | 관측되는 것 |
|---|---|
| `retrieval_proximity` 높음 | 뽑힌 과거들이 그 차원에서 **유난히 가깝다** |
| `predicted` 낮음 | 그 차원의 **다음 값을 못 맞혔다** |

**해석 가설(별개 문장으로만)**: 이것이 인간 청취에서 말하는 "골자·리듬감·역할"
및 "전개·멜로디"와 대응할 가능성이 있다.

## ⚠ `retrieval_proximity`는 §4-k까지 `anchor`(검색 앵커)라고 불렸다 — 이름을 내렸다 ([L-27])

차원을 하나씩 셔플해 검증했더니 **불성립**이었고(예측 I, ρ=+0.182, p=0.106),
차원 분산을 통제하면 부분상관이 **−0.360**(p=0.001, 4곡 전부)으로 **부호가
뒤집힌다.** 이 값이 높다는 것은 *"그 좌표가 검색을 떠받친다"*가 아니라
**"그 좌표가 검색을 가르지 않는다"**에 가깝다.

**계산과 서술은 그대로 유효하다. 바뀐 것은 이름 하나다.**
§4-h~k의 산출물(`out/evidence_*.json` · `out/anchor_*.json`)은 **옛 이름으로
기록돼 있다** — 어느 판이 어느 이름으로 나왔는지 섞지 않기 위해 그대로 둔다.

**"알맹이가 mid에 있다"로 승격시키지 않는다.** 이 파일이 낼 수 있는 최대는
*"mid 대역의 앵커 기여가 가장 크다"*이고, 그 위의 어떤 문장도 해석이다.

## 이름에 `role`을 쓰지 않는다

`evidence`는 **계산된 양**(검색 증거·예측 증거)을 가리키고 `role`은 **의미
기능**을 가리킨다. 후자는 [D-20]이 금지하는 유형 명명이다. 같은 이유로
"Structural Stability"·"Local Novelty" 같은 이름을 만들지 않는다 — **게다가
그 둘은 새 양이 아니다**(각각 거친 스케일의 `retrieval_proximity`, `predicted`의 여집합).

## 산출은 **연속 지도**다

`t`가 단위 인덱스이므로 묶음으로 접으면 그대로 `묶음 × 시간` 지도다.
이산 라벨이 아니다 — "이 구간은 저역 파트"가 아니라 "이 시점에서 저역의 앵커
기여가 0.42"로 읽는다. 여기에 **앵커 1위 묶음의 시간 궤적**(argmax 곡선)을
더한다.

사용:
  python src/evidence.py                      # 대역 묶음, 전 트랙
  python src/evidence.py --group lens         # 렌즈 묶음으로
  python src/evidence.py --scale bar
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import predictor as pred        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CURVES = OUT / "predictor"
_NAME = re.compile(r"^(?P<track>.+)__(?P<scale>[^_]+)__(?P<lens>L_[a-z]+)\.npz$")

# 대역 묶음 — `features.ONSET_BANDS`와 **같은 경계**를 쓴다. 새 경계를 만들면
# 그걸 왜 그렇게 잡았는지가 새 자유 파라미터가 된다 ([D-21]).
#
# ⚠ 대역 폭이 통제되지 않는다: 2.0 / 4.1 / 3.3 옥타브. `broadband`는 대역에
#   안 붙는 일곱이라 따로 둔다 — 섞으면 대역 순위가 비대역 특징에 끌려간다.
BANDS: dict[str, list[str]] = {
    "30-120": ["superflux:low", "lowratio", "crest:30"],
    "120-2000": ["superflux:mid", "bandratio:120", "crest:120",
                 "bandratio:500", "crest:500"],
    "2000-20000": ["superflux:high", "bandratio:2000", "crest:2000",
                   "highratio", "crest:8000"],
    "broadband": ["superflux", "centroid", "flatness", "hpss:perc",
                  "midside", "width", "corr"],
}
BAND_OCTAVES = {"30-120": 2.0, "120-2000": 4.1, "2000-20000": 3.3}


def groups(kind: str, names: list[str]) -> dict[str, list[int]]:
    """묶음 이름 → 특징 인덱스. **여기가 일반화 지점이다.**"""
    if kind == "band":
        return {g: [names.index(n) for n in fs if n in names]
                for g, fs in BANDS.items()}
    if kind == "lens":
        return {ln: pred.lens_index(names, ln).tolist() for ln in pred.LENS_ORDER}
    if kind == "feature":
        return {n: [i] for i, n in enumerate(names)}
    raise ValueError(f"묶음 종류 불명: {kind}")


def load(scale: str, lens: str) -> dict:
    out = {}
    for p in sorted(CURVES.glob(f"*__{scale}__{lens}.npz")):
        m = _NAME.match(p.name)
        z = np.load(p, allow_pickle=False)
        if not any(k in z for k in ("dim_retrieval_proximity",
                                                    "dim_proximity", "dim_anchor")):
            continue
        out[m["track"]] = z
    return out


def _proximity(z):
    """`dim_retrieval_proximity`. 옛 산출물의 `dim_anchor`도 읽는다 ([L-27] 개명)."""
    for k in ("dim_retrieval_proximity", "dim_proximity", "dim_anchor"):
        if k in z:
            return z[k]
    raise KeyError("근접도 배열이 없다 — src/predictor.py를 다시 돌린다")


def fold(z, gs: dict[str, list[int]]) -> dict:
    """묶음별 연속 곡선. **차원별 평균으로 접는다** — 묶음 크기 차이를 지운다."""
    a, p = _proximity(z), z["dim_predicted"]
    return {g: {"retrieval_proximity": np.nanmean(a[:, idx], axis=1),
                "predicted": np.nanmean(p[:, idx], axis=1)}
            for g, idx in gs.items() if idx}


def _q(v) -> dict:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    return {"p10": float(np.percentile(v, 10)), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90))}


def trajectory(curves: dict, times: np.ndarray, bands: list[str]) -> dict:
    """앵커 1위 묶음의 시간 궤적 — 지도의 argmax 곡선.

    **곡 안에서 앵커가 묶음 사이를 옮겨 다니는지**를 본다. 이건 지도의 요약이지
    새 양이 아니다. 그리고 **이산 라벨이 아니다** — 곡선(`curves`)이 원본이고
    이건 읽는 법 하나일 뿐이다.
    """
    M = np.stack([curves[b]["retrieval_proximity"] for b in bands], axis=1)
    ok = np.isfinite(M).all(axis=1)
    top = np.full(len(M), -1, dtype=int)
    top[ok] = M[ok].argmax(axis=1)
    share = {b: float((top == i).mean()) for i, b in enumerate(bands)}
    # 1위가 바뀌는 횟수 — 앵커가 실제로 이동하는가
    v = top[top >= 0]
    switches = int((np.diff(v) != 0).sum()) if len(v) > 1 else 0
    return {"share": share, "n_switches": switches,
            "n_units": int(ok.sum()),
            "switch_rate_per_min": (switches / max(times[-1] - times[0], 1e-9) * 60
                                    if len(times) > 1 else None)}


MID, HIGH = "120-2000", "2000-20000"


def score(entry: dict, z) -> dict:
    """§4-h 사전 예측 D·E·F 채점 + **사후 보조 진단**.

    D·E·F는 커밋 `70d71da`/`12e54e4`에 고정된 대로만 채점한다.

    **보조 진단은 결과를 본 뒤에 추가한 것이고 판정 기준이 아니다.** F가
    "순위가 다른가"라는 **이산** 기준이라, 값이 붙어 있으면 잡음으로도 깨지고
    잡음으로도 성립한다. 그래서 두 양이 실제로 얼마나 겹치는지를 상관으로
    같이 낸다 — **F를 대체하지 않고 F를 읽는 눈금으로만 쓴다** ([D-21]).
    """
    g = entry["group"]
    a = {k: g[k]["retrieval_proximity"]["median"] for k in g}
    p = {k: g[k]["predicted"]["median"] for k in g}
    ra = sorted(a, key=lambda k: -a[k])
    rp = sorted(p, key=lambda k: -p[k])
    out = {"retrieval_proximity_rank": ra, "predicted_rank": rp,
           "D_retrieval_proximity_mid_over_high": bool(a.get(MID, 0) > a.get(HIGH, 0)),
           "E_predicted_high_under_mid": bool(p.get(HIGH, 1) < p.get(MID, 0)),
           "F_ranks_differ": bool(ra != rp)}
    A, B = _proximity(z), z["dim_predicted"]
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    if ok.sum() > 10:
        A, B = A[ok], B[ok]
        out["aux_corr_dim"] = float(np.corrcoef(A.mean(0), B.mean(0))[0, 1])
        out["aux_corr_unit"] = float(np.corrcoef(A.mean(1), B.mean(1))[0, 1])
        out["aux_note"] = ("사후 보조. 판정 기준이 아니다 — F를 읽는 눈금이다. "
                           "차원별 상관이 높으면 F의 순위 차이는 값이 붙은 상태의 "
                           "뒤바뀜이지 두 양이 다른 것을 잰다는 뜻이 아니다")
    return out


def plot(scale: str, lens: str, data: dict, dest: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for cand in ("Malgun Gothic", "Yu Gothic", "MS Gothic", "DejaVu Sans"):
        if any(f.name == cand for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    tracks = sorted(data)
    fig, axes = plt.subplots(len(tracks), 2, figsize=(15, 2.4 * len(tracks)),
                             squeeze=False)
    colors = {"30-120": "#c0392b", "120-2000": "#16a085",
              "2000-20000": "#2980b9", "broadband": "#7f8c8d"}
    for row, tr in zip(axes, tracks):
        cur, t = data[tr]["curves"], data[tr]["times"]
        for ax, key, title in zip(row, ("retrieval_proximity", "predicted"),
                                  ("검색 근접도 (뽑힌 과거가 이 차원에서 가깝다)",
                                   "예측 설명력 (이 차원의 다음을 맞혔다)")):
            for g, c in cur.items():
                ax.plot(t, c[key], lw=0.7, alpha=0.85,
                        color=colors.get(g, "#000"), label=g)
            ax.set_title(f"{tr[:26]} — {title}", fontsize=8)
            ax.grid(alpha=0.2)
            ax.set_ylabel(key)
        row[0].legend(fontsize=6.5, loc="lower right", ncol=2)
    axes[-1, 0].set_xlabel("초")
    axes[-1, 1].set_xlabel("초")
    fig.suptitle(f"{scale} · {lens} — 관측이다. 인간 청취 개념과의 대응은 해석 가설 ([D-24])",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(dest, dpi=125)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="§4-h 증거 분해")
    ap.add_argument("--group", default="band", choices=["band", "lens", "feature"])
    ap.add_argument("--scale", default="frame")
    ap.add_argument("--lens", default=pred.REFERENCE_LENS)
    ap.add_argument("--json", default="evidence.json")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    zs = load(args.scale, args.lens)
    if not zs:
        print(f"out/predictor/*__{args.scale}__{args.lens}.npz 에 dim_retrieval_proximity가 없다. "
              "src/predictor.py를 다시 돌린다")
        return

    print("⚠ 아래는 **관측**이다 ([D-24]). 인간 청취의 '골자·역할'/'전개·멜로디'와의")
    print("   대응은 해석 가설이며 별개 문장으로만 붙인다. "
          "\"알맹이가 X에 있다\"로 승격시키지 말 것\n")
    print(f"묶음 = {args.group} · 스케일 = {args.scale} · 렌즈 = {args.lens}")

    doc: dict = {"note": ("관측만 적는다. 인간 청취 개념과의 대응은 해석 가설이다 "
                          "([D-24])"),
                 "group_kind": args.group, "scale": args.scale, "lens": args.lens,
                 "bands": BANDS, "band_octaves": BAND_OCTAVES, "track": {}}
    data: dict = {}
    for tr, z in zs.items():
        names = [str(v) for v in z["feature_names"]]
        gs = groups(args.group, names)
        cur = fold(z, gs)
        t = z["times"]
        data[tr] = {"curves": cur, "times": t}
        keys = [g for g in gs if g in cur]
        entry = {"n_units": int(len(t)),
                 "group": {g: {"n_features": len(gs[g]),
                               "retrieval_proximity": _q(cur[g]["retrieval_proximity"]),
                               "predicted": _q(cur[g]["predicted"])} for g in keys}}
        if args.group == "band":
            entry["trajectory"] = trajectory(cur, t, keys)
            entry["score"] = score(entry, z)
        doc["track"][tr] = entry

        print(f"\n▸ {tr}   ({len(t)} 단위)")
        print(f"   {'묶음':14}{'특징':>4}{'proximity p10/중앙/p90':>26}"
              f"{'predicted p10/중앙/p90':>28}")
        for g in keys:
            a, p = entry["group"][g]["retrieval_proximity"], entry["group"][g]["predicted"]
            print(f"   {g:14}{entry['group'][g]['n_features']:>4}"
                  f"{a['p10']:9.3f}{a['median']:8.3f}{a['p90']:9.3f}"
                  f"{p['p10']:11.3f}{p['median']:8.3f}{p['p90']:9.3f}")
        if args.group == "band":
            tj = entry["trajectory"]
            sh = " · ".join(f"{k} {v:.0%}" for k, v in tj["share"].items())
            print(f"   앵커 1위 점유: {sh}")
            print(f"   1위 전환 {tj['n_switches']}회 "
                  f"({tj['switch_rate_per_min']:.1f}회/분)")
            sc_ = entry["score"]
            print(f"   예측  D {sc_['D_retrieval_proximity_mid_over_high']!s:5} · "
                  f"E {sc_['E_predicted_high_under_mid']!s:5} · "
                  f"F {sc_['F_ranks_differ']!s:5}"
                  f"   [보조] 차원별 r {sc_.get('aux_corr_dim', float('nan')):.3f} · "
                  f"단위별 r {sc_.get('aux_corr_unit', float('nan')):.3f}")
            print(f"      근접도    {' > '.join(sc_['retrieval_proximity_rank'])}")
            print(f"      predicted {' > '.join(sc_['predicted_rank'])}")

    if not args.no_plot and args.group == "band":
        plot(args.scale, args.lens, data,
             OUT / f"evidence_{args.group}_{args.scale}.png")
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
