"""§4-h 예측 G — **대역을 지우면 모델이 자기를 잃어버리는가.**

대역 제거본으로 예측기를 다시 돌려 `w_τ`가 **원본과 같은 과거**를 가리키는지
본다. 겹침이 크게 떨어지는 대역이 **검색 앵커를 나르는 대역**이다.

## 왜 log-loss 비교가 아니라 겹침인가

**대역을 지우면 예측 대상 벡터 자체가 퇴화한다** — 그 대역 특징이 상수에
가까워지고 표준화가 무너진다. 손실이 나빠져도 *"앵커를 잃어서"*인지
*"대상이 망가져서"*인지 못 가른다.

```
겹침(t) = Σ_τ min( w_원본(τ), w_제거(τ) )     상위 k 정규화 후
```

**대상도 손실도 안 건드리고 "이 대역을 지우면 내가 나를 잃어버리는가"만
묻는다.** 겹침 함수는 [M-37]이 렌즈 상보성에 쓴 것과 같은 것이다.

## ⚠ 이 검사의 교란 — 대역 폭이 통제되지 않는다 ([D-24])

```
30–120 Hz      2.0 옥타브
120–2000 Hz    4.1 옥타브   ← 가장 넓다
2000–20000 Hz  3.3 옥타브
```

**겹침이 mid에서 가장 크게 떨어져도 "앵커를 나르니까"가 아니라 "에너지를 가장
많이 지우니까"일 수 있다.** 그래서 ΔLUFS를 같이 낸다([M-32]).

> **판정 규칙은 결과를 보기 전에 고정돼 있다** (HANDOFF §4-h, 커밋 `12e54e4`):
> `bandstop_mid`가 **겹침 하락과 ΔLUFS 둘 다에서 최대**면 **관측이 교란됐다고
> 쓰고 G를 성립으로 읽지 않는다.**

## 관측과 해석 ([D-24])

이 파일이 낼 수 있는 최대는 **"X 대역 제거가 검색 겹침을 가장 크게
떨어뜨린다"**이다. 인간 청취의 backbone/"알맹이" 개념과의 대응은 **해석
가설**로만 붙고, 이 파일은 그것에 관여하지 않는다.

사용:
  python src/anchor_test.py                    # 대상 4곡 × 대역 3종
  python src/anchor_test.py --scale bar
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
import lens_validation as lv     # noqa: E402
import multirate as mr           # noqa: E402
import predictor as pred         # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

# 겨냥 대역 셋 + 대조. **결과를 보기 전에 고정** — [D-21]
PROBES = ["bandstop_low", "bandstop_mid", "bandstop_high"]
CONTROL = "noise"        # 거의 아무것도 안 지운다. 겹침의 천장을 준다
MATCHED = ["matched_low", "matched_mid", "matched_high"]   # §4-i. --matched


def run_on(series_map: dict, scale: str, lenses: list[str]) -> dict:
    """한 특징 집합에 대해 예측기를 돌려 상위 k를 받는다."""
    s = series_map.get(scale)
    if s is None:
        return {}
    st = pred.setup(s)
    if st is None:
        return {}
    eng = pred.Engine(st, lenses)
    cal = pred.calibrate(eng)
    params = {ln: cal["lens"][ln] for ln in lenses}
    r = pred.run(eng, params, keep_topk=True)
    return {ln: {"topk_idx": r["topk"][ln]["idx"],
                 "topk_w": r["topk"][ln]["w"],
                 "m_units": np.int32(s.m_units),
                 "times": r["times"]} for ln in lenses}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="§4-h 예측 G — 앵커 붕괴 검사")
    ap.add_argument("--track")
    ap.add_argument("--scale", default="frame")
    ap.add_argument("--lens", default=pred.REFERENCE_LENS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--matched", action="store_true",
                    help="§4-i — ΔLUFS를 맞춘 대역으로. 예측 G′")
    ap.add_argument("--json", default="anchor_test.json")
    args = ap.parse_args()

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    lenses = [args.lens]

    print("⚠ 관측만 적는다 ([D-24]). 이 파일이 낼 수 있는 최대는")
    print("   \"X 대역 제거가 검색 겹침을 가장 크게 떨어뜨린다\"이고,")
    print("   backbone/'알맹이' 개념과의 대응은 해석 가설로만 붙는다\n")
    print("⚠ 판정 규칙 (결과 이전 고정, 커밋 12e54e4): bandstop_mid가 겹침 하락과")
    print("   ΔLUFS **둘 다에서 최대**면 관측이 교란됐다고 쓰고 G를 성립으로 읽지 않는다\n")

    # ── 0단: **특징 추출을 먼저 몰아서 한다.**
    #    torch/CUDA가 올라온 뒤에 추출하면 RAM이 겹쳐 터진다 — 실제로 터졌다
    #    (`spectral_centroid`가 (1025, n) float64를 잡는다). 추출은 디스크에
    #    캐시되므로 1단은 그걸 읽기만 한다.
    import gc

    plans: dict = {}
    for p in mr.target_paths(args.track):
        if p.name not in reg:
            continue
        beat_s = lv.beat_seconds(p)
        tf = lv.transforms(beat_s)
        meta: dict = {}
        probes = list(PROBES)
        if args.matched:
            probes = []
            for nm, (fn, mm) in lv.matched_transforms(p).items():
                lo, hi = mm["stopband_hz"]
                # 캐시 이름에 실제 정지대역을 박는다 — 폭이 트랙·목표에 따라
                # 달라지므로 이름이 같으면 낡은 캐시를 조용히 읽게 된다
                key = f"{nm}_{lo:.0f}-{hi:.0f}"
                tf[key], meta[key] = fn, mm
                probes.append(key)
        plans[p] = (tf, probes, meta)
        for tname in ["identity"] + probes + [CONTROL]:
            lv.features_for(p, tname, tf[tname])
            gc.collect()
        if meta:
            w = " · ".join(f"{k.split('_')[1]} {v['stopband_hz'][0]:.0f}–"
                           f"{v['stopband_hz'][1]:.0f}Hz({v['width_oct']:.2f}oct,"
                           f"{v['dlufs']:+.2f}LU)" for k, v in meta.items())
            print(f"[매칭] {p.stem[:22]}  {w}")
    print()

    doc: dict = {"note": "log-loss가 아니라 w_τ 겹침. 대상도 손실도 안 건드린다",
                 "scale": args.scale, "lens": args.lens,
                 "probes": PROBES, "control": CONTROL,
                 "band_octaves": lv.BAND_OCTAVES, "track": {}}

    for p, (tf, probes, meta) in plans.items():
        base_F, _ = lv.features_for(p, "identity", tf["identity"])
        base = run_on(mr.build_track(p, device=args.device, scales=[args.scale],
                                     features=base_F), args.scale, lenses)
        if not base:
            print(f"▸ {p.name}  — {args.scale} 스케일을 못 돌린다")
            continue

        rows: dict = {}
        for tname in probes + [CONTROL]:
            F, dl = lv.features_for(p, tname, tf[tname])
            got = run_on(mr.build_track(p, device=args.device, scales=[args.scale],
                                        features=F), args.scale, lenses)
            if not got:
                continue
            a, b = base[args.lens], got[args.lens]
            n = min(len(a["topk_idx"]), len(b["topk_idx"]))
            za = {"topk_idx": a["topk_idx"][:n], "topk_w": a["topk_w"][:n],
                  "m_units": a["m_units"]}
            zb = {"topk_idx": b["topk_idx"][:n], "topk_w": b["topk_w"][:n],
                  "m_units": b["m_units"]}
            ov = ld.overlap(za, zb, int(a["m_units"]))
            rows[tname] = {"dlufs": dl, "octaves": lv.BAND_OCTAVES.get(tname),
                           "overlap_exact": ov["exact"], "overlap_binned": ov["binned"],
                           "n_units": int(n), "matched": meta.get(tname)}

        doc["track"][p.stem] = rows
        print(f"▸ {p.name}   ({args.scale}, {args.lens})")
        print(f"   {'조작':24}{'겹침(1마디폭)':>11}{'겹침(정확)':>11}{'ΔLUFS':>9}{'옥타브':>8}")
        for tname, v in rows.items():
            mm = v.get("matched")
            oc = (f"{mm['width_oct']:.2f}" if mm else
                  f"{v['octaves']:.1f}" if v["octaves"] else "—")
            print(f"   {tname:24}{v['overlap_binned'].get('p50', float('nan')):11.3f}"
                  f"{v['overlap_exact'].get('p50', float('nan')):11.3f}"
                  f"{v['dlufs']:9.2f}{oc:>8}")

        # 판정 — 규칙은 결과 이전에 고정돼 있다
        band_rows = {k: v for k, v in rows.items() if k in probes}
        if len(band_rows) == len(probes):
            worst = min(band_rows, key=lambda k: band_rows[k]["overlap_binned"]["p50"])
            fin = {k: v for k, v in band_rows.items() if np.isfinite(v["dlufs"])}
            loudest = min(fin, key=lambda k: fin[k]["dlufs"]) if fin else None
            is_mid = "mid" in worst
            # §4-h 규칙(교란)은 매칭 안 했을 때만 걸린다. §4-i에서는 ΔLUFS가
            # 같으므로 교란이 통제됐고, 남는 판정은 "mid가 최저인가"뿐이다
            conf = (not args.matched) and is_mid and (loudest is not None
                                                      and "mid" in loudest)
            spread = (max(v["overlap_binned"]["p50"] for v in band_rows.values())
                      - min(v["overlap_binned"]["p50"] for v in band_rows.values()))
            doc["track"][p.stem] = {
                "rows": rows, "worst_overlap": worst, "largest_dlufs_drop": loudest,
                "mid_is_worst": bool(is_mid), "overlap_spread": float(spread),
                "matched": bool(args.matched), "confounded": bool(conf)}
            note = ("  ⚠ **교란** — 겹침 하락과 ΔLUFS 둘 다 최대라 성립으로 "
                    "읽지 않는다" if conf else "")
            print(f"   → 겹침 최저: {worst} · ΔLUFS 최대 하락: {loudest} · "
                  f"대역 간 폭 {spread:.3f}{note}")
        print()

    # ── §4-i 예측 G′ 판정. **규칙은 커밋 80740fe에 결과 이전 고정돼 있다.**
    #    대역이 셋이라 특정 대역이 우연히 최저일 확률이 1/3이다:
    #      4/4 → 1.2%   ≥3/4 → 11.1%   그 이하 → 불성립
    #    11.1%를 "거의 유의"로 쓰지 않는다.
    if args.matched:
        got = [v for v in doc["track"].values() if isinstance(v, dict)
               and "mid_is_worst" in v]
        k, n = sum(v["mid_is_worst"] for v in got), len(got)
        verdict = ("성립 (우연 1.2%)" if n and k == n else
                   "약한 지지 — **유의하지 않다** (≥3/4 우연 11.1%)"
                   if n == 4 and k == 3 else "불성립")
        doc["G_prime"] = {"n_tracks": n, "n_mid_worst": k, "verdict": verdict,
                          "rule": ("4/4=성립(1.2%) · 3/4=유의하지 않음(11.1%) · "
                                   "2 이하=불성립. 커밋 80740fe에 고정")}
        print(f"\n━━ 예측 G′ — mid가 겹침 최저인 트랙 {k}/{n} → **{verdict}**")
        if got:
            sp = [v["overlap_spread"] for v in got]
            print(f"   대역 간 겹침 폭 {min(sp):.3f}~{max(sp):.3f} "
                  f"(§4-h 매칭 전과 비교할 것)")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"→ out/{args.json}")


if __name__ == "__main__":
    main()
