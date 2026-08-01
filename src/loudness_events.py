"""§8-v — **사각지대 가설의 직접 검사.** 선언은 커밋 `a1c2e2a`에 잠겨 있다.

## 무엇을 묻는가

§8-u가 [D-24] 해석 줄로 적은 것 — *"`cry of viyella`에서 위계가 사람과 안 붙는
이유는 이 곡의 사건이 **우리가 안 보는 축(라우드니스)**에 있기 때문일 수 있다."*

## 기존 도구에 바닥이 없었다

`event_energy_response.py`가 사건별 `|Δ LU|`를 내지만 **무작위 시각 비교가 없다.**
그래서 *"몸통 |Δ| 중앙값 1.88 LU"*가 큰지 작은지 **판정할 수 없었다** ([D-18]).
§5-(a)는 트랙 **간** 비교로 읽었고 그건 유효하지만, **트랙 안에서 사건이 무작위
시각보다 두드러지는가**는 한 번도 안 쟀다. 이 파일이 그 바닥을 붙인다.

## ⚠ [D-07]을 되돌리는 검사가 아니다

성립해도 *"에너지를 몸통 렌즈에 넣자"*가 아니다. [D-07]의 근거(천장 점유율 ↑ →
사건 |Δ| 1.88 → 0.35 LU, 역순 0건)는 그대로다. **성립하면 「이 코퍼스에 [D-07]의
사각지대가 한 곡 있다」는 기록**이고, 그 곡에서 AW가 죽는 것이 설명된다.

용법:

    python src/loudness_events.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod              # noqa: E402
import event_energy_response as eer       # noqa: E402
import multirate as mr                    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

N_RANDOM = 400
N_PERM = 2000
MIN_BODY = 5          # 몸통 사건 이 미만이면 판정 불가 (선언)
SEED = 20260801


def deltas_at(t: np.ndarray, st: np.ndarray, times) -> list[float]:
    """`|평균(뒤 3 s) − 평균(앞 3 s)|`. `event_energy_response`와 **같은 정의**."""
    out = []
    for x in times:
        a = (t >= x - eer.PRE) & (t < x)
        b = (t >= x) & (t < x + eer.POST)
        if a.any() and b.any():
            out.append(abs(float(st[b].mean() - st[a].mean())))
    return out


def run_track(wav: Path, ann, rng, body_only: bool) -> dict:
    data, rate = sf.read(str(wav), always_2d=True)
    import pyloudnorm
    meter = pyloudnorm.Meter(rate)
    t, st = eer.short_term_loudness(data, rate, meter)
    ok = np.isfinite(st) & (st > -70)
    t, st = t[ok], st[ok]

    ev = [e.t for e in ann.events]
    if body_only:
        ev = [x for x in ev if 0.15 * ann.duration < x < 0.90 * ann.duration]
    obs = deltas_at(t, st, ev)
    if len(obs) < MIN_BODY:
        return {"undecidable": f"사건 {len(obs)}건 — {MIN_BODY}건 미만이다 [D-19]",
                "n_events": len(obs)}

    lo, hi = float(t[0]) + eer.PRE, float(t[-1]) - eer.POST
    if body_only:
        lo = max(lo, 0.15 * ann.duration)
        hi = min(hi, 0.90 * ann.duration)
    nul = deltas_at(t, st, rng.uniform(lo, hi, N_RANDOM))
    if len(nul) < 50:
        return {"undecidable": "무작위 시각 표본이 모자라다"}

    o, n = np.asarray(obs), np.asarray(nul)
    stat = float(np.median(o) - np.median(n))
    both = np.concatenate([o, n])
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        p = rng.permutation(both)
        null[i] = np.median(p[:len(o)]) - np.median(p[len(o):])
    p = float((null >= stat).mean())
    med_n = float(np.median(n))
    return {"n_events": len(o), "n_random": len(n),
            "median_event_abs_delta_lu": round(float(np.median(o)), 3),
            "median_random_abs_delta_lu": round(med_n, 3),
            "excess": round(stat, 3),
            "lift": round(float(np.median(o)) / max(med_n, 1e-9), 2),
            "p": round(p, 4), "beats_random": bool(p < 0.05)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-v 사각지대 검사")
    ap.add_argument("--json", default="loudness_events.json")
    args = ap.parse_args()

    print("§8-v — 사각지대 가설의 직접 검사. 선언은 커밋 a1c2e2a\n")
    print("⚠ **[D-07]을 되돌리는 검사가 아니다.** 성립해도 '에너지를 몸통 렌즈에")
    print("   넣자'가 아니라 '이 코퍼스에 [D-07]의 사각지대가 한 곡 있다'는 기록이다")
    print("⚠ v2 주석으로 돈다. §5-(a)의 수치는 v1 기준이라 **나란히** 읽을 것 ([M-26])\n")

    reg, why = ann_mod.registered(ROOT / "Docs" / "annotations")
    if why:
        print("⚠ 제외:", why, "\n")
    rng = np.random.default_rng(SEED)
    doc: dict = {"declared_commit": "a1c2e2a", "n_random": N_RANDOM,
                 "pre_s": eer.PRE, "post_s": eer.POST, "track": {}}

    for scope, body in (("body", True), ("full", False)):
        print(f"━━ {'몸통(15~90%)' if body else '전곡'}")
        print(f"   {'트랙':30}{'사건':>5}{'사건 중앙':>10}{'무작위':>9}"
              f"{'배율':>7}{'p':>9}")
        for p in mr.target_paths(None):
            a = reg.get(p.name)
            if a is None:
                continue
            r = run_track(p, a, np.random.default_rng(SEED), body)
            doc["track"].setdefault(p.stem, {})[scope] = r
            if "undecidable" in r:
                print(f"   {p.stem[:28]:30}{r['n_events']:5d}  {r['undecidable']}")
                continue
            print(f"   {p.stem[:28]:30}{r['n_events']:5d}"
                  f"{r['median_event_abs_delta_lu']:10.2f}"
                  f"{r['median_random_abs_delta_lu']:9.2f}"
                  f"{r['lift']:7.2f}{r['p']:9.4f}"
                  f"{'  ○' if r['beats_random'] else '  ×'}")
        print()

    # ── 채점
    body = {k: v["body"] for k, v in doc["track"].items() if "lift" in v.get("body", {})}
    bb = [k for k, v in body.items() if v["beats_random"]]
    doc["BB"] = {"n_beats": len(bb), "n": len(body), "tracks": bb,
                 "rule": "사건 |ΔLU|가 무작위 시각을 넘는 트랙이 최소 하나",
                 "verdict": "성립" if bb else "불성립 — 이 축으로는 아무 트랙도 못 잰다"}
    print(f"━━ BB (계기) — {len(bb)}/{len(body)} → **{doc['BB']['verdict']}**")

    if not bb:
        doc["BC"] = {"verdict": "판정 불가 — BB 불성립 [D-19]"}
    else:
        top = max(body, key=lambda k: body[k]["lift"])
        cry = [k for k in body if k.startswith("01.")]
        doc["BC"] = {"lifts": {k: v["lift"] for k, v in body.items()},
                     "argmax": top,
                     "rule": "cry of viyella의 배율이 4트랙 중 최대",
                     "verdict": ("성립" if cry and top == cry[0] else
                                 f"불성립 — {top[:26]}가 더 크다. **사각지대 가설이 틀렸다**")}
        print(f"━━ BC (본) — 배율 "
              + " · ".join(f"{k[:12]} {v['lift']:.2f}" for k, v in body.items()))
        print(f"   최대 = {top[:26]} → **{doc['BC']['verdict']}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
