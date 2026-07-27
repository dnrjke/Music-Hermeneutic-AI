"""주석 사건이 라우드니스에 찍히는가 — §2 조건부 규칙의 실검사.

LRA는 전곡 통계라 인트로/아웃트로에 속는다. 곡의 '몸통'에서 에너지가
실제로 정보를 갖는지 따로 재야 한다.

  ceiling_occupancy : 단기 라우드니스가 p95의 3 LU 이내에 머무는 시간 비율.
                      높으면 리미터가 몸통을 평탄화한 것이며,
                      몸통 내부 구조에 대해 에너지는 무정보다.
  event delta       : 각 주석 사건 전후 단기 라우드니스 변화량.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod          # noqa: E402
from measure_loudness import AUDIO_EXT, short_term_loudness  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

CEILING_BAND = 3.0     # LU. p95 아래 이만큼까지를 '천장'으로 본다
OCCUPANCY_MAX = 0.50   # 이보다 높으면 몸통에서 에너지 사용 금지
PRE, POST = 3.0, 3.0   # s. 사건 전후 비교 창


def analyse(wav: Path, ann) -> dict:
    data, rate = sf.read(str(wav), always_2d=True)
    meter = pyloudnorm.Meter(rate)
    t, st = short_term_loudness(data, rate, meter)

    ok = np.isfinite(st) & (st > -70)
    t, st = t[ok], st[ok]
    p95 = float(np.percentile(st, 95))
    occ = float(np.mean(st >= p95 - CEILING_BAND))

    def mean_in(a: float, b: float) -> float | None:
        m = (t >= a) & (t < b)
        return float(st[m].mean()) if m.any() else None

    events = []
    for e in ann.events:
        before, after = mean_in(e.t - PRE, e.t), mean_in(e.t, e.t + POST)
        delta = None if (before is None or after is None) else after - before
        events.append({
            "t": e.t, "kind": e.kind, "note": e.note,
            "lufs_before": None if before is None else round(before, 2),
            "lufs_after": None if after is None else round(after, 2),
            "delta_lu": None if delta is None else round(delta, 2),
        })

    body = [ev for ev in events if 0.15 * ann.duration < ev["t"] < 0.90 * ann.duration]
    body_deltas = [abs(ev["delta_lu"]) for ev in body if ev["delta_lu"] is not None]

    return {
        "file": wav.name,
        "p95_lufs": round(p95, 2),
        "ceiling_occupancy": round(occ, 3),
        "energy_usable_in_body": bool(occ < OCCUPANCY_MAX),
        "body_event_median_abs_delta_lu": (
            round(float(np.median(body_deltas)), 2) if body_deltas else None
        ),
        "events": events,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)

    # 사전 등록 잠금(§8). 커밋된 주석만 받는다 — `load` 통과만으로는 "코드 실행
    # 이전에 확정됐다"가 보증되지 않는다. 이 진입점이 그 구멍으로 한 번 샜다.
    anns, why = ann_mod.registered(ROOT / "Docs" / "annotations")
    for w in why:
        print(f"[사전등록 미완] {w}", file=sys.stderr)

    results = []
    for wav in sorted(
        p for p in (ROOT / "audio" / "target").iterdir()
        if p.suffix.lower() in AUDIO_EXT
    ):
        ann = anns.get(wav.name)
        if ann is None:
            print(f"[차단] 사전 등록 안 된 대상 트랙: {wav.name}", file=sys.stderr)
            continue

        r = analyse(wav, ann)
        results.append(r)

        print(f"\n▸ {wav.name}")
        print(f"  p95 {r['p95_lufs']} LUFS,  천장({CEILING_BAND} LU 이내) 점유율 "
              f"{r['ceiling_occupancy']:.1%}")
        print(f"  → 몸통에서 에너지 사용 가능: {r['energy_usable_in_body']}")
        print(f"\n  {'시각':>7} {'종류':<10} {'Δ LU':>7}   한 줄")
        print("  " + "-" * 74)
        for ev in r["events"]:
            d = ev["delta_lu"]
            mark = "  " if d is None else ("!!" if abs(d) < 1.0 else ("· " if abs(d) < 3 else "  "))
            print(f"  {ev['t']:>6.0f}s {ev['kind']:<10} {d if d is not None else '—':>7} {mark} {ev['note'][:44]}")
        print(f"\n  몸통 사건 |Δ| 중앙값: {r['body_event_median_abs_delta_lu']} LU")
        print("  (!! = 1 LU 미만. 에너지에 사실상 안 찍힘)")

    (OUT / "event_energy_response.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n기록: out/event_energy_response.json")


if __name__ == "__main__":
    main()
