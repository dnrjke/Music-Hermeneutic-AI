"""D3 파라미터 공간 실증 (2026-07-30) — madmom DBN의 하드코딩 상수를 흔든다.

**이 파일은 `src/beat_grid.py`를 대체하지 않는다. 건드리지도 않는다.**
`beat_grid.sweep_threshold()`가 세운 선례를 그대로 따른다: `Audio2Frames`로
활성값(로짓)을 한 번 받고, `beat_this.model.postprocessor.Postprocessor
.postp_dbn` / `_postp_dbn_item`을 **그대로 미러링**하되
`DBNDownBeatTrackingProcessor`의 생성자 인자(`beats_per_bar` · `min_bpm` /
`max_bpm` · `transition_lambda`)만 변수로 둔다. 순서와 상수를 바꾸면 파라미터
효과와 구현 차이가 섞여 [D-19] 위반이 된다 — 그래서 sigmoid → epsilon 클램프
→ `combined_act` 구성까지 원본 `_postp_dbn_item`과 한 줄씩 대응시켰다.

## 이 스크립트가 답하려는 것 — 그리고 답하지 않는 것

HANDOFF §9는 "우리 스택의 어떤 후처리도 220 BPM을 표현할 수 없다"고 적었다.
**그 진술은 [D-21]이 이미 세워 둔 이유로 절반만 맞다** — `max_bpm=215`는
`beat_this`가 하드코딩한 값이지 우리가 물리적으로 못 바꾸는 값이 아니다.
바꿀 수 있다는 것은 코드를 보면 안다. **바꿔서 220이 나오는지는 실측
문제다** — 그리고 실측이 답한다고 해도 "220이 나왔다 = 맞다"라고 읽을 수
없다. 우리가 정답(220)을 알고 범위를 열어 준 것이기 때문이다([D-21]).
이 스크립트는 **"바뀌는가"만** 잰다. "바뀌면 맞다"는 이 스크립트가 못 낸다
— 그 채점 문제는 이 스크립트 밖(설계 검토 보고서 (A))에서 다룬다.

## 조건

| 조건 | beats_per_bar | max_bpm | 무엇을 보는가 |
|---|---|---|---|
| `baseline` | [3,4] | 215.0 | `beat_this` 기본값. 미러링이 `out/beat_grid.json`의 기존 DBN 값을 재현하는지 확인용([D-11] 오차 막대 이전에 구현 정합성부터) |
| `wide_bpm_230` | [3,4] | 230.0 | 220 BPM 부근(간격 13프레임=230.8)을 상태공간에 넣는 최소 확장 |
| `wide_bpm_260` | [3,4] | 260.0 | 여유를 더 준 확장. 230과 다르면 "범위를 열수록 계속 오른다"는 뜻이라 다른 해석이 필요 |
| `bpb_234` | [2,3,4] | 215.0 | `Grievous Lady`가 2박 마디를 고를 수 있게. 다른 트랙 오검출 여부를 같이 본다 |
| `bpb_234_wide260` | [2,3,4] | 260.0 | 두 확장을 합친 조건 |

`min_bpm=55.0`(바닥) · `transition_lambda=100` · `observation_lambda=16`은
전 조건에서 고정 — 대상 4곡이 전부 100 BPM대 이상이라 바닥을 흔들 이유가
없고, 이 스크립트의 목적은 §9가 지목한 두 결함(BPM 상한 · 2박 마디 부재)에
좁게 답하는 것이다. 코퍼스 수준 사전 선언이지 트랙별 사후 조정이 아니다
— 조건은 4곡에 **똑같이** 적용된다([D-21] "정답이 없는 파라미터를 출력을
보고 고르지 않는다"를 조건 자체의 설계에서 지킨다).

## 산출물

`out/beat_grid_paramspace.json` — 기존 `out/beat_grid.json`을 덮지 않는다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
TARGET_DIR = ROOT / "audio" / "target"

CHECKPOINT = "final0"

CONDITIONS = [
    {"label": "baseline",         "beats_per_bar": [3, 4],    "max_bpm": 215.0},
    {"label": "wide_bpm_230",     "beats_per_bar": [3, 4],    "max_bpm": 230.0},
    {"label": "wide_bpm_260",     "beats_per_bar": [3, 4],    "max_bpm": 260.0},
    {"label": "bpb_234",          "beats_per_bar": [2, 3, 4], "max_bpm": 215.0},
    {"label": "bpb_234_wide260",  "beats_per_bar": [2, 3, 4], "max_bpm": 260.0},
]
FIXED = {"min_bpm": 55.0, "transition_lambda": 100, "observation_lambda": 16, "fps": 50}


def get_activations(path: Path, device: str):
    """`Audio2Frames`로 로짓을 한 번만 받는다. 조건 5개가 이 한 번을 공유한다
    — 활성값 층은 조건과 무관하다는 [M-26]의 층 구분을 코드로 지킨다."""
    from beat_this.inference import Audio2Frames, load_audio

    sig, sr = load_audio(str(path))
    beat_lg, down_lg = Audio2Frames(checkpoint_path=CHECKPOINT, device=device)(sig, sr)
    return beat_lg, down_lg


def run_dbn(beat_logits, downbeat_logits, **dbn_kwargs) -> tuple[np.ndarray, np.ndarray]:
    """`Postprocessor._postp_dbn_item`을 한 줄씩 그대로 미러링.

    원본: beat_this/model/postprocessor.py:138-173. sigmoid → epsilon 클램프
    → `combined_act` = [max(beat-downbeat, eps/2), downbeat] → DBN Viterbi.
    바꾼 것은 `DBNDownBeatTrackingProcessor(**dbn_kwargs)`뿐이다.
    """
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor

    beat_prob = beat_logits.double().sigmoid()
    downbeat_prob = downbeat_logits.double().sigmoid()
    epsilon = 1e-5
    beat_prob = beat_prob * (1 - epsilon) + epsilon / 2
    downbeat_prob = downbeat_prob * (1 - epsilon) + epsilon / 2
    combined_act = np.vstack((
        np.maximum(beat_prob.cpu().numpy() - downbeat_prob.cpu().numpy(), epsilon / 2),
        downbeat_prob.cpu().numpy(),
    )).T
    dbn = DBNDownBeatTrackingProcessor(**dbn_kwargs)
    dbn_out = dbn(combined_act)
    beats = dbn_out[:, 0]
    downbeats = dbn_out[dbn_out[:, 1] == 1][:, 0]
    return beats, downbeats


def tempo_bpm(beats: np.ndarray) -> float:
    if len(beats) < 2:
        return float("nan")
    return 60.0 / float(np.median(np.diff(beats)))


def beats_per_bar_ratio(beats: np.ndarray, downbeats: np.ndarray) -> float:
    if len(downbeats) < 2 or len(beats) < 2:
        return float("nan")
    bar = float(np.median(np.diff(downbeats)))
    beat = float(np.median(np.diff(beats)))
    return bar / beat if beat > 0 else float("nan")


def grid_delta(a: np.ndarray, b: np.ndarray) -> dict:
    if not len(a) or not len(b):
        return {"median_abs_dt_s": float("nan"), "count_a": len(a), "count_b": len(b)}
    d = np.abs(a[:, None] - b[None, :]).min(axis=1)
    return {"median_abs_dt_s": float(np.median(d)),
            "p90_abs_dt_s": float(np.percentile(d, 90)),
            "count_a": int(len(a)), "count_b": int(len(b))}


def achievable_bpms(max_bpm: float, min_bpm: float, fps: int = 50) -> dict:
    """이 조건에서 상태공간이 실제로 표현하는 정수-프레임 BPM 격자.
    §4-b가 지적한 '이산화가 균등하지 않다'를 조건마다 다시 계산해 남긴다."""
    lo_interval = int(np.ceil(60.0 * fps / max_bpm))
    hi_interval = int(np.floor(60.0 * fps / min_bpm))
    intervals = np.arange(lo_interval, hi_interval + 1)
    bpms = 60.0 * fps / intervals
    return {
        "n_states": int(len(intervals)),
        "interval_frame_range": [int(lo_interval), int(hi_interval)],
        "bpm_near_220": sorted(float(b) for b in bpms if 190 <= b <= 250),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    import argparse
    ap = argparse.ArgumentParser(description="D3 파라미터 공간 실증 — max_bpm/beats_per_bar 흔들기")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="사전 등록 잠금 우회. 쓰지 말 것")
    args = ap.parse_args()

    print("=" * 78)
    print("  D3 파라미터 공간 실증 — madmom DBN max_bpm / beats_per_bar")
    print("  ⚠ 이 스크립트는 '바뀌는가'만 잰다. '바뀌면 맞다'는 여기서 안 나온다 ([D-21]).")
    print("  ⚠ src/beat_grid.py는 건드리지 않는다. 산출물도 별도 파일이다.")
    print("=" * 78)

    try:
        import madmom  # noqa: F401
    except Exception:
        print("madmom 미설치 — 이 스크립트는 DBN 전용이라 돌릴 수 없다.", file=sys.stderr)
        return

    anns, why = ann_mod.registered(ROOT / "Docs" / "annotations")
    for w in why:
        print(f"[사전등록 미완] {w}", file=sys.stderr)

    paths = sorted(p for p in TARGET_DIR.iterdir()
                   if p.suffix.lower() in {".wav", ".flac", ".aiff", ".w64"})
    blocked = [p for p in paths if p.name not in anns]
    if blocked and not args.force:
        for p in blocked:
            print(f"[차단] 사전 등록 안 된 대상 트랙: {p.name}", file=sys.stderr)
        paths = [p for p in paths if p not in blocked]
    if not paths:
        print("잴 것이 없다.")
        return

    results: dict[str, dict] = {}
    for p in paths:
        print(f"\n▸ {p.name}")
        beat_lg, down_lg = get_activations(p, args.device)
        track_out: dict[str, dict] = {}
        baseline_downs = None
        for cond in CONDITIONS:
            kwargs = {**FIXED, "beats_per_bar": cond["beats_per_bar"], "max_bpm": cond["max_bpm"]}
            beats, downs = run_dbn(beat_lg, down_lg, **kwargs)
            bpm = tempo_bpm(beats)
            bpb = beats_per_bar_ratio(beats, downs)
            space = achievable_bpms(cond["max_bpm"], FIXED["min_bpm"])
            entry = {
                "beats_per_bar": cond["beats_per_bar"], "max_bpm": cond["max_bpm"],
                "min_bpm": FIXED["min_bpm"],
                "bpm": bpm, "beats_per_bar_observed": bpb,
                "n_beats": int(len(beats)), "n_downbeats": int(len(downs)),
                "state_space": space,
            }
            if cond["label"] == "baseline":
                baseline_downs = downs
            else:
                entry["delta_vs_baseline"] = grid_delta(baseline_downs, downs) \
                    if baseline_downs is not None else None
            track_out[cond["label"]] = entry
            near220 = ", ".join(f"{b:.1f}" for b in space["bpm_near_220"]) or "(없음)"
            print(f"   {cond['label']:18} bpb={str(cond['beats_per_bar']):10} "
                  f"max_bpm={cond['max_bpm']:6.1f} │ BPM={bpm:7.2f}  "
                  f"박/마디={bpb:.2f}  다운비트={len(downs):4d}  "
                  f"상태공간 220부근=[{near220}]")
        results[p.stem] = track_out

    OUT.mkdir(exist_ok=True)
    payload = {
        "note": (
            "실증 전용. src/beat_grid.py 미변경, out/beat_grid.json 미변경. "
            "postp_dbn을 그대로 미러링하고 DBNDownBeatTrackingProcessor 생성자 "
            "인자(beats_per_bar/max_bpm)만 조건으로 바꿨다. [D-21]: 여기 나온 "
            "결과로 파라미터를 채택하지 않는다 — '바뀌는가'만 보고한다."
        ),
        "checkpoint": CHECKPOINT, "fixed_params": FIXED,
        "conditions": CONDITIONS, "results": results,
    }
    (OUT / "beat_grid_paramspace.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n기록: out/beat_grid_paramspace.json")


if __name__ == "__main__":
    main()
