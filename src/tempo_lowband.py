"""저역 킥 주기 — 격자와 **독립인 두 번째 템포 추정**. 옥타브 에러를 가른다.

## 왜 필요했나

D3에서 `beat_this` 격자가 `Viyella's Nightmare`를 111.11 BPM으로 냈다. 외부
출처(주석자 지식 · 커뮤니티 위키 · Spotify 파생 DB들)는 갈렸고, **더 나쁜 것은
그 출처들이 독립이 아니라는 점**이다 — songbpm·tunebat·songdata·musicstax는
넷이 아니라 **Spotify audio-features 하나**의 파생이다.

그리고 외부 값을 가져와 쓰는 것 자체에 오염 문제가 있다. 우리 결과(111.1)를
본 뒤에 나온 판단은 사전 등록이 아니다([D-01]). **그래서 외부를 끊고 곡에서
직접 재기로 했다.**

## 무엇을 재는가 — 그리고 왜 이게 격자와 독립인가

30–120 Hz **저역 온셋 포락선의 자기상관**이다. `beat_this` 격자와 공유하는
것이 없다:

| | 격자 | 이 측정 |
|---|---|---|
| 입력 | 신경망 활성값 (log-mel 전대역, 학습된 표현) | **저역 STFT 크기, 학습 없음** |
| 방법 | HMM Viterbi 또는 피크 검출 | **자기상관 최댓값** |
| 사전지식 | 학습 데이터의 템포 분포 | 없음 |

즉 격자가 틀렸을 때 **같은 방식으로 틀릴 이유가 없다.** 이게 [D-09]("대조
하나로 판정하지 않는다")를 템포에 적용한 형태다.

## ⚠ 이 측정이 "템포"를 재는 것은 아니다

**저역 킥의 주기를 잰다.** 4-on-the-floor 하드코어에서는 그것이 비트와 같지만,
일반적으로는 아니다 — 킥이 반박마다 오는 장르나 킥이 없는 소재에서는 무의미하다.
**대상 4곡(하드코어·리듬게임)에 한해서만 대리 지표로 쓴다.** 대조군(무반주 합창·
솔로 피아노)에 돌리지 말 것.

## [D-18] — 천장과 바닥

ACF 최댓값의 절대값에는 눈금이 없다. 그래서 둘을 같이 낸다:

- **바닥(null)**: 같은 포락선을 **위상 무작위화**해서 재본 ACF 최댓값. 진폭
  분포와 스펙트럼은 같고 시간 구조만 없앤 신호다. 관측이 이걸 못 넘으면 주기가
  없는 것이다
- **비(ratio)**: 최강 주기 / 격자 BPM. **1.0 근처면 일치, 2.0 근처면 격자가
  절반이다.** 이 비가 정확히 2에 붙는 것 자체가 증거다 — 잡음은 2에 안 붙는다

사용:
  python src/tempo_lowband.py                 # 대상 전곡
  python src/tempo_lowband.py --track 07
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

SR = 44100
N_FFT = 2048
HOP = 256
FPS = SR / HOP
BAND = (30.0, 120.0)      # `Slice01.md` §2의 `lowratio` 대역. 킥
BPM_RANGE = (60.0, 300.0)  # 옥타브 위아래를 다 담아야 한다. 좁히면 답을 넣는 것이다
NULL_REPS = 200


def lowband_onset(path: Path) -> np.ndarray:
    """저역 온셋 포락선. 반파 정류 차분 — 상승만 본다."""
    import librosa
    import soundfile as sf

    x, sr = sf.read(str(path), always_2d=True, dtype="float32")
    x = x.mean(axis=1)
    if sr != SR:
        import soxr
        x = soxr.resample(x, sr, SR, quality="HQ")
    S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP))
    freq = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    band = S[(freq >= BAND[0]) & (freq < BAND[1])].sum(axis=0)
    d = np.diff(band, prepend=band[0])
    d[d < 0] = 0.0
    return d


def acf(env: np.ndarray) -> np.ndarray:
    """FFT 기반 자기상관. **`np.correlate`는 O(n²)라 null 반복에 못 쓴다** —
    5만 프레임 × 200회면 끝나지 않는다(실제로 한 번 걸렸다)."""
    e = env - env.mean()
    n = 1 << (2 * len(e) - 1).bit_length()
    F = np.fft.rfft(e, n)
    a = np.fft.irfft(F * np.conj(F), n)[:len(e)]
    return a / (a[0] + 1e-12)


def peaks_in_range(a: np.ndarray, n: int = 4) -> list[tuple[float, float]]:
    """BPM 범위 안의 국소 최대를 강한 순으로. (BPM, ACF값)"""
    k_lo = int(round(FPS * 60 / BPM_RANGE[1]))
    k_hi = min(len(a) - 2, int(round(FPS * 60 / BPM_RANGE[0])))
    cand = [(k, a[k]) for k in range(k_lo + 1, k_hi)
            if a[k] >= a[k - 1] and a[k] >= a[k + 1]]
    cand.sort(key=lambda t: -t[1])
    return [(60 * FPS / k, float(v)) for k, v in cand[:n]]


BLOCK_S = 2.0     # 셔플 블록. 관심 주기(0.2~1.0 s)보다 길어야 블록 안 구조가 보존된다


def null_ceiling(env: np.ndarray, rng: np.random.Generator) -> dict:
    """블록 셔플 null.

    ## ⛔ 위상 무작위화를 쓰면 안 된다 — 구성상 무효다

    처음에 D1의 위상 무작위화 surrogate([M-11])를 그대로 가져다 썼다가
    **null이 관측과 소수점 셋째 자리까지 같게 나왔다**(0.518 vs 0.519).
    우연이 아니라 **정리다**:

        Wiener–Khinchin:  ACF(τ) = IFFT( |F(ω)|² )

    위상 무작위화는 `|F|`를 보존하므로 **ACF를 정확히 보존한다.** 자기상관
    기반 지표에서 위상 surrogate는 null이 아니라 항등원이다.

    D1에서 잘 작동한 것은 그쪽 지표(hub 배율)가 ACF 기반이 아니기 때문이다.
    **surrogate는 지표마다 따로 골라야 한다** — 한 번 통한 것을 옮겨 쓰면 안 된다.

    그래서 블록 셔플로 간다. 2 s 블록을 통째로 섞으면 블록 **안**의 국소 주기는
    남고 블록을 **넘는** 주기성이 깨진다. 관심 주기가 0.27~1.0 s라 블록 안에
    여러 번 들어가므로, 이 null은 "장기적으로 일관된 박절이 있는가"를 묻는다.
    """
    n_blk = max(2, int(round(BLOCK_S * FPS)))
    n_full = (len(env) // n_blk) * n_blk
    blocks = env[:n_full].reshape(-1, n_blk)
    best = []
    for _ in range(NULL_REPS):
        idx = rng.permutation(len(blocks))
        pk = peaks_in_range(acf(blocks[idx].ravel()), n=1)
        if pk:
            best.append(pk[0][1])
    return {"null_kind": "block_shuffle", "null_block_s": BLOCK_S,
            "null_acf_median": float(np.median(best)),
            "null_acf_p95": float(np.percentile(best, 95)),
            "reps": len(best)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="저역 킥 주기 (격자와 독립)")
    ap.add_argument("--track", help="파일명 일부")
    ap.add_argument("--grid", type=str, default="out/beat_grid.json",
                    help="비교할 격자 산출물")
    args = ap.parse_args()

    grid_bpm: dict[str, float] = {}
    gp = ROOT / args.grid
    if gp.exists():
        g = json.load(open(gp, encoding="utf-8"))
        for r in g.get("results", []):
            if r.get("dbn"):                      # DBN 조건을 기준으로 본다
                grid_bpm[r["file"]] = r["bpm"]
        if not grid_bpm:                           # DBN이 없으면 첫 조건
            for r in g.get("results", []):
                grid_bpm.setdefault(r["file"], r["bpm"])

    paths = sorted(p for p in (ROOT / "audio" / "target").iterdir()
                   if p.suffix.lower() in {".wav", ".flac"})
    if args.track:
        paths = [p for p in paths if args.track in p.name]

    rng = np.random.default_rng(20260730)
    rows = []
    print("=" * 96)
    print("  저역 킥 주기 — 격자와 독립인 두 번째 템포 추정")
    print("  ⚠ 4-on-the-floor 대상 트랙 전용. 대조군(합창·솔로 피아노)에 쓰지 말 것")
    print("=" * 96)
    for p in paths:
        env = lowband_onset(p)
        pk = peaks_in_range(acf(env))
        nul = null_ceiling(env, rng)
        gb = grid_bpm.get(p.name)
        top_bpm, top_v = pk[0]
        ratio = (top_bpm / gb) if gb else float("nan")
        verdict = ("격자가 절반" if 1.8 < ratio < 2.2 else
                   "일치" if 0.9 < ratio < 1.1 else
                   "격자가 두 배" if 0.45 < ratio < 0.55 else "불명")
        powered = top_v > nul["null_acf_p95"]
        rows.append({"file": p.name, "grid_bpm": gb, "lowband_bpm": top_bpm,
                     "acf": top_v, "ratio": ratio, "verdict": verdict,
                     "powered": bool(powered), **nul,
                     "peaks": [{"bpm": b, "acf": v} for b, v in pk]})
        print(f"\n▸ {p.name}")
        print(f"   격자 {gb if gb is None else f'{gb:7.2f}'} BPM   ·   "
              f"저역 최강 **{top_bpm:6.1f} BPM** (ACF {top_v:.3f})   ·   "
              f"비 {ratio:4.2f} → **{verdict}**")
        print(f"   상위 주기: " + " · ".join(f"{b:6.1f}({v:.3f})" for b, v in pk))
        print(f"   null 중앙 {nul['null_acf_median']:.3f} · p95 "
              f"{nul['null_acf_p95']:.3f}  → {'검정력 있음' if powered else '⚠ null 못 넘음'}")

    OUT.mkdir(exist_ok=True)
    (OUT / "tempo_lowband.json").write_text(json.dumps({
        "note": "저역 30–120 Hz 온셋 자기상관. beat_this 격자와 입력·방법·사전지식을 "
                "공유하지 않는 독립 추정. 4-on-the-floor 대상 전용.",
        "band_hz": BAND, "bpm_range": BPM_RANGE, "null_reps": NULL_REPS,
        "causal": False,
        "noncausal_span_s": "whole_file",   # 자기상관은 전곡을 본다 [M-27]
        "results": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n기록: out/tempo_lowband.json")


if __name__ == "__main__":
    main()
