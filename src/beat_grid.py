"""D3 — 다운비트 격자. **이 파일이 만드는 것은 비인과 컴포넌트다.**

## ⚠ 인과성 선언 — 지우지 말 것

`beat_this`는 **파일 전체를 본다.** 미래를 본다는 뜻이다. 이 프로젝트는
"인과적 청취"라는 주장 하나로 서 있으므로(`Slice01.md` §3, 규율 §7-4),
격자를 조용히 쓰면 그 주장이 무너진다.

`Slice01.md` §3의 선택지 (b)를 택했다:

> 박자 격자를 **명시적으로 허용된 "전주의적(pre-attentive)" 비인과
> 컴포넌트로 선언하고 문서화**한다.

그래서 이 모듈의 산출물 JSON에는 `causal: false`가 박히고, 표준출력 맨 위에도
같은 말이 찍힌다. **둘 다 지우지 말 것.** 격자를 소비하는 코드는 이 값을
읽어서 자기 산출물에 전파해야 한다.

정당화(인간 청취에서도 박자 추적은 전주의적으로 일어나며 의식적 해석보다
앞선다)는 근거이지 면제가 아니다. D1의 블록 셔플을 검출된 마디가 아니라
**고정 2 s 블록**으로 간 것도 같은 규율이었다.

## 왜 ±0.5 s / ±3 s 허용오차로 채점하지 않는가

`Slice01.md` §1-a의 두 허용오차는 **사건 위치**를 채점하려고 만든 것이다.
다운비트에 그대로 쓰면 무의미해진다 — 다운비트는 사건과 달리 **조밀하기**
때문이다. 175 BPM 4/4면 마디가 1.37 s이므로:

    ±0.5 s → 창 1.0 s / 주기 1.37 s → **우연 적중률 73%**
    ±3.0 s → 창 6.0 s / 주기 1.37 s → **우연 적중률 100%**

즉 격자가 아무리 틀려도 통과한다. 그래서 두 값을 **보고는 하되 판정에 쓰지
않고**, 우연 적중률을 나란히 찍어서 왜 못 쓰는지 숫자로 남긴다.

## 대신 무엇으로 재는가 — 위상 집중도

사건이 마디 안 **어디에** 떨어지는가를 본다.

    사건 t가 다운비트 d_i와 d_{i+1} 사이에 있을 때
    위상  φ = (t - d_i) / (d_{i+1} - d_i) ∈ [0, 1)
    각도  θ = 2πφ

격자가 맞다면 사건이 φ ≈ 0 (마디 머리) 근처에 몰린다. 틀리면 균등이다.
**Rayleigh 검정**이 그 몰림을 균등 null과 대조한다 — 밀도에 의존하지 않으므로
위 함정이 없다. `R`은 평균 벡터 길이(0 = 균등, 1 = 한 점).

비트 위상도 같이 잰다. **비트에는 몰리는데 마디에는 안 몰리면 템포는 맞고
다운비트 위상만 틀린 것**이다 — 옥타브 에러와 구별해야 하는 흔한 실패다.

## 오차 막대 (규율 §7-11)

"새 지표를 만들면 같은 대상을 조건만 바꿔 두 번 이상 재서 흔들림을 먼저
본다." D1에서 창 하나짜리 순위를 읽었다가 오차 바닥에 잡아먹힌 전례가 있다.

여기서는 **체크포인트 3종(final0/1/2, 독립 학습된 앙상블 멤버) × DBN 후처리
on/off**로 조건을 바꾼다. 같은 오디오에 대해 격자가 얼마나 흔들리는지가
오차 막대다. 트랙 간 차이를 읽기 전에 이것부터 본다.

사용:
  python src/beat_grid.py                 # 대상 4곡, 전 조건
  python src/beat_grid.py --quick         # final0/dbn=False 만
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

# 대상 트랙만 잰다. 격자는 §3 다중 레이트가 소비하고, 그건 대상에만 걸린다.
# 대조군은 D1(프레임 스케일) 전용이라 격자를 안 탄다 — 그리고 §3의 격자 정당화
# ("이 장르의 구조는 4/8/16/32마디로 양자화된다")가 대조군에는 성립하지 않는다.
TARGET_DIR = ROOT / "audio" / "target"

CHECKPOINTS = ["final0", "final1", "final2"]
BPM_EXPECTED = (150.0, 210.0)   # HANDOFF §10. 이 밖이면 옥타브 에러 의심
TOLERANCES = (0.5, 3.0)          # 보고만 한다. 판정에 쓰지 않는다 (위 docstring)


# ─────────────────────────────────────────────────────────── 격자

def run_grid(path: Path, checkpoint: str, dbn: bool, device: str) -> dict:
    """beat_this 1회 실행. 반환은 초 단위 배열 둘.

    `dbn=True`는 **Viterbi만 별도 프로세스로 격리한다.** 알고리즘은 안 바꾼다 —
    `_isolated_dbn()` 참조.
    """
    from beat_this.inference import File2Beats

    if dbn:
        return _isolated_dbn(path, checkpoint, device)
    f2b = File2Beats(checkpoint_path=checkpoint, device=device, dbn=dbn)
    beats, downbeats = f2b(str(path))
    return {"beats": np.asarray(beats, dtype=float),
            "downbeats": np.asarray(downbeats, dtype=float)}


# ── DBN 격리 (2026-07-31). **292 s 트랙에서 madmom이 죽는다.**
#
#     numpy._core._exceptions._ArrayMemoryError:
#     Unable to allocate 238. MiB ... shape (14324, 4347), dtype uint32
#
# Viterbi 역추적 포인터 배열이다. 238 MiB는 큰 값이 아닌데 못 잡는 이유는
# **같은 프로세스에 토치와 292 s 오디오가 앉아 있어서**다. 특징 추출에서 쓴
# 격리와 같은 처방이고, 여기서는 층 분리가 더 깔끔하다 —
# **활성값 층은 조건과 무관하다**([M-26]). 그래서:
#
#     이 프로세스(토치)  오디오 → Audio2Frames → 로짓 → combined_act
#     격리 프로세스        combined_act → madmom Viterbi → 비트/다운비트
#
# `combined_act`를 넘기므로 **madmom 쪽에 토치가 아예 안 들어간다.** 그리고
# 넘기는 것이 float64 (n × 2) 배열이라 **수치가 바뀔 여지가 0이다** — 자르거나
# 다시 계산하지 않는다([L-19] 계열 실수를 여기서 반복하지 않는다).
#
# `combined_act` 구성은 `beat_this/model/postprocessor.py`의 `_postp_dbn_item`과
# DBN 생성자 인자를 그대로 옮긴 것이고, `beat_grid_paramspace.run_dbn`이 이미
# 같은 미러링으로 기존 DBN 값을 재현했다. `--verify-dbn`으로 다시 확인한다.

DBN_KWARGS = {"beats_per_bar": [3, 4], "min_bpm": 55.0, "max_bpm": 215.0,
              "fps": 50, "transition_lambda": 100}


def _combined_act(path: Path, checkpoint: str, device: str) -> np.ndarray:
    """`_postp_dbn_item`이 madmom에 넘기는 바로 그 (n × 2) 배열."""
    from beat_this.inference import Audio2Frames, load_audio

    sig, sr = load_audio(str(path))
    beat_lg, down_lg = Audio2Frames(checkpoint_path=checkpoint, device=device)(sig, sr)
    eps = 1e-5
    bp = (beat_lg.double().sigmoid() * (1 - eps) + eps / 2).cpu().numpy()
    dp = (down_lg.double().sigmoid() * (1 - eps) + eps / 2).cpu().numpy()
    return np.vstack((np.maximum(bp - dp, eps / 2), dp)).T


def _decode_act(act: np.ndarray) -> dict:
    """madmom Viterbi. **토치를 안 import 한다.**"""
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor

    out = DBNDownBeatTrackingProcessor(**DBN_KWARGS)(act)
    return {"beats": np.asarray(out[:, 0], dtype=float),
            "downbeats": np.asarray(out[out[:, 1] == 1][:, 0], dtype=float)}


def _isolated_dbn(path: Path, checkpoint: str, device: str) -> dict:
    import subprocess
    import tempfile

    act = _combined_act(path, checkpoint, device)
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "act.npy", Path(td) / "grid.npz"
        np.save(a, act)
        del act
        # **자식을 띄우기 전에 부모를 비운다.** 이 기계의 커밋 한도 가용이 4 GB대라
        # 격리만으로는 부족했다 — 부모가 모델·오디오를 쥔 채 자식이 317 MiB를
        # 요구하다 한 번 죽었다. 격리는 필요조건이지 충분조건이 아니었다.
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:                            # noqa: BLE001
            pass
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            "--decode-act", str(a), "--decode-out", str(b)],
                           capture_output=True, text=True)
        if not b.exists():
            raise RuntimeError(f"DBN 격리 디코드 실패:\n{r.stdout}\n{r.stderr}")
        # `np.load`는 게으르고 파일을 붙잡는다. 임시디렉터리 정리가 Windows에서
        # 그대로 죽는다 — 배열을 복사해서 닫고 나간다.
        with np.load(b) as z:
            return {"beats": z["beats"].copy(), "downbeats": z["downbeats"].copy()}


def sweep_threshold(path: Path, checkpoint: str, device: str,
                    probs=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)) -> dict:
    """피크 임계를 흔들어 본다. **`beat_this`가 이걸 파라미터로 안 내놓는다.**

    `Postprocessor.postp_minimal`의 임계는 **하드코딩된 상수**다:

        # keep maxima with over 0.5 probability (logit > 0)
        pred_peaks = pred_peaks > 0

    `Postprocessor.__init__(type, fps)`에 임계 인자가 없다. 즉 D3의 오차 막대
    (체크포인트 3종 × 후처리 2종) 밑에 **한 번도 안 흔들어 본 고정 상수가 하나
    깔려 있었다.** [D-11]·[D-18]이 요구하는 흔들기를 이 축에서만 빠뜨렸다.

    의심할 이유가 실측에 있다 — minimal이 **합성 클릭트랙에서 비트 40개 중 12개를
    흘렸고**(누락), 실곡 비트 간격 IQR이 87.5까지 튄다. 임계가 이 소재에
    너무 높으면 정확히 그렇게 나온다.

    여기서는 `postp_minimal`을 **그대로 미러링**하되 임계만 변수로 둔다 —
    국소 최대(±70 ms) 마스크 → 임계 → `deduplicate_peaks(width=1)` →
    다운비트를 최근접 비트로 이동 → 중복 제거. 순서와 상수를 바꾸지 않는다.
    바꾸면 임계 효과와 구현 차이가 섞여 [D-19] 위반이 된다.
    """
    import torch
    import torch.nn.functional as F
    from beat_this.inference import Audio2Frames, load_audio
    from beat_this.model.postprocessor import deduplicate_peaks

    sig, sr = load_audio(str(path))
    beat_lg, down_lg = Audio2Frames(checkpoint_path=checkpoint, device=device)(sig, sr)
    fps = 50

    def pick(logits: "torch.Tensor", thr: float) -> np.ndarray:
        x = logits.unsqueeze(0)
        x = x.masked_fill(x != F.max_pool1d(x, 7, 1, 3), -1000.0)  # ±70 ms 국소 최대
        keep = (x.squeeze(0) > thr).nonzero().cpu().numpy()[:, 0]
        return deduplicate_peaks(keep, width=1) / fps

    out: dict[str, dict] = {}
    for p in probs:
        thr = float(np.log(p / (1 - p)))          # 확률 → 로짓. p=0.5면 0.0 (기본값)
        beats, downs = pick(beat_lg, thr), pick(down_lg, thr)
        if len(beats):                             # 다운비트를 최근접 비트로 (원본 동작)
            downs = np.unique(np.array([beats[np.argmin(np.abs(beats - d))]
                                        for d in downs]))
        out[f"p={p}"] = {
            "prob": p, "logit": thr, "is_default": abs(p - 0.5) < 1e-9,
            "n_beats": int(len(beats)), "n_downbeats": int(len(downs)),
            "bpm": tempo_bpm(beats), **bpm_stability(beats),
            "_beats": beats.tolist(), "_downbeats": downs.tolist(),
        }
    return out


def tempo_bpm(beats: np.ndarray) -> float:
    """비트 간격 중앙값에서. 평균을 쓰면 결측 비트 하나가 통째로 끈다."""
    if len(beats) < 2:
        return float("nan")
    return 60.0 / float(np.median(np.diff(beats)))


def beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> float:
    """마디당 비트 수 (박자표 추정). 3이면 3박자, 4면 4박자."""
    if len(downbeats) < 2 or len(beats) < 2:
        return float("nan")
    bar = float(np.median(np.diff(downbeats)))
    beat = float(np.median(np.diff(beats)))
    return bar / beat if beat > 0 else float("nan")


# ─────────────────────────────────────────────────────────── 위상

def phases(events: np.ndarray, marks: np.ndarray) -> tuple[np.ndarray, int]:
    """각 사건의 마크 간 상대 위치 φ ∈ [0,1). 마크 범위 밖 사건은 버린다.

    버린 개수를 같이 돌려준다 — 조용히 빠지면 n이 달라져 Rayleigh가 거짓말한다.
    """
    if len(marks) < 2:
        return np.array([]), len(events)
    inside = (events >= marks[0]) & (events < marks[-1])
    ev = events[inside]
    idx = np.searchsorted(marks, ev, side="right") - 1
    lo, hi = marks[idx], marks[idx + 1]
    span = hi - lo
    good = span > 0
    return (ev[good] - lo[good]) / span[good], int((~inside).sum())


def rayleigh(phi: np.ndarray) -> dict:
    """균등 null 대비 몰림. Zar의 보정 p값 (n이 작아서 exp(-nR²)로는 부족).

    `mean_phase`는 몰린 자리다. 0에 가까우면 마디 머리, 0.5면 마디 한가운데.
    """
    n = len(phi)
    if n < 3:
        return {"n": n, "R": float("nan"), "mean_phase": float("nan"),
                "p": float("nan")}
    th = 2 * np.pi * phi
    C, S = np.cos(th).mean(), np.sin(th).mean()
    R = float(np.hypot(C, S))
    mean_phase = float((np.arctan2(S, C) / (2 * np.pi)) % 1.0)
    z = n * R * R
    p = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - (n * R) ** 2)) - (1 + 2 * n)))
    return {"n": n, "R": R, "mean_phase": mean_phase, "p": min(1.0, p), "z": z}


def phase_reference(marks: np.ndarray, n_events: int, rng: np.random.Generator,
                    quantum: float = 1.0, reps: int = 3000) -> dict:
    """관측 R의 위아래 눈금. **이게 없으면 R=0.44를 읽을 수 없다.**

    D1에서 hub 배율 2.64x가 null(1%가 아니라 4.8%)과 위상 surrogate(3.34x)를
    같이 놓고서야 읽혔던 것과 같은 이유다. 절대값에는 눈금이 없다.

    **천장이 왜 1이 아닌가**: 주석 시각이 전부 정수 초다(`mm:ss`, 실측 70/70).
    그런데 마디는 1.2~2.2 s다. 즉 **주석의 시간 해상도가 마디보다 거칠다.**
    격자가 완벽하고 주석자가 완벽해도, 초 단위로 적는 순간 위상이 뭉개진다.

        천장 = 사건이 정확히 다운비트 위에 있는데 초 단위로 적힌 경우의 R
        바닥 = 사건이 시간상 균등한 경우의 R (격자와 무관, 유한 n의 잡음)

    관측 R은 이 둘 사이에서만 읽는다. 천장에 붙으면 "격자가 잴 수 있는 만큼
    맞다"이지 "완벽하다"가 아니다.

    적는 방식을 모르므로 둘 다 낸다 — `floor`(재생시간 표시를 그대로 받아적음,
    항상 실제보다 이르게 기록됨)와 `nearest`(반올림). 둘은 R은 같고 **평균
    위상이 다르다** — floor면 평균 위상이 뒤로 밀린다. 관측된 0.71~0.85가
    격자 오류인지 기록 방식의 산물인지는 이 둘을 비교해야 갈린다.
    """
    if len(marks) < 2 or n_events < 3:
        return {}
    lo, hi = float(marks[0]), float(marks[-1])
    out: dict[str, dict] = {}

    def _R(times: np.ndarray) -> tuple[float, float]:
        phi, _ = phases(times, marks)
        if len(phi) < 3:
            return float("nan"), float("nan")
        th = 2 * np.pi * phi
        C, S = np.cos(th).mean(), np.sin(th).mean()
        return float(np.hypot(C, S)), float((np.arctan2(S, C) / (2 * np.pi)) % 1.0)

    for mode in ("floor", "nearest"):
        q = (lambda x: np.floor(x / quantum) * quantum) if mode == "floor" else \
            (lambda x: np.round(x / quantum) * quantum)
        ceil_R, ceil_ph, null_R = [], [], []
        for _ in range(reps):
            on = rng.choice(marks[:-1], size=n_events, replace=True)
            r, ph = _R(q(on))
            if np.isfinite(r):
                ceil_R.append(r)
                ceil_ph.append(ph)
            r0, _ = _R(q(rng.uniform(lo, hi, size=n_events)))
            if np.isfinite(r0):
                null_R.append(r0)
        if not ceil_R:
            continue
        cph = np.asarray(ceil_ph)
        mean_ph = float((np.arctan2(np.sin(2 * np.pi * cph).mean(),
                                    np.cos(2 * np.pi * cph).mean())
                         / (2 * np.pi)) % 1.0)
        out[mode] = {
            "ceiling_R_median": float(np.median(ceil_R)),
            "ceiling_R_p10": float(np.percentile(ceil_R, 10)),
            "ceiling_R_p90": float(np.percentile(ceil_R, 90)),
            "ceiling_mean_phase": mean_ph,
            "null_R_median": float(np.median(null_R)),
            "null_R_p95": float(np.percentile(null_R, 95)),
        }
    return out


def multiscale_phase(events: np.ndarray, downbeats: np.ndarray,
                     rng: np.random.Generator, ks=(1, 2, 4, 8),
                     quantum: float = 1.0, reps: int = 1500) -> dict:
    """마디·2마디·4마디·8마디 격자에서 위상 집중도. **핵심은 스케일 선택이다.**

    마디 스케일에서는 이 검정이 죽는다. 실측(2026-07-29): 주석 시각이 정수 초인데
    마디가 1.2~2.2 s라, 사건을 정확히 다운비트에 놓고 초 단위로 적기만 해도
    R 천장이 0.40~0.63으로 떨어진다. 그런데 사건이 완전히 무작위일 때 n=10에서
    R이 우연히 0.55까지 올라간다. **천장이 바닥보다 낮다 = 검정력 0.**

    주기가 길어지면 살아난다. 4마디(≈5.4 s)면 초 단위 뭉갬이 주기의 18%뿐이라
    천장이 0.94다. 그리고 그 스케일이 마침 §3이 "(d) 서술의 주 단위"로 지정한
    자리이고, 주석 구간 길이의 최빈값(8~9 s)이 있는 자리다.

    **k마디 격자는 위상이 k개다** (어느 마디를 첫 마디로 볼 것인가). 관측에서
    최대 R을 주는 위상을 고르면 그만큼 부풀려지므로, **천장과 바닥도 똑같이
    k개 중 최대로 계산한다.** 안 그러면 사후 선택이 그대로 통계가 된다.
    """
    out: dict[str, dict] = {}
    if len(downbeats) < 4 or len(events) < 3:
        return out
    qf = lambda x: np.floor(x / quantum) * quantum  # noqa: E731

    def best_R(times: np.ndarray, k: int) -> tuple[float, float, int]:
        best = (float("nan"), float("nan"), 0)
        for off in range(k):
            marks = downbeats[off::k]
            if len(marks) < 3:
                continue
            phi, _ = phases(times, marks)
            if len(phi) < 3:
                continue
            th = 2 * np.pi * phi
            C, S = np.cos(th).mean(), np.sin(th).mean()
            R = float(np.hypot(C, S))
            if not np.isfinite(best[0]) or R > best[0]:
                best = (R, float((np.arctan2(S, C) / (2 * np.pi)) % 1.0), off)
        return best

    for k in ks:
        marks0 = downbeats[::k]
        if len(marks0) < 3:
            continue
        R, ph, off = best_R(events, k)
        if not np.isfinite(R):
            continue
        ceil, null = [], []
        n = len(events)
        lo, hi = float(downbeats[0]), float(downbeats[-1])
        for _ in range(reps):
            on = rng.choice(downbeats[off::k][:-1], size=n, replace=True) \
                if len(downbeats[off::k]) > 1 else None
            if on is not None:
                c, _, _ = best_R(qf(on), k)
                if np.isfinite(c):
                    ceil.append(c)
            z, _, _ = best_R(qf(rng.uniform(lo, hi, size=n)), k)
            if np.isfinite(z):
                null.append(z)
        if not ceil or not null:
            continue
        ceil_med, null_p95 = float(np.median(ceil)), float(np.percentile(null, 95))
        # 검정력: 완벽한 격자(천장)가 우연 상한(바닥 p95)을 못 넘으면 이 스케일에서
        # 어떤 격자를 넣어도 구별이 안 된다. 그런 칸의 R은 읽지 않는다.
        powered = ceil_med > null_p95
        out[f"{k}bar"] = {
            "period_s": float(np.median(np.diff(marks0))),
            "R": R, "mean_phase": ph, "offset": off,
            "ceiling_R_median": ceil_med,
            "null_R_median": float(np.median(null)),
            "null_R_p95": null_p95,
            "powered": bool(powered),
            "score": (float((R - null_p95) / (ceil_med - null_p95))
                      if powered else float("nan")),
        }
    return out


def bpm_stability(beats: np.ndarray) -> dict:
    """템포가 곡 안에서 일정한가. §3 다중 레이트는 마디 격자가 서야 성립한다.

    템포가 변하면 중앙값 BPM 하나로 요약한 격자가 곡의 어느 부분에서도 안 맞을
    수 있다. 옥타브 에러와 구별해야 한다.
    """
    if len(beats) < 4:
        return {}
    inst = 60.0 / np.diff(beats)
    return {"bpm_p10": float(np.percentile(inst, 10)),
            "bpm_p50": float(np.percentile(inst, 50)),
            "bpm_p90": float(np.percentile(inst, 90)),
            "bpm_iqr": float(np.percentile(inst, 75) - np.percentile(inst, 25))}


def tolerance_hit(events: np.ndarray, marks: np.ndarray, tol: float) -> dict:
    """±tol 안에 마크가 있는 사건 비율 + **우연 적중률**.

    우연 적중률을 같이 안 내면 이 숫자는 읽을 수 없다. 마크가 조밀하면
    아무 격자나 통과한다 — 그게 이 지표를 판정에서 뺀 이유다.
    """
    if not len(marks) or not len(events):
        return {"hit": float("nan"), "chance": float("nan")}
    d = np.abs(events[:, None] - marks[None, :]).min(axis=1)
    period = float(np.median(np.diff(marks))) if len(marks) > 1 else float("inf")
    return {"hit": float((d <= tol).mean()),
            "chance": float(min(1.0, 2 * tol / period)) if period > 0 else 1.0,
            "median_dist_s": float(np.median(d))}


# ─────────────────────────────────────────────────────────── 조건 간 흔들림

def grid_delta(a: np.ndarray, b: np.ndarray) -> dict:
    """두 격자가 얼마나 다른가. a의 각 마크에서 b의 최근접까지 중앙값."""
    if not len(a) or not len(b):
        return {"median_abs_dt_s": float("nan"), "count_a": len(a), "count_b": len(b)}
    d = np.abs(a[:, None] - b[None, :]).min(axis=1)
    return {"median_abs_dt_s": float(np.median(d)),
            "p90_abs_dt_s": float(np.percentile(d, 90)),
            "count_a": int(len(a)), "count_b": int(len(b))}


def octave_check(bpm: float) -> str:
    lo, hi = BPM_EXPECTED
    if lo <= bpm <= hi:
        return "정상"
    for mult, name in ((2.0, "절반으로 검출"), (0.5, "두 배로 검출"),
                       (4.0, "1/4로 검출"), (0.25, "4배로 검출")):
        if lo <= bpm * mult <= hi:
            return f"옥타브 에러 의심 — {name}"
    return "범위 밖 (옥타브로 설명 안 됨)"


# ─────────────────────────────────────────────────────────── 플롯

def plot(rows: list[dict], dest: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for cand in ("Malgun Gothic", "Yu Gothic", "MS Gothic", "DejaVu Sans"):
        if any(f.name == cand for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    ref = [r for r in rows if r["checkpoint"] == CHECKPOINTS[0] and not r["dbn"]]
    if not ref:
        return
    n = len(ref)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6),
                             subplot_kw={"projection": "polar"})
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, ref):
        phi = np.asarray(r["_bar_phases"])
        if len(phi):
            ax.hist(2 * np.pi * phi, bins=16, range=(0, 2 * np.pi),
                    color="tab:blue", alpha=0.75)
            st = r["bar"]
            if np.isfinite(st["R"]):
                top = ax.get_ylim()[1]
                ax.annotate("", xy=(2 * np.pi * st["mean_phase"], st["R"] * top),
                            xytext=(0, 0),
                            arrowprops=dict(color="tab:red", width=2, headwidth=8))
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(np.linspace(0, 2 * np.pi, 4, endpoint=False))
        ax.set_xticklabels(["마디 머리", "2박", "3박", "4박"], fontsize=8)
        ax.set_yticklabels([])
        st = r["bar"]
        ax.set_title(f"{r['track'][:22]}\nR={st['R']:.2f}  p={st['p']:.3f}  "
                     f"n={st['n']}", fontsize=9)

    fig.suptitle(
        f"주석 사건이 마디 안 어디에 떨어지는가 ({CHECKPOINTS[0]}, dbn=False) — "
        "빨강 화살표 = 평균 벡터.  [주의] 격자는 비인과 컴포넌트이고, "
        "마디 스케일은 초 단위 주석 때문에 검정력이 없다 (천장<바닥)", fontsize=9)
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)


def _verify_dbn(device: str) -> None:
    """격리 DBN이 `File2Beats(dbn=True)`와 **같은 값**을 내는지 확인한다.

    HPSS·STFT 청킹 때와 같은 계기 점검이다. 그때 한 번 틀렸고(STFT를 청크마다
    다시 뜨자 경계 패딩 때문에 값이 어긋났다) 그 교훈이 여기 걸려 있다 —
    **격리는 자르는 것이 아니라 옮기는 것이어야 한다.**

    292 s 트랙은 통짜 쪽이 죽으므로 대조가 안 된다. **되는 트랙에서 확인하고,
    안 되는 트랙은 그 확인을 근거로 격리본을 쓴다.**
    """
    from beat_this.inference import File2Beats

    paths = sorted(p for p in TARGET_DIR.iterdir()
                   if p.suffix.lower() in {".wav", ".flac", ".mp3"})
    print("격리 DBN 검증 — 통짜 `File2Beats(dbn=True)` 대비\n")
    print(f"   {'트랙':24}{'통짜':>8}{'격리':>8}{'비트 최대|Δ|':>13}"
          f"{'다운비트 최대|Δ|':>16}")
    for p in paths:
        try:
            f2b = File2Beats(checkpoint_path=CHECKPOINTS[0], device=device, dbn=True)
            wb, wd = f2b(str(p))
        except Exception as e:                       # noqa: BLE001
            print(f"   {p.stem[:22]:24}{'죽음':>8}"
                  f"{'':>8}  ← {type(e).__name__}: {str(e)[:44]}")
            continue
        g = _isolated_dbn(p, CHECKPOINTS[0], device)
        db = (np.abs(np.asarray(wb) - g["beats"]).max()
              if len(wb) == len(g["beats"]) else float("nan"))
        dd = (np.abs(np.asarray(wd) - g["downbeats"]).max()
              if len(wd) == len(g["downbeats"]) else float("nan"))
        print(f"   {p.stem[:22]:24}{len(wb):8d}{len(g['beats']):8d}"
              f"{db:13.3e}{dd:16.3e}")


# ─────────────────────────────────────────────────────────── main

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="D3 다운비트 격자 (비인과 컴포넌트)")
    ap.add_argument("--quick", action="store_true", help="final0 / dbn=False 만")
    ap.add_argument("--sweep", action="store_true",
                    help="피크 임계 스윕만 돈다. beat_this가 0.5로 하드코딩한 상수")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true",
                    help="사전 등록 잠금 우회. 쓰지 말 것")
    ap.add_argument("--decode-act", help="내부용 — 격리 프로세스 Viterbi 입력")
    ap.add_argument("--decode-out", help="내부용 — 격리 프로세스 Viterbi 출력")
    ap.add_argument("--verify-dbn", action="store_true",
                    help="격리 DBN이 File2Beats(dbn=True)와 같은 값을 내는지 확인")
    args = ap.parse_args()

    if args.decode_act:
        g = _decode_act(np.load(args.decode_act))
        np.savez(args.decode_out, **g)
        return

    if args.verify_dbn:
        _verify_dbn(args.device)
        return

    print("=" * 78)
    print("  D3 — 다운비트 격자")
    print("  ⚠ beat_this는 **비인과**다. 파일 전체를 본다.")
    print("    Slice01 §3-(b)에 따라 '전주의적 비인과 컴포넌트'로 선언하고 쓴다.")
    print("    이 격자를 소비하는 산출물은 전부 같은 선언을 전파해야 한다.")
    print("=" * 78)

    # 사전 등록 보호 (§8). 다운비트 격자도 프레임 시계열이고, 격자를 보고 나면
    # "여기서 파트가 바뀐다"가 읽힌다. 주석 없는 대상 트랙은 재지 않는다.
    anns, why = ann_mod.registered(ROOT / "Docs" / "annotations")
    for w in why:
        print(f"[사전등록 미완] {w}", file=sys.stderr)

    paths = sorted(p for p in TARGET_DIR.iterdir()
                   if p.suffix.lower() in {".wav", ".flac", ".aiff", ".w64"})
    blocked = [p for p in paths if p.name not in anns]
    if blocked and not args.force:
        for p in blocked:
            print(f"[차단] 사전 등록 안 된 대상 트랙: {p.name}", file=sys.stderr)
        print("        주석을 완성하고 **커밋한 뒤에** 측정한다.", file=sys.stderr)
        paths = [p for p in paths if p not in blocked]
    if not paths:
        print("잴 것이 없다.")
        return

    # DBN 후처리는 madmom을 요구한다. `Slice01.md` §8이 "madmom은 일부 모델
    # 비상업 / 유지보수 상태 불확실 — 설치 검증부터"라고 이미 경고한 의존성이라
    # 없으면 조용히 빼지 말고 **없다고 찍고** 뺀다. 오차 막대의 축이 하나 줄었다는
    # 사실이 산출물에 남아야 한다.
    try:
        import madmom  # noqa: F401
        has_dbn = True
    except Exception:
        has_dbn = False
        print("[조건 축소] madmom 미설치 → DBN 후처리 조건을 뺀다. "
              "오차 막대는 체크포인트 3종만으로 낸다 (Slice01 §8의 그 의존성).",
              file=sys.stderr)

    conds = ([(CHECKPOINTS[0], False)] if args.quick
             else [(c, False) for c in CHECKPOINTS]
             + ([(CHECKPOINTS[0], True)] if has_dbn else []))

    if args.sweep:
        print("\n피크 임계 스윕 — `beat_this`가 0.5(logit>0)로 **하드코딩**한 상수다.")
        print("D3 오차 막대(체크포인트 3 × 후처리 2)가 이 축만 안 흔들었다. [D-11]\n")
        sw_all: dict[str, dict] = {}
        for p in paths:
            sw = sweep_threshold(p, CHECKPOINTS[0], args.device)
            base = np.asarray(sw["p=0.5"]["_downbeats"])
            print(f"▸ {p.stem[:44]}")
            print(f"   {'임계':>6} {'비트':>6} {'다운비트':>8} {'BPM':>7} {'IQR':>7}   "
                  f"기본(0.5) 대비 다운비트 중앙|Δt|")
            for k, v in sw.items():
                d = grid_delta(base, np.asarray(v["_downbeats"]))
                mark = "  ← 기본값" if v["is_default"] else ""
                print(f"   {v['prob']:6.1f} {v['n_beats']:6d} {v['n_downbeats']:8d} "
                      f"{v['bpm']:7.1f} {v.get('bpm_iqr', float('nan')):7.1f}   "
                      f"{d['median_abs_dt_s']*1000:8.1f} ms{mark}")
            sw_all[p.stem] = {k: {kk: vv for kk, vv in v.items()
                                  if not kk.startswith('_')} for k, v in sw.items()}
            print()
        OUT.mkdir(exist_ok=True)
        (OUT / "beat_grid_threshold_sweep.json").write_text(
            json.dumps({"note": "beat_this postp_minimal의 임계는 하드코딩 상수 0.5"
                                " (logit>0). 파라미터로 노출되지 않는다.",
                        "checkpoint": CHECKPOINTS[0], "results": sw_all},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print("기록: out/beat_grid_threshold_sweep.json")
        return

    rng = np.random.default_rng(20260729)
    rows: list[dict] = []
    for p in paths:
        a = anns[p.name]
        events = np.array([e.t for e in a.events], dtype=float)
        nonint = int((events - np.floor(events) > 1e-9).sum())
        print(f"\n▸ {p.name}   주석 사건 {len(events)}건 "
              f"(정수 초 아님 {nonint}건)")

        for ckpt, dbn in conds:
            g = run_grid(p, ckpt, dbn, args.device)
            beats, downs = g["beats"], g["downbeats"]
            bpm = tempo_bpm(beats)
            bar_phi, bar_out = phases(events, downs)
            beat_phi, beat_out = phases(events, beats)

            r = {
                "track": p.stem, "file": p.name,
                "checkpoint": ckpt, "dbn": dbn,
                "causal": False,
                "n_beats": int(len(beats)), "n_downbeats": int(len(downs)),
                "bpm": bpm, "beats_per_bar": beats_per_bar(beats, downs),
                "octave": octave_check(bpm),
                "bar": rayleigh(bar_phi), "beat": rayleigh(beat_phi),
                "bpm_stability": bpm_stability(beats),
                "phase_reference": phase_reference(downs, len(events), rng),
                "multiscale": multiscale_phase(events, downs, rng),
                "events_outside_grid": bar_out,
                "tolerance": {f"±{t}s": tolerance_hit(events, downs, t)
                              for t in TOLERANCES},
                "_bar_phases": bar_phi.tolist(),
                "_downbeats": downs.tolist(), "_beats": beats.tolist(),
            }
            rows.append(r)
            b, bt = r["bar"], r["beat"]
            ref = r["phase_reference"].get("floor", {})
            ceil_txt = (f"천장 {ref['ceiling_R_median']:.2f} "
                        f"(위상 {ref['ceiling_mean_phase']:.2f}) · "
                        f"바닥 {ref['null_R_p95']:.2f}") if ref else "천장 —"
            st = r["bpm_stability"]
            print(f"   {ckpt} dbn={str(dbn):5} │ {bpm:6.1f} BPM "
                  f"(IQR {st.get('bpm_iqr', float('nan')):5.1f}, "
                  f"{r['beats_per_bar']:.1f}박/마디, {r['octave']})")
            print(f"   {'':17}│ 마디위상 R={b['R']:.2f} 평균={b['mean_phase']:.2f} "
                  f"p={b['p']:.3f}  │  {ceil_txt}  │ 비트위상 R={bt['R']:.2f}")
            for name, m in r["multiscale"].items():
                mark = "" if m["powered"] else "   ← 검정력 없음(천장≤바닥). R 읽지 말 것"
                sc = f"점수 {m['score']:+.2f}" if m["powered"] else "점수 —"
                print(f"   {'':17}│ {name:>5} ({m['period_s']:4.1f}s) "
                      f"R={m['R']:.2f}  천장 {m['ceiling_R_median']:.2f} "
                      f"바닥 {m['null_R_p95']:.2f}  {sc}{mark}")

    # ── 조건 간 흔들림 = 오차 막대 (§7-11)
    print("\n" + "=" * 78)
    print("  오차 막대 — 같은 오디오, 조건만 바꿨을 때 격자가 얼마나 흔들리나")
    print("=" * 78)
    stability: dict[str, dict] = {}
    for p in paths:
        rs = [r for r in rows if r["file"] == p.name]
        base = next((r for r in rs if r["checkpoint"] == CHECKPOINTS[0]
                     and not r["dbn"]), None)
        if base is None or len(rs) < 2:
            continue
        ent = {}
        for r in rs:
            if r is base:
                continue
            key = f"{r['checkpoint']}/dbn={r['dbn']}"
            ent[key] = {
                **grid_delta(np.asarray(base["_downbeats"]),
                             np.asarray(r["_downbeats"])),
                "bpm_delta": r["bpm"] - base["bpm"],
                "R_delta": r["bar"]["R"] - base["bar"]["R"],
            }
        stability[p.stem] = ent
        print(f"\n▸ {p.stem[:40]}   (기준 {CHECKPOINTS[0]}/dbn=False)")
        for k, v in ent.items():
            print(f"   {k:16} 다운비트 중앙 |Δt| {v['median_abs_dt_s']*1000:7.1f} ms "
                  f"· p90 {v['p90_abs_dt_s']*1000:7.1f} ms "
                  f"· ΔBPM {v['bpm_delta']:+.2f} · ΔR {v['R_delta']:+.3f}")

    OUT.mkdir(exist_ok=True)
    plot(rows, OUT / "beat_grid_phase.png")
    payload = {
        "causal": False,
        "causal_note": (
            "beat_this는 파일 전체를 본다. Slice01 §3-(b)에 따라 전주의적 "
            "비인과 컴포넌트로 선언하고 쓴다. 이 격자를 소비하는 산출물은 "
            "이 필드를 전파해야 한다."
        ),
        # [M-27] "비인과"라고만 적으면 선언에 정보가 없다. **의존 범위가 층마다
        # 다르다** — 같은 산출물 안에서 셋으로 갈린다. 소비하는 코드는 자기가
        # 실제로 쓴 층의 **최댓값**을 전파해야 한다.
        "noncausal_span_s": {
            "postproc_minimal": 0.07,   # ±70 ms 국소 최대 창
            "activation_chunk": 30.0,   # chunk_size=1500 프레임 / 50 fps
            "postproc_dbn": "whole_file",   # Viterbi 역추적 — 끝까지 보고 되돌아온다
            # **설치 여부가 아니라 실제 사용 여부로 정한다.** madmom이 깔려 있어도
            # 이번 실행이 DBN을 안 돌렸으면 이 산출물의 비인과 범위는 30 s다.
            # 설치 기준으로 적으면 안 쓴 층까지 전파돼 [M-27]이 스스로 무의미해진다.
            "effective_max": ("whole_file" if any(d for _, d in conds) else 30.0),
        },
        "dbn_model_limits": {
            # DBN이 **원리상 낼 수 없는** 답. 이걸 모르고 DBN 결과를 정답으로 쓰면
            # "모형이 못 내는 답"을 "대상에 없는 것"으로 만든다 → [D-19] 위반
            "beats_per_bar": [3, 4],    # 2박 마디를 표현할 수 없다
            "min_bpm": 55.0, "max_bpm": 215.0,
        } if any(d for _, d in conds) else None,
        "peak_threshold": {
            "value": 0.5, "hardcoded_in": "beat_this Postprocessor.postp_minimal",
            "note": "파라미터로 노출되지 않는다. --sweep으로 흔들어 본 결과 "
                    "다운비트 위치는 0.2~0.8에서 불변(중앙 0.0 ms). [M-28]",
        },
        "scoring_note": (
            "±0.5s/±3s 허용오차는 보고만 하고 판정에 쓰지 않는다. 다운비트가 "
            "조밀해 우연 적중률이 각각 ~73%/100%다. 판정은 위상 집중도(Rayleigh)."
        ),
        "bpm_expected": BPM_EXPECTED,
        "conditions": [{"checkpoint": c, "dbn": d} for c, d in conds],
        "dbn_available": has_dbn,
        "results": [{k: v for k, v in r.items() if not k.startswith("_")}
                    for r in rows],
        "stability": stability,
    }
    (OUT / "beat_grid.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n기록: out/beat_grid.json · out/beat_grid_phase.png")


if __name__ == "__main__":
    main()
