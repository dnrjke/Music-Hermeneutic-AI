"""렌즈 **인증** — 이름 붙인 속성을 실제로 읽는가.

`src/lens_diagnosis.py`가 *"이 렌즈가 쓸모 있는가"*를 물었다면 여기서는
*"이 렌즈가 정말 그 렌즈인가"*를 묻는다. 둘은 보완 관계이고 순서가 있다 —
**쓸모를 재기 전에 무엇을 재는지부터 확인해야 한다.**

## 왜 이게 이 프로젝트에서 특히 필요한가 — 같은 실패를 이미 두 번 겪었다

**[D-10] / [L-12]** — dB 영역 L2 정규화를 "레벨 제거"라고 불렀다. 그렇게
부르는 순간 전 트랙 유사도 0.94~0.99가 실제 관측으로 읽혔는데, 실은 그 이름이
안 맞아서 생긴 인공물이었다(평균을 빼야 지워진다). **연산에 이름을 붙였는데
그 이름값을 안 한 것이다.**

**[L-13]** — 천장 점유율은 리미팅을 정확히 잰다. 다만 우리가 필요한 프레임
다양성을 안 잰다. **도구가 제 일을 정확히 하는데 그 일이 우리가 필요한 일이
아닌** 경우다.

**렌즈 층에는 그 규율이 없었다.** `src/features.py`의 `LENSES` 딕셔너리는
특징 접두사를 이름에 묶어 놓은 것이고, **그 이름이 맞는지는 한 번도 확인된 적이
없다.** 지금까지 가지고 있던 것은 렌즈가 아니라 **렌즈 후보**다.

*(스템 층의 [D-22]와 혼동하지 말 것 — 저쪽은 스템 범주가 틀렸다는 말이 아니다.
D2 청취 판정은 분리 품질 **통과**였다. [D-22]가 금지하는 것은 특정 성분의
귀속이 모델 간에 뒤집히므로 그걸 음악의 사실로 인용하지 말라는 것이고, 여기
문제는 귀속이 아니라 **이름과 계산 내용의 일치**다.)*

이게 특히 위험한 이유는 이 프로젝트의 산출물이 **산문**이라는 데 있다.
`L_timbre`라는 이름을 쓰는 순간 독자는 "음색을 읽는구나"라고 믿는데, 실제로는
고역 에너지만 읽고 있었다면 그건 설명 가능성이 아니라 **설명 착시**다.
[D-15](로그에 없는 사건 언급 금지)가 사건에 건 것을 축에도 걸어야 한다.

## ⚠ 원 제안대로는 못 한다 — 재합성이 슬라이스 1 밖이다

"같은 음색 / 다른 리듬" 같은 통제 자극을 만들려면 재합성이 필요하고, 그건
`Slice01.md` §11과 `DECISIONS.md` §1이 **명시적으로 범위 밖**으로 둔 것이다
(형태/질감 독립 조작 = 북극성).

대신 **불변량을 해석적으로 말할 수 있는 조작**만 쓴다. "귀로 들으니 리듬만
바뀐 것 같다"가 아니라 **"이 조작은 모노 합을 정확히 보존한다"**처럼 증명되는
것만 넣는다. 그게 이 코퍼스에서 통제 자극에 가장 가까운 물건이다.

| 조작 | 정확히 보존되는 것 | 겨냥 |
|---|---|---|
| `gain` | LUFS 정규화 뒤 **완전 동일** | 바닥 (파이프라인 잡음) |
| `noise` | 거의 전부 (−40 dBFS) | 바닥 (민감도 하한) |
| `mono_fold` · `widen` | **모노 합 `0.5(L+R)`을 정확히** | `L_space` |
| `bandstop_low` · `bandstop_high` | **시간축을 정확히** (선형위상 FIR) | `L_spectral` |
| `compress` | 시간축·대역 비율(근사) | `L_timbre` (crest·hpss) |
| `lowband_shift` | 재료·길이 (저역만 반박 지연) | `L_rhythm` |
| `phase_rand` | 파워 스펙트럼 (Wiener–Khinchin) | **천장** |

### 이 설계의 핵심 — `mono_fold`가 도구를 검사한다

`features.extract_from`은 `mono = 0.5(L + R)`에서 `L_rhythm`·`L_timbre`·
`L_spectral`을 전부 계산한다. mid/side 조작은 모노 합을 **정확히** 보존한다:

```
mono_fold : L' = R' = (L+R)/2         →  0.5(L'+R') = (L+R)/2   ✓
widen     : L' = M+2S, R' = M−2S      →  0.5(L'+R') = M = (L+R)/2 ✓
```

LUFS 정규화가 스칼라 게인을 넣지만 세 렌즈의 특징은 **전부 비율·형상이라
게인 불변**이다(대역비·crest·centroid·flatness·hpss, 그리고 `ref=np.max`를 쓰는
superflux까지).

> **따라서 `mono_fold`·`widen`에서 `L_rhythm`·`L_timbre`·`L_spectral`은
> 정확히 0이어야 한다.** 0이 아니면 렌즈가 틀린 게 아니라 **이 계측기가 고장 난
> 것**이다. [D-18]의 천장·바닥에 더해 **자기 점검**이 하나 박혀 있는 셈이다.

## 무엇을 인증할 수 있고 무엇을 못 하는가 ([D-19])

**직교성은 기준으로 쓰지 않는다.** 실제 오디오 조작은 직교하지 않는다 —
30–120 Hz를 지우면 킥의 **온셋**도 사라지므로 `L_rhythm`이 같이 움직인다.
그게 결함이 아니라 이 소재의 성질이다: **하드코어의 킥은 왜곡된 신스라 하나의
지각 객체가 30 Hz부터 2 kHz까지 걸쳐 있다**([D-22]). 직교성을 기준으로 삼으면
**모형이 못 내는 답을 대상에 없는 것으로 만든다**([D-19]).

그래서 기준은 **선택도(selectivity)**다 — 자기 겨냥 조작에 다른 겨냥 조작보다
얼마나 더 민감한가. 그리고 이건 **동일성 증명이 아니다**: 조작 A에 민감하다는
것은 "A가 바꾼 무언가를 읽는다"이지 "A의 이름이 가리키는 속성을 읽는다"가
아니다. **이름 붙이기는 끝까지 사람의 행위로 남는다.** 이 파일이 주는 것은
그 이름에 붙일 **반응 행렬**이다.

사용:
  python src/lens_validation.py                  # 대상 4곡 × 조작 10종
  python src/lens_validation.py --track 03       # 하나만
  python src/lens_validation.py --self-check     # mono_fold 0-예측만 빠르게
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod    # noqa: E402
import features as feat_mod     # noqa: E402
import hub_diagnosis as hub     # noqa: E402
import multirate as mr          # noqa: E402
import predictor as pred        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CACHE = OUT / "lens_validation_cache"
SR = feat_mod.SR

SCALE_FLOOR_REL = pred.SCALE_FLOOR_REL
Z_CLIP = pred.Z_CLIP
CEILING = "phase_rand"          # 천장을 주는 조작
FLOORS = ("gain", "noise")      # 바닥을 주는 조작

# 겨냥 표 — **결과를 보기 전에 고정한다.** 어느 조작이 어느 렌즈를 겨냥하는지가
# 선택도 계산의 전부이므로, 나중에 바꾸면 채점이 무의미해진다 ([D-21]).
TARGETS = {
    "L_rhythm": ["lowband_shift"],
    "L_timbre": ["compress"],
    # `bandstop_mid`는 §4-h에서 추가됐다. **구멍 메우기 이상이다** —
    # low·high만 때려 온 상태에서 mid를 때리는 것은 "알맹이가 정말 거기
    # 있는가"에 대한 직접 검사다(예측 G). 다만 탐침을 늘리면 다른 렌즈의
    # `best_other`가 바뀌어 §4-f·§4-g의 선택도가 전부 움직인다 — 렌즈가
    # 나빠진 게 아니라 탐침이 늘어난 것이다.
    "L_spectral": ["bandstop_low", "bandstop_mid", "bandstop_high"],
    "L_space": ["mono_fold", "widen"],
}

# 조작이 지우는 대역의 폭 — 겹침·반응이 mid에서 크게 나와도 **"앵커를
# 나르니까"가 아니라 "에너지를 가장 많이 지우니까"일 수 있다**([D-24] 교란).
# 그래서 ΔLUFS를 같이 낸다 ([M-32] — 통제를 출력이 아니라 라우드니스에 건다).
BAND_OCTAVES = {"bandstop_low": 2.0, "bandstop_mid": 4.1, "bandstop_high": 3.3}


# ─────────────────────────────────────────────────────────── 조작

def _fir_bandstop(lo: float, hi: float, ntaps: int = 8193) -> np.ndarray:
    """선형위상 band-stop. **홀수 탭 + `mode='same'`이라 시간축이 정확히 보존된다.**

    [M-31]이 V1 교란에 지정한 것과 같은 사양이다(8193-tap 선형위상). 여기서
    먼저 구현해 두면 (c)가 그대로 가져다 쓴다.
    """
    from scipy.signal import firwin

    return firwin(ntaps, [lo, hi], fs=SR, pass_zero=True)


def _apply(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    from scipy.signal import fftconvolve

    return fftconvolve(x, h, mode="same").astype(np.float32)


def _compress(x: np.ndarray, thr_db: float = -24.0, ratio: float = 4.0,
              atk_ms: float = 1.0, rel_ms: float = 60.0) -> np.ndarray:
    """단순 피드포워드 컴프레서. 트랜지언트를 눌러 crest·hpss를 움직인다.

    **이 프로젝트의 소재에 딱 맞는 조작이다** — §3-(a)가 관측한 것이 바로
    리미터가 crest를 무너뜨리는 현상이고, 여기서는 그걸 통제된 크기로 건다.
    시간축은 그대로고 대역 비율도 근사적으로 보존된다.
    """
    a_atk = float(np.exp(-1.0 / (SR * atk_ms / 1000.0)))
    a_rel = float(np.exp(-1.0 / (SR * rel_ms / 1000.0)))
    env = np.abs(x).astype(np.float64)
    # 한 극점 어택/릴리스 — 파이썬 루프를 피하려고 릴리스만 IIR로 근사한다
    from scipy.signal import lfilter
    slow = lfilter([1 - a_rel], [1, -a_rel], env)
    fast = lfilter([1 - a_atk], [1, -a_atk], env)
    env = np.maximum(slow, fast)
    thr = 10 ** (thr_db / 20.0)
    over = np.maximum(env / thr, 1.0)
    return (x * over ** (1.0 / ratio - 1.0)).astype(np.float32)


def _lowband_shift(x: np.ndarray, beat_s: float) -> np.ndarray:
    """30–120 Hz만 반박 지연시켜 되섞는다. **킥 타이밍만 흔든다.**

    스템을 안 쓴다 — 스템 귀속은 모델 의존이고([D-22]) 쓰기 게인 결함도
    있다([L-20]). 대역은 그 둘 다 없고, [M-31]이 이미 킥 타점 에너지의
    69.6~73.7%가 30–120 Hz에 있음을 실측했다.
    """
    from scipy.signal import firwin

    hbp = firwin(8193, [30.0, 120.0], fs=SR, pass_zero=False)
    band = _apply(hbp, x)
    d = int(round(beat_s / 2 * SR))
    shifted = np.concatenate([np.zeros(d, dtype=np.float32), band[:-d]]) if d else band
    return (x - band + shifted).astype(np.float32)


def transforms(beat_s: float) -> dict:
    """조작 이름 → `(L, R) → (L, R)`. **불변량은 docstring 표에 적혀 있다.**"""
    rng = np.random.default_rng(20260731)
    h_lo = _fir_bandstop(30.0, 120.0)
    h_mid = _fir_bandstop(120.0, 2000.0)
    h_hi = _fir_bandstop(8000.0, 20000.0)

    def mid_side(L, R, s_gain):
        M, S = 0.5 * (L + R), 0.5 * (L - R)
        return (M + s_gain * S).astype(np.float32), (M - s_gain * S).astype(np.float32)

    return {
        "identity": lambda L, R: (L, R),
        "gain": lambda L, R: (L * 0.5, R * 0.5),
        "noise": lambda L, R: (
            L + rng.normal(0, 10 ** (-40 / 20), len(L)).astype(np.float32),
            R + rng.normal(0, 10 ** (-40 / 20), len(R)).astype(np.float32)),
        "mono_fold": lambda L, R: mid_side(L, R, 0.0),
        "widen": lambda L, R: mid_side(L, R, 2.0),
        "bandstop_low": lambda L, R: (_apply(h_lo, L), _apply(h_lo, R)),
        "bandstop_mid": lambda L, R: (_apply(h_mid, L), _apply(h_mid, R)),
        "bandstop_high": lambda L, R: (_apply(h_hi, L), _apply(h_hi, R)),
        "compress": lambda L, R: (_compress(L), _compress(R)),
        "lowband_shift": lambda L, R: (_lowband_shift(L, beat_s),
                                       _lowband_shift(R, beat_s)),
        "phase_rand": lambda L, R: (hub.phase_randomize(L, rng),
                                    hub.phase_randomize(R, rng)),
    }


# ─────────────────────────────────────────────────────────── 반응 측정

def response(F0, F1, names: list[str]) -> dict:
    """조작 전후의 특징 변화. **척도는 원본에서만 뽑아 둘에 같이 쓴다.**

    변환본에서 척도를 다시 뽑으면 조작이 분산을 바꾼 만큼이 지워진다.
    예측기와 같은 표준화(MAD + 상대 하한 + `±Z_CLIP` 절단)를 쓰므로 여기서 재는
    변화가 `sim_L`이 실제로 보는 변화와 같은 좌표계에 있다.
    """
    n = min(len(F0.X), len(F1.X))
    X0, X1 = F0.X[:n].astype(np.float64), F1.X[:n].astype(np.float64)
    med = np.median(X0, axis=0)
    mad = np.median(np.abs(X0 - med), axis=0) * 1.4826
    s = np.maximum(mad, SCALE_FLOOR_REL * np.abs(med)).clip(min=1e-9)
    z0 = np.clip((X0 - med) / s, -Z_CLIP, Z_CLIP)
    z1 = np.clip((X1 - med) / s, -Z_CLIP, Z_CLIP)
    d2 = (z1 - z0) ** 2

    out = {"n_frames": int(n),
           "per_feature": {nm: float(np.median(d2[:, i]))
                           for i, nm in enumerate(names)}}
    for ln in pred.LENS_ORDER + [pred.REFERENCE_LENS]:
        idx = pred.lens_index(names, ln)
        out[ln] = float(np.median(d2[:, idx].mean(axis=1)))
    return out


def _measure_dlufs(path: Path, fn) -> float:
    """조작이 지운 라우드니스. 특징 추출 없이 이것만 잰다."""
    import pyloudnorm as pyln

    L0, R0 = feat_mod.read_raw(path)
    meter = pyln.Meter(SR)
    lo0 = meter.integrated_loudness(np.stack([L0, R0], axis=1))
    L, R = fn(L0, R0)
    return float(meter.integrated_loudness(np.stack([L, R], axis=1)) - lo0)


def features_for(path: Path, tname: str, fn, refresh: bool = False):
    """조작본의 특징 + **조작이 지운 라우드니스**(ΔLUFS).

    ΔLUFS는 [D-24]가 요구한 교란 통제다 — 넓은 대역을 지우면 반응이 큰 것이
    당연하므로, "앵커를 나르니까"와 "에너지를 많이 지우니까"를 가르려면
    조작의 크기를 같이 실어야 한다([M-32]: 통제를 출력이 아니라 라우드니스에
    건다). 정규화 **이전**에 재야 조작이 지운 양이 나온다.

    디스크 캐시 — 292 s 트랙이 추출에 2분 걸린다.
    """
    import pyloudnorm as pyln

    stamp = int(Path(feat_mod.__file__).stat().st_mtime)
    dest = CACHE / f"{path.stem}__{tname}__{stamp}.npz"
    if not refresh and dest.exists():
        z = np.load(dest, allow_pickle=False)
        F = feat_mod.Features(X=z["X"], names=[str(v) for v in z["names"]],
                              times=z["times"], sr=int(z["sr"]), hop=int(z["hop"]))
        if "dlufs" in z:
            return F, float(z["dlufs"])
        # ΔLUFS는 나중에 추가된 필드다. 특징을 다시 뽑지 않고 그것만 채운다 —
        # 재추출은 40분이고 라우드니스 측정은 몇 초다
        dl = _measure_dlufs(path, fn)
        np.savez_compressed(dest, X=F.X, names=np.asarray(F.names), times=F.times,
                            sr=F.sr, hop=F.hop, dlufs=dl)
        return F, dl
    L0, R0 = feat_mod.read_raw(path)
    L, R = fn(L0, R0)
    meter = pyln.Meter(SR)
    lo0 = meter.integrated_loudness(np.stack([L0, R0], axis=1))
    dlufs = float(meter.integrated_loudness(np.stack([L, R], axis=1)) - lo0)
    # 조작을 먼저 걸고 **그다음에** LUFS 정규화 — 실제 파이프라인 순서와 같다
    F = feat_mod.extract_from(*feat_mod.lufs_normalize(L, R))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, X=F.X, names=np.asarray(F.names), times=F.times,
                        sr=F.sr, hop=F.hop, dlufs=dlufs)
    return F, dlufs


# ─────────────────────────────────────────────────────────── main

def beat_seconds(path: Path) -> float:
    """격자에서 비트 주기. 없으면 0.35 s(≈170 BPM)로 간다."""
    try:
        g = mr.load_grid(path, mr.DEFAULT_CHECKPOINT, mr.DEFAULT_DBN, "cuda")
        return float(np.median(np.diff(g["beats"])))
    except Exception:
        return 0.35


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="렌즈 인증 — 이름값을 하는가")
    ap.add_argument("--track")
    ap.add_argument("--self-check", action="store_true",
                    help="mono_fold의 0-예측만 빠르게 확인")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--json", default="lens_validation.json")
    args = ap.parse_args()

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    order = ["identity", "gain", "noise", "mono_fold", "widen", "bandstop_low",
             "bandstop_mid", "bandstop_high", "compress", "lowband_shift",
             "phase_rand"]
    if args.self_check:
        order = ["identity", "mono_fold", "widen"]

    print("⚠ 이 파일이 재는 것은 **민감도**이지 동일성이 아니다.")
    print("   조작 A에 민감 = 'A가 바꾼 무언가를 읽는다'이지 'A의 이름이 가리키는")
    print("   속성을 읽는다'가 아니다. 이름 붙이기는 끝까지 사람의 행위다ㅤ([D-19])\n")

    doc: dict = {"note": ("불변량을 해석적으로 말할 수 있는 조작만 쓴다. "
                          "재합성은 슬라이스 1 밖이다 (Slice01 §11)"),
                 "targets": TARGETS, "ceiling": CEILING, "floors": list(FLOORS),
                 "track": {}}

    for p in mr.target_paths(args.track):
        if p.name not in reg:
            print(f"▸ {p.name}  [잠금] 사전 등록 주석 없음 (§8)")
            continue
        beat_s = beat_seconds(p)
        tf = transforms(beat_s)
        F0, _ = features_for(p, "identity", tf["identity"], args.refresh)
        rows: dict = {}
        for tname in order:
            F1, dl = features_for(p, tname, tf[tname], args.refresh)
            rows[tname] = {**response(F0, F1, F0.names), "dlufs": dl,
                           "octaves": BAND_OCTAVES.get(tname)}
        doc["track"][p.stem] = {"beat_s": beat_s, "response": rows}

        print(f"▸ {p.name}   (비트 {beat_s:.3f} s)")
        print(f"   {'조작':16}{'L_rhythm':>10}{'L_timbre':>10}{'L_spectral':>11}"
              f"{'L_space':>9}{'ΔLUFS':>9}   겨냥")
        for tname in order:
            r = rows[tname]
            tgt = [ln for ln, ts in TARGETS.items() if tname in ts]
            tag = tgt[0].replace("L_", "") if tgt else (
                "천장" if tname == CEILING else "바닥" if tname in FLOORS else "—")
            oct_s = f" ({r['octaves']}옥타브)" if r.get("octaves") else ""
            print(f"   {tname:16}{r['L_rhythm']:10.4f}{r['L_timbre']:10.4f}"
                  f"{r['L_spectral']:11.4f}{r['L_space']:9.4f}{r['dlufs']:9.2f}"
                  f"   {tag}{oct_s}")

        # ── 자기 점검: mid/side 조작은 모노 합을 정확히 보존한다
        for tname in ("mono_fold", "widen"):
            if tname not in rows:
                continue
            bad = {ln: rows[tname][ln] for ln in ("L_rhythm", "L_timbre", "L_spectral")
                   if rows[tname][ln] > 1e-6}
            print(f"   [자기점검] {tname}: 모노 렌즈 셋이 정확히 0이어야 한다 → "
                  + ("**통과**" if not bad else f"⚠ 실패 {bad}"))

        if CEILING in rows:
            print(f"   {'선택도':16}", end="")
            sel = {}
            for ln in pred.LENS_ORDER:
                ceil = rows[CEILING][ln]
                rel = {t: rows[t][ln] / ceil if ceil > 0 else float("nan")
                       for t in order if t not in FLOORS + ("identity", CEILING)}
                mine = max((rel[t] for t in TARGETS[ln] if t in rel), default=float("nan"))
                other = max((v for t, v in rel.items() if t not in TARGETS[ln]),
                            default=float("nan"))
                # ── 천장이 천장 노릇을 하는지 확인한다. [L-19]가 여기서 되풀이됐다.
                #    위상 무작위화는 파워 스펙트럼을 **정확히** 보존하므로
                #    스펙트럼에서 유도된 특징(centroid·flatness·대역비)에는
                #    거의 항등원이다 — 실제로 bandstop_high가 천장을 넘는다.
                #    선택도는 own/other 비율이라 천장이 소거되므로 판정은 무사하다.
                sel[ln] = {"rel": rel, "own": mine, "best_other": other,
                           "own_raw": mine * ceil, "best_other_raw": other * ceil,
                           "noise_floor": rows["noise"][ln] if "noise" in rows else None,
                           "ceiling_raw": ceil,
                           "ceiling_is_ceiling": bool(max(rel.values()) <= 1.0),
                           "own_above_noise": bool(
                               mine * ceil > 3 * rows["noise"][ln]) if "noise" in rows
                           else None,
                           "selectivity": mine / other if other else float("nan")}
                print(f"{mine / other if other else float('nan'):>10.2f}", end="")
            print("   자기겨냥/최대타겨냥. >1이면 선택적")
            print(f"   {'판정':16}", end="")
            for ln in pred.LENS_ORDER:
                v = sel[ln]
                print(f"{('인증' if v['selectivity'] > 1 and v['own_above_noise'] else '탐침실패' if not v['own_above_noise'] else '미인증'):>10}", end="")
            print("   '탐침실패' = 겨냥 조작 반응이 잡음 바닥의 3배 이하 → 렌즈 판정 불가 ([D-19])")
            bad = [ln for ln in pred.LENS_ORDER if not sel[ln]["ceiling_is_ceiling"]]
            if bad:
                print(f"   ⚠ 천장({CEILING})이 천장이 아니다: {bad}. "
                      "위상 무작위화는 파워 스펙트럼을 정확히 보존하므로 "
                      "스펙트럼 유도 특징에는 거의 항등원이다 ([L-19] 재발). "
                      "선택도는 비율이라 소거되므로 판정은 무사하다")
            doc["track"][p.stem]["selectivity"] = sel
        print()

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"→ out/{args.json}")


if __name__ == "__main__":
    main()
