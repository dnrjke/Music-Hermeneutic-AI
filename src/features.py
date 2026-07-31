"""특징 벡터 — §4 예측기가 예측하는 대상. `Slice01.md` §2가 규격이다.

## 하나의 벡터, 여러 렌즈

**모든 렌즈가 같은 전체 특징 벡터를 예측한다**([R-06]). 렌즈가 바꾸는 것은
과거 검색의 가중(`sim_L`)뿐이고 예측 대상이 아니다. 렌즈마다 예측 대상을
바꾸면 `S(t)`가 렌즈 간 비교 불가가 되어 발산 지도가 사과와 오렌지를
비교하게 된다.

그래서 여기서는 **벡터 하나**를 만들고, 렌즈는 그 위의 **인덱스 집합**으로
정의한다(`LENSES`).

## 무엇을 넣고 무엇을 뺐나

에너지 계열은 몸통에서 **금지**다([D-07]). 실측 근거가 있다 — 대상 4곡에서
천장 점유율이 오를수록 사람이 들은 사건이 라우드니스에서 사라졌고(몸통 |Δ|
중앙값 1.88 → 0.35 LU), 역순이 하나도 없었다. 그래서 RMS·loudness novelty·
전대역 crest 단독은 안 쓴다.

대신 `Slice01.md` §2가 고른 것들을 넣는다. 전부 **비율·형상**이지 절대
레벨이 아니다 — 리미터가 지우지 못하는 축이다.

## 정규화 규약 — 어기면 D1이 잡으려던 인공물을 스스로 만든다

- **파일 단위 LUFS 정규화만 한다**(pyloudnorm). 트랙 내부는 리미팅이 이미
  평탄화했다
- **프레임 단위 정규화 금지**([D-17]). 남은 다이내믹스마저 지운다
- D1의 프레임별 레벨 제거([M-07])와 혼동하지 말 것 — 저쪽은 *유사도 계산용*
  이고 여기는 *특징 추출*이다. 목적이 반대다

## ⚠ 사이드체인 펌핑

고BPM 펌핑은 강한 주기적 진폭 변조라, 짧은 창의 어떤 에너지 특징도 이게
지배하고 **허위 주기성**을 만든다(`Slice01.md` §2). 여기서 만드는 것은
프레임 해상도 원시 특징이고, **비트 동기화는 상위 스케일 집계에서 한다**
(§3 다중 레이트). 프레임 스케일 곡선을 그대로 주기성 분석에 넣지 말 것.

사용:
  python src/features.py                       # 대상 전곡, 형상만 점검
  python src/features.py --track 03            # 하나만
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SR = 44100
N_FFT = 2048          # 46 ms
HOP = 256             # 5.8 ms. librosa 기본 512는 180 BPM 1/32음표(42 ms)에 경계선
N_MELS = 128
FMIN = 20.0
TARGET_LUFS = -23.0   # 파일 단위. 값 자체는 임의이고 트랙 간 정렬만 하면 된다

# 대역 정의 (Hz). `Slice01.md` §2가 지정한 것 + crest용 분할
BAND_LOW = (30.0, 120.0)      # 킥. drop/break의 실제 기능 표지
BAND_HIGH = (8000.0, 20000.0)  # hat / 노이즈 / riser
CREST_BANDS = [(30.0, 120.0), (120.0, 500.0), (500.0, 2000.0),
               (2000.0, 8000.0), (8000.0, 20000.0)]

SUPERFLUX_LAG = 2      # 프레임. Böck & Widmer DAFx-13
SUPERFLUX_MAX = 3      # 주파수축 max-filter 폭 (mel 빈)

# 온셋 포락선을 대역별로도 낸다 — 전대역 하나로는 고역이 지배한다.
#
# **기전이 통계가 아니라 구조다.** `n_mels=128` / `fmin=20` / `fmax=22050`에서
# 각 대역이 차지하는 mel 밴드 수가 이렇다:
#
#     30–120 Hz       3개    ← 킥
#     120–2000 Hz    49개    ← 신디 레이어 (HANDOFF §4-c가 알맹이라 특정한 대역)
#     2000–20000 Hz  71개    ← 하이햇·노이즈·riser
#
# 71 대 3이라 전대역 합산은 고역을 잰다. [M-38] 인증이 그걸 실측으로 잡았다 —
# `bandstop_high` 반응이 `bandstop_low`의 100배 이상이었다(HANDOFF §4-f).
# 하드코어에서 킥이 구조를 나르는데 리듬 렌즈가 그걸 못 보고 있었다.
#
# **경계는 `CREST_BANDS`의 기존 경계를 그대로 쓴다.** 새 경계를 만들면 그걸 왜
# 그렇게 잡았는지가 새 자유 파라미터가 된다.
ONSET_BANDS = [("low", 30.0, 120.0), ("mid", 120.0, 2000.0),
               ("high", 2000.0, 20000.0)]


@dataclass
class Features:
    X: np.ndarray          # (n_frames, D) float32
    names: list[str]
    times: np.ndarray      # (n_frames,) 초
    sr: int
    hop: int

    def lens(self, name: str) -> np.ndarray:
        """렌즈 = 전체 벡터 위의 인덱스 집합. **부분공간이지 다른 대상이 아니다.**"""
        idx = [i for i, n in enumerate(self.names) if n.split(":")[0] in LENSES[name]]
        if not idx:
            raise ValueError(f"렌즈 {name}에 해당하는 특징이 없다")
        return np.asarray(idx, dtype=int)


# 렌즈 = 특징 접두사의 집합. `Slice01.md` §4의 4종.
LENSES: dict[str, set[str]] = {
    # `"flux"`가 여기 있었는데 매칭되는 특징이 하나도 없었다 — 계산에는 영향이
    # 없으면서 "여기 뭔가 더 있다"는 인상만 줬다. 뺐다 (HANDOFF §4-g).
    "L_rhythm":   {"superflux"},
    "L_timbre":   {"centroid", "flatness", "crest", "hpss"},
    "L_spectral": {"lowratio", "highratio", "bandratio"},
    "L_space":    {"width", "midside", "corr"},
}


# ─────────────────────────────────────────────────────────── 적재

def read_raw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """정규화 **이전**의 스테레오. 교란본을 만들 때는 여기서 받아 간다.

    `src/lens_validation.py`가 이걸 쓴다 — 교란을 건 다음에 LUFS 정규화를
    걸어야 파이프라인 순서가 실제 실행과 같아진다.
    """
    import soundfile as sf

    x, sr = sf.read(str(path), always_2d=True, dtype="float32")
    if sr != SR:
        import soxr
        x = soxr.resample(x, sr, SR, quality="HQ")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return x[:, 0], x[:, 1]


def lufs_normalize(L: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """파일 단위 LUFS 정규화. **프레임 단위는 절대 금물** ([D-17])."""
    import pyloudnorm as pyln

    x = np.stack([L, R], axis=1)
    meter = pyln.Meter(SR)
    loud = meter.integrated_loudness(x)
    if np.isfinite(loud):
        x = pyln.normalize.loudness(x, loud, TARGET_LUFS).astype(np.float32)
    return x[:, 0], x[:, 1]


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """스테레오 유지. **`L_space`가 스테레오를 요구하므로 모노로 접지 않는다.**

    파일 단위 LUFS 정규화까지 여기서 한다.
    """
    return lufs_normalize(*read_raw(path))


# ─────────────────────────────────────────────────────────── 특징

def _band_idx(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.flatnonzero((freqs >= lo) & (freqs < hi))


HPSS_CHUNK = 4096      # 프레임. 시간축 블록 크기
HPSS_HALO = 64         # 프레임. librosa 기본 하모닉 커널(31)의 반경보다 넉넉히 크다


def _chunked(S: np.ndarray, fn) -> np.ndarray:
    """프레임마다 독립인 스펙트럼 통계를 시간축 블록으로 계산한다.

    **값이 정확히 같다** — 프레임 간 의존이 없으므로 덧댐도 필요 없다. 오직
    메모리 때문이다(librosa가 float64로 올린다).
    """
    return np.concatenate([fn(S[:, a: a + HPSS_CHUNK])
                           for a in range(0, S.shape[1], HPSS_CHUNK)])


def hpss_perc_ratio(S: np.ndarray) -> np.ndarray:
    """percussive / (harmonic + percussive). **시간축을 블록으로 잘라 계산한다.**

    `librosa.decompose.hpss`를 292 s 트랙(1025 × 50366)에 그대로 걸면 내부
    임시배열이 여덟 장 가까이 잡혀 16 GB 기계에서 터진다. 실제로 터졌다.

    **값은 바뀌지 않는다.** 하모닉 필터만 시간축을 보고(기본 커널 31프레임,
    반경 15), 퍼커시브 필터는 주파수축을 본다. 블록마다 `HPSS_HALO=64`프레임씩
    덧대고 안쪽만 취하면 경계 프레임도 같은 이웃을 본다 — 잘라 붙인 티가 나는
    자리가 없다. 등가성은 `--check-hpss`로 실제 트랙에서 확인한다.
    """
    import librosa

    n = S.shape[1]
    out = np.empty(n, dtype=np.float32)
    for a in range(0, n, HPSS_CHUNK):
        b = min(n, a + HPSS_CHUNK)
        lo, hi = max(0, a - HPSS_HALO), min(n, b + HPSS_HALO)
        H, P = librosa.decompose.hpss(S[:, lo:hi])
        hsum, psum = H.sum(axis=0), P.sum(axis=0)
        out[a:b] = (psum / (hsum + psum + 1e-10))[a - lo: a - lo + (b - a)]
        del H, P
    return out


def extract(path: Path) -> Features:
    return extract_from(*load(path))


def extract_from(L: np.ndarray, R: np.ndarray) -> Features:
    """이미 적재·정규화된 스테레오에서 특징 벡터.

    **`mono = 0.5(L + R)`이라는 것이 `src/lens_validation.py`의 핵심 예측 하나를
    만든다** — mid/side 조작은 모노 합을 정확히 보존하므로 `L_space`를 뺀 세
    렌즈는 **정확히 0**을 내야 한다. 안 그러면 도구가 고장 난 것이다.
    """
    import librosa

    mono = 0.5 * (L + R)

    S_mono = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    n = S_mono.shape[1]
    eps = 1e-10
    total = S_mono.sum(axis=0) + eps

    cols: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, v: np.ndarray) -> None:
        v = np.nan_to_num(np.asarray(v, dtype=np.float32).reshape(-1))
        assert len(v) == n, f"{name}: {len(v)} != {n}"
        cols.append(v)
        names.append(name)

    # ── SuperFlux (L_rhythm). 주파수축 max-filter가 비브라토/포르타멘토를 흘린다.
    #    리미팅에도 온셋 구조는 남는다 — 그래서 에너지 계열을 뺀 자리를 이게 맡는다.
    mel = librosa.feature.melspectrogram(S=S_mono ** 2, sr=SR, n_mels=N_MELS, fmin=FMIN)
    logmel = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    sf_kw = dict(sr=SR, hop_length=HOP, lag=SUPERFLUX_LAG,
                 max_size=SUPERFLUX_MAX, detrend=True)
    sf_env = librosa.onset.onset_strength(S=logmel, **sf_kw)
    add("superflux", librosa.util.fix_length(sf_env, size=n))

    # ── 대역별 온셋 (L_rhythm). **파라미터는 위와 같은 값이고 대역만 나눈다.**
    #    바뀌는 것이 대역 분할 하나뿐이어야 전후 비교가 성립한다 (HANDOFF §4-g).
    mel_f = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=SR / 2)
    edges, labels = [0], []
    for lab, lo, hi in ONSET_BANDS:
        idx = np.flatnonzero((mel_f >= lo) & (mel_f < hi))
        assert len(idx), f"온셋 대역 {lab}에 mel 밴드가 없다"
        edges.append(int(idx[-1]) + 1)
        labels.append(lab)
    multi = librosa.onset.onset_strength_multi(S=logmel, channels=edges, **sf_kw)
    for lab, env in zip(labels, multi):
        add(f"superflux:{lab}", librosa.util.fix_length(env, size=n))
    del mel, logmel, sf_env, multi    # 긴 트랙에서 아래 HPSS와 겹치면 메모리가 모자란다

    # ── 대역 에너지 **비율** (L_spectral). 절대 레벨이 아니다 — 리미터가 못 지운다.
    lo_i = _band_idx(freqs, *BAND_LOW)
    hi_i = _band_idx(freqs, *BAND_HIGH)
    add("lowratio", S_mono[lo_i].sum(axis=0) / total)
    add("highratio", S_mono[hi_i].sum(axis=0) / total)
    for lo, hi in CREST_BANDS:
        idx = _band_idx(freqs, lo, hi)
        b = S_mono[idx]
        # `lowratio`/`highratio`와 **같은 대역이면 비율을 다시 내지 않는다.**
        # CREST_BANDS의 양 끝이 BAND_LOW·BAND_HIGH와 일치하므로, 그냥 넣으면
        # 동일한 열이 두 개가 되고 `sim_L`에서 그 두 대역만 이중 가중된다.
        if (lo, hi) not in (BAND_LOW, BAND_HIGH):
            add(f"bandratio:{int(lo)}", b.sum(axis=0) / total)
        # ── 대역별 crest (L_timbre). build(압축 상승 노이즈) vs drop(트랜지언트 지배)
        add(f"crest:{int(lo)}", b.max(axis=0) / (b.mean(axis=0) + eps))

    # ── centroid / flatness (L_timbre). riser = centroid↑ + flatness↑
    #    **시간축 블록으로 계산한다.** librosa가 내부에서 float64로 올리므로
    #    (1025 × 22627)이 177 MB가 되고, torch가 올라온 프로세스에서 실제로
    #    터졌다. 둘 다 프레임마다 독립이라 블록 처리가 **정확히 동일하다** —
    #    HPSS와 달리 덧댐도 필요 없다.
    add("centroid", _chunked(S_mono, lambda B: librosa.feature.spectral_centroid(
        S=B, sr=SR)[0]))
    add("flatness", _chunked(S_mono, lambda B: librosa.feature.spectral_flatness(S=B)[0]))

    # ── HPSS 비율 (L_timbre). breakdown 검출
    add("hpss:perc", hpss_perc_ratio(S_mono))
    del S_mono, total

    # ── 스테레오 (L_space). §4가 `L_space`를 넣은 이유가 원문 §16의 대표 질문
    #    "왜 이 구간에서 공간이 갑자기 열린다고 느껴질까"라 이 셋이 없으면 답이 없다.
    #    **여기가 추출의 최대 피크였다** — `SL`·`SR_`·`mid`·`side`·`lm`·`rm`이
    #    동시에 살아 있으면 (1025 × 50366) 배열이 여섯 장이다.
    #
    #    STFT 둘은 통짜로 두고 **파생량만** 블록으로 접는다. 청크마다 STFT를
    #    다시 뜨면 `center=True`의 경계 패딩 때문에 값이 달라진다 — 실제로
    #    midside가 0.18까지 어긋났다. 이미 계산된 배열을 자르는 것은 안전하다.
    SL = np.abs(librosa.stft(L, n_fft=N_FFT, hop_length=HOP))
    SR_ = np.abs(librosa.stft(R, n_fft=N_FFT, hop_length=HOP))
    ms, wd, cr = [], [], []
    for a in range(0, SL.shape[1], HPSS_CHUNK):
        sl, sr = SL[:, a: a + HPSS_CHUNK], SR_[:, a: a + HPSS_CHUNK]
        mid, side = 0.5 * (sl + sr), 0.5 * np.abs(sl - sr)
        ms.append(side.sum(axis=0) / (mid.sum(axis=0) + eps))
        wd.append(side.max(axis=0) / (mid.max(axis=0) + eps))
        del mid, side
        lm, rm = sl - sl.mean(axis=0), sr - sr.mean(axis=0)
        cr.append((lm * rm).sum(axis=0)
                  / (np.sqrt((lm ** 2).sum(axis=0) * (rm ** 2).sum(axis=0)) + eps))
        del lm, rm
    del SL, SR_
    for nm, v in (("midside", ms), ("width", wd), ("corr", cr)):
        add(nm, np.concatenate(v))

    X = np.stack(cols, axis=1).astype(np.float32)
    times = librosa.frames_to_time(np.arange(n), sr=SR, hop_length=HOP)
    return Features(X=X, names=names, times=times, sr=SR, hop=HOP)


# ─────────────────────────────────────────────────────────── main

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="특징 추출 자체 점검")
    ap.add_argument("--track", help="파일명 일부로 하나만")
    ap.add_argument("--check-hpss", action="store_true",
                    help="블록 HPSS가 통짜 HPSS와 같은 값을 내는지 실제 트랙에서 확인")
    args = ap.parse_args()

    paths = sorted(p for p in (ROOT / "audio" / "target").iterdir()
                   if p.suffix.lower() in {".wav", ".flac"})
    if args.track:
        paths = [p for p in paths if args.track in p.name]

    if args.check_hpss:
        import librosa
        for p in paths:
            L, R = load(p)
            S = np.abs(librosa.stft(0.5 * (L + R), n_fft=N_FFT, hop_length=HOP))
            if S.shape[1] > 30000:
                print(f"▸ {p.name}: {S.shape[1]}프레임 — 통짜가 메모리에 안 들어간다. 건너뜀")
                continue
            H, P = librosa.decompose.hpss(S)
            ref = (P.sum(axis=0) / (H.sum(axis=0) + P.sum(axis=0) + 1e-10)).astype(np.float32)
            got = hpss_perc_ratio(S)
            print(f"▸ {p.name}: 최대 |Δ| = {np.abs(ref - got).max():.3e}  "
                  f"(블록 {HPSS_CHUNK} / 덧댐 {HPSS_HALO})")
        return

    for p in paths:
        f = extract(p)
        bad = ~np.isfinite(f.X)
        print(f"\n▸ {p.name}")
        print(f"  {f.X.shape[0]} 프레임 × {f.X.shape[1]} 특징 "
              f"({f.times[-1]:.1f} s, hop {f.hop / SR * 1000:.1f} ms)")
        print(f"  비유한값 {bad.sum()}개")
        for i, nm in enumerate(f.names):
            v = f.X[:, i]
            print(f"    {nm:16} {v.min():10.4f} ~ {v.max():10.4f}   중앙 {np.median(v):9.4f}")
        for ln in LENSES:
            print(f"  렌즈 {ln:11} → 특징 {len(f.lens(ln)):2d}개")


if __name__ == "__main__":
    main()
