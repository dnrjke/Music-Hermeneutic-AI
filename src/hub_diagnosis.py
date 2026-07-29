"""D1 — hub 프레임 진단 (Slice01 §1-b, §6-V6).

causal SSM을 만들기 **전에** 프레임 간 유사도 분포가 붕괴하는지 본다. 붕괴하면
`H_w`(가설 엔트로피)가 통째로 오염되므로 프레임 표현부터 바꿔야 한다.
Aucouturier & Pachet의 실패 모드다.

## 재는 것

1. log-mel 프레임 (n_fft=2048, hop=256 → 5.8 ms)
2. 프레임별 레벨 제거          ← §3-(a). 레벨은 이 소재에서 정보가 아니다
3. 인과 마스킹된 쌍의 코사인 유사도 분포
4. hub 점수 = k-occurrence.  τ가 몇 개의 t의 상위 k 후보에 등장하는가

## 왜 dB에서 L2 정규화만으로는 레벨이 안 지워지는가

**HANDOFF §4는 "프레임별 L2 정규화"라고만 적혀 있는데, 그것만으로는 부족하다.**
진폭 2배는 log-mel 벡터에 **모든 밴드 +6 dB**, 즉 상수 벡터의 덧셈이다. L2
정규화는 곱셈 스케일을 지우지 곱셈이 아닌 덧셈 오프셋은 못 지운다. 게다가 dB를
바닥 기준으로 이동시켜 양수로 만들면 모든 프레임이 전역 상수 방향(1 벡터)으로
끌려가 **코사인 유사도가 인위적으로 1에 붙는다** — `audio/control/README.md`의
선행 지표가 전 트랙 0.94~0.99로 나온 것이 그 인공물이다.

그래서 두 정규화를 **둘 다** 돌리고 둘 다 보고한다.

| 모드 | 연산 | 뜻 |
|---|---|---|
| `centered` | 프레임 평균 뺀 뒤 L2 | dB 형상의 Pearson 상관. **레벨이 실제로 지워진다** |
| `shifted` | 바닥 이동 뒤 L2 | 선행 지표와 같은 계산. 비교용으로만 둔다 |

판정은 `centered`로 한다. `shifted`는 선행 지표와의 연속성 확인용이다.

## 대조 없이 나온 hub 수치는 해석 불가다

k-occurrence의 왜도는 프레임 수 N과 함께 커진다. 그래서 (a) 모든 트랙에서
**같은 길이 창**을 잘라 쓰고, (b) 같은 질의 집합·같은 k 위에서 **null 모형**을
몬테카를로로 같이 돌린다. null은 "각 질의가 자기 후보 집합에서 k개를 균등
무작위로 고른다"이며, 관측 집중도를 그 null 대비 배율로 읽는다.

surrogate 둘(위상 무작위화 / 블록 셔플)은 신호 쪽 대조다.
- **위상 무작위화** = 파워 스펙트럼은 같고 시간 구조만 없앤 정상 신호.
  "구조가 아예 없을 때의 hub 수치"가 여기서 나온다.
- **블록 셔플** = 국소 텍스처는 보존하고 장기 순서만 깬다. 프레임 다중집합이
  거의 보존되므로 **유사도 분포는 거의 안 바뀌고 인과 hub 점수만 바뀐다.**
  둘이 갈리는 것 자체가 이 진단의 감도 점검이다.

## ⚠ 배율 하나만으로 트랙 순위를 매기지 말 것

`--tile` 실측(2026-07-29, 음성대조 7건 기준): 같은 트랙 안에서 **창 위치만 옮겨도
배율이 최대 1.93 흔들린다.** 그중 0.44는 위상 surrogate — 정상 신호라 어느 창을
잘라도 통계가 같아야 하는데도 그만큼 나온다 — 즉 **순수 추정 오차**다. 창 위치가
실제로 만드는 몫은 많아야 1.49. (대조 6건 시점의 값은 1.31 / 0.87이었다.)

트랙 간 차이가 그보다 작으면 읽을 수 없다. 실제로 120 s 단일 창의 트랙별
순위(2.30~2.88x)가 전부 해상도 아래였다. **이 진단이 지금 뒷받침하는 진술은
"실곡 전부가 위상 surrogate와 갈린다" 하나다.**

`verdict()`가 타일 모드에서 트랙당 평균으로 접는 것도 그래서다. 창 하나짜리
극단값을 그대로 넣으면 같은 데이터가 "소재 탓"으로 뒤집힌다.

사용:
  python src/hub_diagnosis.py                    # 기본 세트 전부 (120 s 창)
  python src/hub_diagnosis.py --tile --window 60 --norm centered   # 창 위치 민감도
  python src/hub_diagnosis.py --k 50 --window 120
  python src/hub_diagnosis.py --no-surrogate     # 실곡만
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

SR = 44100
N_FFT = 2048           # 46 ms
HOP = 256              # 5.8 ms. librosa 기본 512는 180 BPM 1/32음표에 경계선
N_MELS = 128
FMIN = 20.0
FMAX = None            # 기본은 제한 없음. 세트에 살아있는 대역이 좁은 트랙이
                       # 섞이면 --fmax로 맞춘다 (check_provenance가 값을 알려준다)
TOP_DB = 80.0

WINDOW_S = 120.0       # 모든 트랙 공통. 길이가 다르면 긴 쪽이 구조적으로 더 뭉쳐 보인다
MIN_LAG_S = 1.0        # τ < t − m. 미래 마스킹 + 자기 근방 배제
TOP_K = 50
ELIG_MULT = 4          # 후보가 k의 이 배수보다 적은 질의는 뺀다 (콜드 스타트 배제)
NULL_REPS = 5
STRIDE = 1             # 프레임 격자 솎기. §"창 겹침" 참조
SILENCE_DB = 10.0      # 프레임 피크가 트랙 최대 대비 −70 dB 미만이면 무효 프레임

BLOCK_S = 2.0          # 셔플 블록. **검출된 마디가 아니라 고정 길이다** (§7-4)
FADE_S = 0.005         # 블록 경계 클릭 방지

CHUNK = 1024           # 질의 청크. (CHUNK × N) float32 한 장이 GPU에 올라간다
HIST_BINS = 200

# 기본 세트 — HANDOFF §4. 여기 없는 파일은 이유가 있어서 빠졌다.
#   Glassworks·Orphee : 손실 소스 (9.0 / 12.0 kHz 위가 죽은 밴드)
#   月亮代表我的心·Alola : 점유율·유사도 둘 다 대상에 가까워 아무것도 못 가름
DEFAULT_SET = [
    ("audio/target/09.Swift Swing (2024 ReMaster).wav", "대상", "최악의 경우 (점유율 91.8%)"),
    ("audio/target/03.Grievous Lady.wav", "대상", "점유율 78.0%"),
    ("audio/target/07.Viyella’s Nightmare.wav", "대상", "점유율 72.4%"),
    ("audio/target/01.cry of viyella (2024 ReMaster).wav", "대상", "점유율 61.9%"),
    ("audio/control/Mozart KV550 - I. Molto allegro.flac", "음성대조", "오케스트라 7.5분"),
    ("audio/control/Mozart KV550 - III. Menuetto.flac", "음성대조", "오케스트라 3.7분"),
    ("audio/control/Bach WTC - Martins (LP side1).flac", "음성대조", "솔로 피아노 23분 (LP)"),
    ("audio/control/Salve Regina - Wagner Chorale (LP side1).flac", "음성대조",
     "무반주 합창 23분 (LP)"),
    ("audio/control/01 String Quartet No 7 in F Major, Op 59-1 'Rasumovsky' - I Allegro.flac",
     "음성대조", "현악4중주 I 10.6분"),
    ("audio/control/03 String Quartet No 7 in F Major, Op 59-1 - III Adagio molto e mesto.flac",
     "음성대조", "현악4중주 III 12.3분"),
    ("audio/control/Percussion Ensemble - Antheil Chavez LoPresti (LP side1).flac",
     "음성대조", "타악 앙상블 21분 (LP) — 아래쪽 앵커"),
    ("audio/control/2-11. Swift Swing.wav", "마스터링델타", "같은 연주의 원본 마스터"),
]
# 현악 4중주는 4악장 중 둘만 쓴다. 같은 연주·같은 홀·같은 마이크라 네 악장이
# 독립 대조가 아니다 — 넷을 다 넣으면 대조 범위가 한 녹음에 끌려간다.
# 성격이 가장 먼 둘(Allegro / Adagio)을 고르고 나머지는 파일로만 둔다.
# surrogate를 뽑을 원본. 대상 둘 다에서 뽑는다 — 하나면 그 트랙 특성인지 모른다
SURROGATE_FROM = [
    "audio/target/09.Swift Swing (2024 ReMaster).wav",
    "audio/target/01.cry of viyella (2024 ReMaster).wav",
]


# ─────────────────────────────────────────────────────────── 신호

def load_window(path: Path, window_s: float, start_s: float | None = None) -> np.ndarray:
    """window_s 초를 모노로 잘라 온다. `start_s`가 없으면 가운데.

    가운데를 쓰는 이유: Mozart(447 s)처럼 긴 트랙에서 앞을 자르면 인트로만 보게
    되고, 대상(123.6 s)에서는 어차피 거의 전곡이다. 오디오 파일 자체를 더 자르지
    않고 여기서 창을 잡는다.
    """
    info = sf.info(str(path))
    if info.samplerate != SR:
        raise ValueError(f"{path.name}: {info.samplerate} Hz. D1 세트는 44.1 kHz만 받는다")
    n_win = int(round(window_s * SR))
    if info.frames < n_win:
        raise ValueError(f"{path.name}: {info.frames/SR:.1f} s < 창 {window_s} s")
    start = ((info.frames - n_win) // 2 if start_s is None
             else max(0, min(info.frames - n_win, int(round(start_s * SR)))))
    x, _ = sf.read(str(path), start=start, frames=n_win, always_2d=True, dtype="float32")
    return x.mean(axis=1)


def tiles(path: Path, window_s: float) -> list[float]:
    """창을 겹치지 않게 깔았을 때의 시작 시각들.

    **창 위치 민감도를 재려고 있다.** 기본 실행은 트랙당 창 하나라 hub 배율에
    오차 막대가 없다 — 두 트랙의 배율 차이가 실제 차이인지 창을 어디 잡았는지의
    문제인지 구분할 수단이 없었다. 트랙 안에서 창을 옮겨 가며 재면 **트랙 내
    변동폭**이 나오고, 그게 트랙 간 차이를 읽을 눈금이 된다.
    """
    dur = sf.info(str(path)).frames / SR
    n = max(1, int(dur // window_s))
    # 남는 꼬리를 양쪽에 고르게 나눠 준다 (인트로·아웃트로 한쪽만 보지 않도록)
    pad = (dur - n * window_s) / 2
    return [pad + i * window_s for i in range(n)]


def phase_randomize(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """파워 스펙트럼을 보존하고 위상만 무작위화 (Theiler surrogate).

    결과는 원곡과 같은 장기 스펙트럼을 가진 **정상(stationary) 신호**다. 시간
    구조가 통째로 없으므로 "구조가 없을 때 이 파이프라인이 내는 hub 수치"의
    기준선이 된다. 대상이 여기에 붙으면 프레임 표현이 시간 구조를 못 담고 있다는
    뜻이다.
    """
    n = len(y)
    Y = np.fft.rfft(y)
    ph = rng.uniform(-np.pi, np.pi, size=Y.shape)
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(Y) * np.exp(1j * ph), n=n).astype(np.float32)


def block_shuffle(y: np.ndarray, rng: np.random.Generator,
                  block_s: float = BLOCK_S) -> np.ndarray:
    """고정 길이 블록을 섞는다. 국소 텍스처 보존, 장기 순서 파괴.

    **검출된 마디가 아니다.** 다운비트 추정에 쓸 `beat_this`는 비인과이고(§7-4)
    D1은 인과 마스킹을 재는 진단이라, 여기서 비인과 도구를 끌어들이지 않는다.
    고정 2 s는 이 소재의 템포대에서 1~2마디에 해당하는 근사다.

    블록 경계에 5 ms 페이드를 건다. 자르기 아티팩트가 온셋으로 읽히는 것을 줄인다
    — V1에서 raw waveform 절단을 금지하는 것과 같은 이유이며, 여기서도 완전히
    없애지는 못한다. surrogate 해석에 이 한계를 감안할 것.
    """
    L = int(round(block_s * SR))
    n_blocks = len(y) // L
    blocks = y[: n_blocks * L].reshape(n_blocks, L).copy()

    f = int(round(FADE_S * SR))
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    blocks[:, :f] *= ramp
    blocks[:, -f:] *= ramp[::-1]

    out = blocks[rng.permutation(n_blocks)].reshape(-1)
    tail = len(y) - len(out)
    return np.concatenate([out, y[len(y) - tail:]]) if tail else out


# ─────────────────────────────────────────────────────────── 특징

def logmel(y: np.ndarray, fmax: float | None = FMAX) -> np.ndarray:
    """(n_frames, n_mels) dB. 바닥 기준으로 이동해 0 이상."""
    import librosa

    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
        fmin=FMIN, fmax=fmax, power=2.0, center=True,
    )
    # ref=np.max / top_db는 트랙 전역 상수다. 인과적이지 않지만 트랙 단위
    # 스케일링이라 프레임 간 상대 구조에는 영향이 없다 — 진단 목적에 한한다.
    D = librosa.power_to_db(S, ref=np.max, top_db=TOP_DB)   # [−80, 0]
    return (D + TOP_DB).T.astype(np.float32)                # (n, mels), ≥ 0


def normalize(D: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """정규화 + 유효 프레임 마스크. 반환 벡터는 행마다 L2 = 1 (무효 프레임은 0).

    `centered` : 프레임 평균을 빼고 L2. 덧셈 오프셋(=레벨)이 실제로 지워진다
    `shifted`  : 바닥 이동 상태 그대로 L2. 선행 지표와 같은 계산
    """
    valid = D.max(axis=1) >= SILENCE_DB          # 전 밴드가 바닥인 프레임 제외
    X = D - D.mean(axis=1, keepdims=True) if mode == "centered" else D.copy()
    norm = np.linalg.norm(X, axis=1)
    valid &= norm > 1e-6
    X[~valid] = 0.0
    X[valid] /= norm[valid, None]
    return X, valid


# ─────────────────────────────────────────────────────────── 계산

def _backend():
    try:
        import torch
        if torch.cuda.is_available():
            return torch, torch.device("cuda")
    except Exception:
        pass
    return None, None


def similarity_and_hubs(X: np.ndarray, valid: np.ndarray, k: int, lag: int,
                        sim_lo: float, seed: int) -> dict:
    """인과 마스킹 하의 유사도 히스토그램 + 관측/null k-occurrence.

    셋을 한 번의 청크 순회에서 같이 낸다. **null이 관측과 같은 루프·같은 마스크를
    지나는 것이 요점이다** — 질의 집합도 후보 집합도 완전히 동일해야 두 카운트를
    직접 나눌 수 있다.

    null은 유사도 자리에 균등 난수를 넣고 똑같이 top-k를 뽑는 것으로 만든다.
    난수의 top-k = 후보 집합에서 **비복원 균등 추출** k개이므로 근사가 아니라
    정확하다. 후보 집합 크기가 작은 질의에서도 편향이 없다.

    마스킹된 자리는 히스토그램 범위 밖의 센티널로 채워 세 통계에서 동시에 빠진다.
    """
    import torch

    n = len(X)
    valid_idx = np.flatnonzero(valid)
    # n_elig[i] = i − lag 이하의 유효 프레임 수 = 질의 i의 후보 집합 크기
    n_elig = np.searchsorted(valid_idx, np.arange(n) - lag, side="right")
    qidx = np.flatnonzero(valid & (n_elig >= ELIG_MULT * k))
    if len(qidx) == 0:
        raise ValueError("질의 프레임이 없다 — 창이 너무 짧거나 min-lag가 크다")

    _, dev = _backend()
    dev = dev or torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(seed)

    Xt = torch.from_numpy(X).to(dev)
    valid_t = torch.from_numpy(valid).to(dev)
    cols = torch.arange(n, device=dev)[None, :]
    hist = torch.zeros(HIST_BINS, dtype=torch.float64, device=dev)
    counts = torch.zeros(n, dtype=torch.int64, device=dev)
    nulls = torch.zeros(NULL_REPS, n, dtype=torch.int64, device=dev)
    sent = torch.tensor(-9.0, device=dev)
    spans, blobs = [], []

    for a in range(0, len(qidx), CHUNK):
        q = torch.from_numpy(qidx[a: a + CHUNK]).to(dev)
        allow = (cols <= q[:, None] - lag) & valid_t[None, :]

        S = torch.where(allow, Xt[q] @ Xt.T, sent)         # (B, n)
        hist += torch.histc(S, bins=HIST_BINS, min=sim_lo, max=1.0).double()
        idx = S.topk(k, dim=1).indices
        counts += torch.bincount(idx.reshape(-1), minlength=n)
        # 상위 k가 과거의 한 덩어리인가, 여러 곳에서 왔는가.
        # n_fft=2048 / hop=256은 87.5% 겹침이라 이웃 프레임이 거의 중복이다.
        # 상위 k가 매번 한 순간의 연속 프레임이면 hub 점수는 국소 텍스처만 재는
        # 것이고, 장기 구조에 대해서는 아무 말도 하지 않는다. 그 여부를 직접 잰다.
        srt, _ = idx.sort(dim=1)
        spans.append((srt[:, -1] - srt[:, 0]).float())
        blobs.append(1 + ((srt[:, 1:] - srt[:, :-1]) > lag).sum(dim=1))
        del S, idx, srt

        for r in range(NULL_REPS):
            R = torch.where(allow, torch.rand(len(q), n, device=dev, generator=gen), sent)
            nulls[r] += torch.bincount(R.topk(k, dim=1).indices.reshape(-1), minlength=n)
            del R

    out = {
        "hist": hist.cpu().numpy(),
        "counts": counts.cpu().numpy(),
        "nulls": [c for c in nulls.cpu().numpy()],
        "qidx": qidx,
        "valid_idx": valid_idx,
        "span_frames": float(torch.cat(spans).median()),
        "blobs": float(torch.cat(blobs).float().median()),
    }
    del Xt, allow, spans, blobs
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def concentration(c: np.ndarray) -> dict:
    """상위 점유율 / Gini / 왜도. c는 후보 풀에 대한 k-occurrence."""
    from scipy.stats import skew

    tot = float(c.sum())
    d = np.sort(c)[::-1].astype(np.float64)
    n = len(d)
    a = np.sort(c).astype(np.float64)
    i = np.arange(1, n + 1)
    return {
        "top1pct_share": float(d[: max(1, n // 100)].sum() / tot),
        "top5pct_share": float(d[: max(1, n // 20)].sum() / tot),
        "gini": float(2 * (i * a).sum() / (n * a.sum()) - (n + 1) / n),
        "skew": float(skew(c.astype(np.float64))),
        "max": int(c.max()),
        "mean": float(c.mean()),
    }


def analyze(name: str, role: str, note: str, y: np.ndarray, mode: str,
            k: int, min_lag_s: float, stride: int, seed: int,
            fmax: float | None = FMAX) -> dict:
    sim_lo = -1.0 if mode == "centered" else 0.0
    D = logmel(y, fmax)[::stride]
    lag = max(1, int(round(min_lag_s * SR / (HOP * stride))))
    X, valid = normalize(D, mode)
    r = similarity_and_hubs(X, valid, k, lag, sim_lo, seed)

    qidx, valid_idx, n = r["qidx"], r["valid_idx"], len(X)
    # 후보 풀 = 질의가 최소 한 번은 볼 수 있었던 유효 프레임
    pool = valid_idx[valid_idx <= qidx.max() - lag]

    obs = concentration(r["counts"][pool])
    nulls = r["nulls"]
    nul = {key: float(np.mean([concentration(c[pool])[key] for c in nulls]))
           for key in ("top1pct_share", "top5pct_share", "gini", "skew")}

    edges = np.linspace(sim_lo, 1.0, HIST_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    h = r["hist"] / r["hist"].sum()
    cdf = np.cumsum(h)

    def q(p: float) -> float:
        return float(centers[np.searchsorted(cdf, p)])

    # Lorenz 곡선 (플롯용). 프레임 순위 비율 → 누적 k-occurrence 점유율
    def lorenz(c: np.ndarray) -> np.ndarray:
        d = np.sort(c[pool])[::-1].astype(np.float64)
        return np.cumsum(d) / d.sum()

    return {
        "name": name,
        "role": role,
        "note": note,
        "norm": mode,
        "stride": stride,
        "lag_frames": int(lag),
        "n_frames": int(n),
        "n_valid": int(valid.sum()),
        "n_queries": int(len(qidx)),
        "n_pool": int(len(pool)),
        "sim_median": q(0.5),
        "sim_p90": q(0.90),
        "sim_p99": q(0.99),
        "sim_mean": float((centers * h).sum()),
        "topk_span_s": r["span_frames"] * HOP * stride / SR,
        "topk_blobs": r["blobs"],
        "hub": obs,
        "null": nul,
        "hub_ratio_top1pct": obs["top1pct_share"] / nul["top1pct_share"],
        "_hist": (centers, h),
        "_lorenz": (lorenz(r["counts"]), np.mean([lorenz(c) for c in nulls], axis=0)),
    }


# ─────────────────────────────────────────────────────────── 보고

# 판정 기준 — **절대 임계를 쓰지 않는다.**
#
# 배율(관측 상위1% / null 상위1%)의 절대값에는 의미 있는 눈금이 없다. 인과
# 마스킹만으로도 null이 이미 4% 근처까지 올라가고, 그 값은 창 길이·k·hop에 따라
# 움직인다. 그래서 세트 안에 실제로 들어 있는 두 기준점에만 붙여 읽는다.
#
#   위쪽 기준 = 위상 무작위화 surrogate.  시간 구조가 아예 없을 때의 배율
#   아래쪽 기준 = 음성 대조 중 최저 배율.  실제 음악이 낼 수 있는 다양성
#
# 대상이 위쪽에 붙으면 프레임 표현이 시간 구조를 못 담고 있는 것이고, 아래쪽
# 기준과 붙어 있으면 소재 탓을 할 근거가 없다.
#
# ⚠ `대상 뭉침`은 **모든** 음성 대조보다 위일 때만 성립한다. 최선 대조 하나만
# 넘겨서 판정하면, 대상과 같은 값을 내는 다른 대조가 세트에 있어도 "소재 탓"이
# 나온다 — 실제로 첫 실행에서 Mozart-I가 대상과 동률이었다.
NEAR_SURROGATE = 0.90   # surrogate 배율의 이 비율 이상이면 '구조 없음과 구별 안 됨'
ABOVE_CONTROL = 1.25    # 최고 음성 대조 배율의 이 배 이상이면 '대상이 유의하게 더 뭉침'


def _ratio(r: dict) -> float:
    return r["hub_ratio_top1pct"]


def print_table(rows: list[dict], mode: str, suffix: str = "") -> None:
    sur = [_ratio(r) for r in rows if r["role"].startswith("surrogate/위상")]
    ref = float(np.mean(sur)) if sur else None
    why = ("프레임 평균 제거 후 L2 — 레벨이 실제로 지워진다" if mode == "centered"
           else "바닥 이동 후 L2 — 선행 지표와 동일, 비교용")

    print(f"\n{'═' * 112}")
    print(f"  정규화: {mode}{suffix}   ({why})")
    print("═" * 112)
    print(f"{'트랙':<38} {'역할':<14} {'유사도중앙':>10} {'상위1%':>7} {'null':>6} "
          f"{'배율':>7} {'구조여유':>9} {'top-k범위':>10} {'덩어리':>7}")
    print("─" * 112)
    for r in rows:
        # 구조 여유: 1.0 = hub 쏠림이 null 수준, 0.0 = 위상 surrogate와 동일
        m = (f"{1 - (_ratio(r) - 1) / (ref - 1):>8.2f}"
             if ref and ref > 1 else "       —")
        print(f"{r['name'][:37]:<38} {r['role']:<14} {r['sim_median']:>10.4f} "
              f"{r['hub']['top1pct_share']:>6.1%} {r['null']['top1pct_share']:>5.1%} "
              f"{_ratio(r):>6.2f}x {m:>9} {r['topk_span_s']:>9.1f}s {r['topk_blobs']:>7.0f}")
    print("─" * 112)
    if ref:
        print(f"  구조 여유 = 1 − (배율−1)/(위상surrogate배율−1).  "
              f"위상 surrogate 기준 배율 {ref:.2f}x")
    print("  top-k 범위 = 상위 k가 걸친 과거 시간(중앙값).  덩어리 = 그것이 몇 군데에서 왔나(중앙값).")


def _group_tiles(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["name"].split(" [")[0], []).append(r)
    return out


def print_tile_summary(rows: list[dict], mode: str, window_s: float) -> None:
    """트랙 안에서 창을 옮겼을 때 hub 배율이 얼마나 흔들리는가.

    트랙 내 변동폭이 트랙 간 차이보다 크면, 기본 실행의 트랙 간 순위는 창을
    어디 잡았는지의 문제지 트랙의 성질이 아니다. 그걸 판정하려고 낸 표다.
    """
    g = _group_tiles(rows)
    sur = [r["hub_ratio_top1pct"] for r in rows if r["role"].startswith("surrogate/위상")]
    print(f"\n{'═' * 100}")
    print(f"  창 위치 민감도 — {mode} · 창 {window_s:.0f} s, 겹치지 않게 타일링")
    print("═" * 100)
    print(f"{'트랙':<38} {'역할':<14} {'창':>3} {'배율 평균':>10} {'최소~최대':>16} {'폭':>7}")
    print("─" * 100)
    for name, rs in g.items():
        v = [r["hub_ratio_top1pct"] for r in rs]
        print(f"{name[:37]:<38} {rs[0]['role']:<14} {len(v):>3} "
              f"{np.mean(v):>9.2f}x {min(v):>7.2f}~{max(v):<7.2f} {max(v) - min(v):>6.2f}")
    print("─" * 100)
    if sur:
        print(f"  위상 surrogate 기준 배율 {np.mean(sur):.2f}x")
    def spread_of(role_pred) -> float:
        w = [max(v) - min(v) for rs in g.values() if role_pred(rs[0]["role"])
             and len(rs) > 1 for v in [[r["hub_ratio_top1pct"] for r in rs]]]
        return max(w) if w else 0.0

    real = spread_of(lambda r: not r.startswith("surrogate"))
    noise = spread_of(lambda r: r.startswith("surrogate/위상"))
    tg = [r["hub_ratio_top1pct"] for rs in g.values() if rs[0]["role"] == "대상" for r in rs]
    ct = [r["hub_ratio_top1pct"] for rs in g.values() if rs[0]["role"] == "음성대조" for r in rs]

    print(f"\n  실곡 트랙 내 최대 변동폭        {real:.2f}")
    print(f"  위상 surrogate 변동폭 (= 추정 오차 바닥)  {noise:.2f}"
          "   ← 정상 신호라 창을 옮겨도 통계가 같아야 한다")
    if noise:
        print(f"  → 창 위치가 실제로 만드는 몫은 많아야 {max(0.0, real - noise):.2f}. "
              f"나머지 {min(real, noise):.2f}는 창이 짧아 생긴 잡음이다")
    if tg and ct:
        print(f"  대상 {min(tg):.2f}~{max(tg):.2f}x · 음성대조 {min(ct):.2f}~{max(ct):.2f}x "
              f"— 두 범위가 {'겹친다' if min(tg) <= max(ct) and min(ct) <= max(tg) else '갈린다'}")


def verdict(rows: list[dict], tiled: bool = False) -> str:
    """§4 판정표. 대상이 뭉치는가 / 음성 대조가 뭉치는가.

    타일 모드에서는 **트랙당 평균으로 접고 나서** 판정한다. 창 하나짜리 극단값을
    그대로 쓰면 안 된다 — 창 위치 민감도 실측에서 트랙 내 변동폭이 1.31, 추정
    오차 바닥만 해도 0.44였다. 판정 임계가 걸린 차이(1.25배 ≈ 0.6)보다 크다.
    """
    if tiled:
        rows = [{"name": n, "role": rs[0]["role"],
                 "hub_ratio_top1pct": float(np.mean([r["hub_ratio_top1pct"] for r in rs]))}
                for n, rs in _group_tiles(rows).items()]
    tg = [r for r in rows if r["role"] == "대상"]
    ct = [r for r in rows if r["role"] == "음성대조"]
    sur = [_ratio(r) for r in rows if r["role"].startswith("surrogate/위상")]
    if not tg or not ct:
        return "판정 불가 — 대상 또는 음성 대조가 세트에 없다"
    if not sur:
        return "판정 불가 — 위상 무작위화 surrogate 없이는 배율에 눈금이 없다"

    ref = float(np.mean(sur))
    best_ct = min(_ratio(r) for r in ct)      # 가장 안 뭉치는 대조 = 코드의 분해능
    worst_ct = max(_ratio(r) for r in ct)     # 가장 뭉치는 대조 = 대상이 넘어야 할 선
    t_max = max(_ratio(r) for r in tg)
    t_hit = t_max >= NEAR_SURROGATE * ref or t_max >= ABOVE_CONTROL * worst_ct
    c_hit = best_ct >= NEAR_SURROGATE * ref

    detail = (f"(대상 최대 {t_max:.2f}x · 음성대조 {best_ct:.2f}~{worst_ct:.2f}x · "
              f"위상 surrogate {ref:.2f}x)")
    if t_hit and not c_hit:
        return f"소재 탓 — 프레임 표현을 바꾼다 (MERT 후향 윈도우 등, Slice01 §11) {detail}"
    if t_hit and c_hit:
        return f"코드 탓 — 특징·유사도 계산부터 다시 {detail}"
    if not t_hit and not c_hit:
        return f"통과 — 예측기 구현으로 진행 (Slice01 §4) {detail}"
    return f"이상 — 대조만 뭉쳤다. 세트 구성이나 코드를 의심할 것 {detail}"


def plot(rows: list[dict], dest: Path, mode: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for cand in ("Malgun Gothic", "Yu Gothic", "MS Gothic", "DejaVu Sans"):
        if any(f.name == cand for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    # 역할별 개수를 먼저 센다. 투명도를 고정 폭에 나눠 담기 위해서다 — 트랙마다
    # 일정량씩 빼면 같은 역할이 6개를 넘는 순간 alpha가 음수가 되어 죽는다
    # (음성대조 7건에서 실제로 그랬다: 1.0 - 0.18*6 = -0.08).
    n_role: dict[str, int] = {}
    for r in rows:
        n_role[r["role"]] = n_role.get(r["role"], 0) + 1

    seen: dict[str, int] = {}
    style = {
        "대상": dict(color="tab:red", lw=1.9, ls="-"),
        "음성대조": dict(color="tab:green", lw=1.9, ls="-"),
        "마스터링델타": dict(color="tab:orange", lw=1.5, ls="-"),
        "surrogate/위상": dict(color="tab:gray", lw=1.4, ls="--"),
        "surrogate/블록": dict(color="tab:blue", lw=1.4, ls=":"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))

    for r in rows:
        st = dict(style.get(r["role"], dict(color="black", lw=1.2, ls="-")))
        # 같은 역할이 여럿이면 투명도로 가른다. 색은 역할을 뜻하게 둔다
        i = seen[r["role"]] = seen.get(r["role"], -1) + 1
        n = n_role[r["role"]]
        st["alpha"] = 1.0 - 0.55 * (i / (n - 1)) if n > 1 else 1.0
        lab = f"{r['name'][:34]}  [{r['role']}]"

        c, h = r["_hist"]
        axes[0].plot(c, h, label=lab, **st)

        obs, nul = r["_lorenz"]
        x = np.arange(1, len(obs) + 1) / len(obs)
        axes[1].plot(x, obs, **st)
        axes[2].plot(x, obs / nul, **st)

    axes[0].set_title("인과 마스킹된 쌍의 코사인 유사도 분포\n1에 몰리면 붕괴", fontsize=10)
    axes[0].set_xlabel("cosine similarity")
    # 질량이 없는 왼쪽을 잘라낸다. 안 자르면 centered에서 곡선이 오른쪽 끝에 뭉친다
    lo = min(float(c[np.searchsorted(np.cumsum(h), 0.001)]) for c, h in
             (r["_hist"] for r in rows))
    axes[0].set_xlim(lo, 1.0)
    axes[0].set_ylabel("밀도")
    axes[0].legend(fontsize=6.4, loc="upper left")

    axes[1].set_title("Lorenz — 상위 프레임이 k-occurrence를 얼마나 먹는가\n"
                      "왼쪽 위로 붙을수록 hub 지배", fontsize=10)
    axes[1].set_xlabel("프레임 순위 비율 (내림차순)")
    axes[1].set_ylabel("누적 점유율")
    axes[1].set_xscale("log")
    axes[1].set_xlim(1e-4, 1)

    axes[2].axhline(1.0, color="black", lw=0.9, ls="-", alpha=0.5)
    axes[2].set_title("null 대비 배율 (같은 질의·같은 k, 균등 무작위)\n"
                      "1.0 = 구조 없음", fontsize=10)
    axes[2].set_xlabel("프레임 순위 비율 (내림차순)")
    axes[2].set_ylabel("관측 / null")
    axes[2].set_xscale("log")
    axes[2].set_xlim(1e-4, 1)

    # 로그 눈금을 mathtext(10^-4)로 두면 한글 폰트에 U+2212 글리프가 없어 깨진다.
    # 어차피 "상위 몇 %"로 읽는 축이라 백분율로 직접 적는다.
    for ax in axes[1:]:
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
        ax.set_xticklabels(["0.01%", "0.1%", "1%", "10%", "100%"])
    for ax in axes:
        ax.grid(alpha=0.25)
    r0 = rows[0]
    fig.suptitle(
        f"D1 hub 프레임 진단 — {mode} · 전 트랙 공통 창 · "
        f"프레임 {r0['n_frames']}개(간격 {HOP * r0['stride'] / SR * 1000:.0f} ms) · "
        f"min-lag {r0['lag_frames']}프레임 · k={TOP_K}", fontsize=11)
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)


def plot_tiles(rows: list[dict], dest: Path, mode: str) -> None:
    """트랙마다 창별 hub 배율을 점으로, 트랙 내 범위를 선으로.

    11개 밀도 곡선을 겹쳐 그리는 기본 플롯은 타일 모드에서 못 읽는다. 여기서
    보고 싶은 건 분포 모양이 아니라 **트랙 내 흔들림 대 트랙 간 차이**다.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for cand in ("Malgun Gothic", "Yu Gothic", "MS Gothic", "DejaVu Sans"):
        if any(f.name == cand for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    color = {"대상": "tab:red", "음성대조": "tab:green", "마스터링델타": "tab:orange",
             "surrogate/위상": "tab:gray", "surrogate/블록": "tab:blue"}
    g = _group_tiles(rows)
    fig, ax = plt.subplots(figsize=(11, 0.46 * len(g) + 2.4))

    for y, (name, rs) in enumerate(reversed(list(g.items()))):
        v = [r["hub_ratio_top1pct"] for r in rs]
        c = color.get(rs[0]["role"], "black")
        ax.plot([min(v), max(v)], [y, y], color=c, lw=2.4, alpha=0.35,
                solid_capstyle="round")
        ax.plot(v, [y] * len(v), "o", color=c, ms=5.5, alpha=0.9)
        ax.plot(np.mean(v), y, "|", color=c, ms=17, mew=2.2)

    ax.set_yticks(range(len(g)))
    ax.set_yticklabels([f"{n[:32]}  [{rs[0]['role']}]"
                        for n, rs in reversed(list(g.items()))], fontsize=8.5)
    ax.set_xlabel("hub 배율 (관측 상위1% / null 상위1%)")
    ax.set_title(f"창 위치 민감도 — {mode}\n"
                 "점 = 창 하나, 선 = 트랙 내 범위, 세로막대 = 평균.  "
                 "트랙 내 범위가 트랙 간 간격보다 넓으면 순위는 창 위치의 산물이다",
                 fontsize=10)
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)


# ─────────────────────────────────────────────────────────── 진입점

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)

    ap = argparse.ArgumentParser(description="D1 — hub 프레임 진단")
    ap.add_argument("tracks", nargs="*", help="비우면 HANDOFF §4 기본 세트")
    ap.add_argument("--window", type=float, default=WINDOW_S)
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--min-lag", type=float, default=MIN_LAG_S)
    ap.add_argument("--norm", choices=["centered", "shifted", "both"], default="both")
    ap.add_argument("--stride", type=int, nargs="+", default=[STRIDE],
                    help="프레임 격자 솎기. n_fft=2048/hop=256은 87.5%% 겹침이라 "
                         "이웃 프레임이 거의 중복이다. 여러 값을 주면 전부 돈다")
    ap.add_argument("--fmax", type=float, default=FMAX,
                    help="mel 상한(Hz). 트랙마다 살아있는 대역이 다르면 맞춘다 — "
                         "죽은 밴드는 모든 프레임에 같은 성분으로 들어가 유사도를 올린다")
    ap.add_argument("--tile", action="store_true",
                    help="트랙마다 창을 겹치지 않게 깔아 전부 잰다. 창 위치 민감도 = 오차 막대")
    ap.add_argument("--no-surrogate", action="store_true")
    ap.add_argument("--seed", type=int, default=20260728)
    ap.add_argument("--force", action="store_true",
                    help="주석 없는 대상 트랙 차단을 우회")
    args = ap.parse_args()

    modes = ["centered", "shifted"] if args.norm == "both" else [args.norm]

    if args.tracks:
        entries = [(Path(t), "대상", "직접 지정") for t in args.tracks]
        surrogate_from = []
    else:
        entries = [(ROOT / p, role, note) for p, role, note in DEFAULT_SET]
        surrogate_from = [] if args.no_surrogate else [ROOT / p for p in SURROGATE_FROM]

    # 사전 등록 보호 (§8). 주석 없는 대상 트랙은 재지 않는다. hub 점수는 프레임
    # 단위 시계열이라 사건 위치가 읽힐 수 있고, 그 뒤에 쓴 주석은 관찰이 아니라
    # 확인이 된다. 규율보다 잠금이 낫다.
    anns, why = ann_mod.registered(ROOT / "Docs" / "annotations")
    for w in why:
        print(f"[사전등록 미완] {w}", file=sys.stderr)

    target_dir = (ROOT / "audio" / "target").resolve()
    blocked = [p for p, *_ in entries
               if p.resolve().parent == target_dir and p.name not in anns]
    if blocked and not args.force:
        for p in blocked:
            print(f"[차단] 사전 등록 안 된 대상 트랙: {p.name}", file=sys.stderr)
        print("        주석을 완성하고 **커밋한 뒤에** 측정한다. 정말 필요하면 --force.",
              file=sys.stderr)
        entries = [e for e in entries if e[0] not in blocked]
        surrogate_from = [p for p in surrogate_from if p not in blocked]
        if not entries:
            return

    # 신호를 먼저 다 만든다. surrogate는 대상의 **창 잘린 모노 신호**에서 뽑으므로
    # 길이가 구성상 일치한다.
    rng = np.random.default_rng(args.seed)
    signals: list[tuple[str, str, str, np.ndarray]] = []
    for p, role, note in entries:
        if args.tile:
            starts = tiles(p, args.window)
            print(f"▸ 적재 {p.name}  — 창 {len(starts)}개")
            for i, s in enumerate(starts):
                signals.append((f"{p.stem[:26]} [{i+1}/{len(starts)}]", role,
                                f"{note} · 창 {s:.0f}–{s + args.window:.0f}s",
                                load_window(p, args.window, s)))
            continue
        print(f"▸ 적재 {p.name}")
        signals.append((p.stem, role, note, load_window(p, args.window)))
    for p in surrogate_from:
        tag = p.stem[:22]
        print(f"▸ surrogate 생성 ← {p.name}")
        if args.tile:
            # **원곡 전체를 surrogate로 만든 뒤 같은 타일링으로 자른다.**
            # 위상 무작위화 결과는 정상 신호라 어느 창을 잘라도 통계가 같다 —
            # 그런데도 창마다 배율이 다르게 나오면 그 폭이 **순수 추정 오차**다.
            # 실곡의 창 간 변동에서 이걸 빼야 "창 위치 효과"가 남는다.
            full, _ = sf.read(str(p), always_2d=True, dtype="float32")
            full = full.mean(axis=1)
            starts = tiles(p, args.window)
            n_win = int(round(args.window * SR))
            for label, role, note, sig in (
                (f"{tag} · 위상무작위화", "surrogate/위상",
                 "파워 스펙트럼 보존, 시간 구조 파괴", phase_randomize(full, rng)),
                (f"{tag} · 블록셔플 {BLOCK_S:g}s", "surrogate/블록",
                 "국소 텍스처 보존, 장기 순서 파괴", block_shuffle(full, rng)),
            ):
                for i, s in enumerate(starts):
                    a = int(round(s * SR))
                    signals.append((f"{label} [{i+1}/{len(starts)}]", role, note,
                                    sig[a: a + n_win]))
            continue
        y = load_window(p, args.window)
        signals.append((f"{tag} · 위상무작위화", "surrogate/위상",
                        "파워 스펙트럼 보존, 시간 구조 파괴", phase_randomize(y, rng)))
        signals.append((f"{tag} · 블록셔플 {BLOCK_S:g}s", "surrogate/블록",
                        "국소 텍스처 보존, 장기 순서 파괴", block_shuffle(y, rng)))

    report: dict[str, list[dict]] = {}
    verdicts: dict[str, str] = {}
    for stride in args.stride:
        for mode in modes:
            key = f"{mode}/stride{stride}"
            rows = []
            for name, role, note, y in signals:
                print(f"  [{key}] {name}", flush=True)
                rows.append(analyze(name, role, note, y, mode, args.k,
                                    args.min_lag, stride, args.seed, args.fmax))
            if args.tile:
                print_tile_summary(rows, mode, args.window)
            else:
                print_table(rows, mode, f"  ·  stride {stride} "
                            f"(프레임 간격 {HOP * stride / SR * 1000:.1f} ms)")
            verdicts[key] = verdict(rows, tiled=args.tile)
            if mode == "centered":
                print(f"\n  → §4 판정: {verdicts[key]}")
            suffix = f"_tile{args.window:.0f}" if args.tile else ""
            dest = OUT / f"hub_diagnosis_{mode}_s{stride}{suffix}.png"
            (plot_tiles if args.tile else plot)(rows, dest, key)
            print(f"  플롯: {dest.relative_to(ROOT)}")
            report[key] = rows

    payload = {
        "params": {
            "window_s": args.window, "sr": SR, "n_fft": N_FFT, "hop": HOP,
            "n_mels": N_MELS, "fmin": FMIN, "fmax": args.fmax, "top_db": TOP_DB,
            "min_lag_s": args.min_lag, "k": args.k, "stride": args.stride,
            "eligible_mult": ELIG_MULT, "null_reps": NULL_REPS,
            "block_s": BLOCK_S, "seed": args.seed,
            "near_surrogate": NEAR_SURROGATE, "above_control": ABOVE_CONTROL,
        },
        "verdict": verdicts,
        "tiled": args.tile,
        "results": {m: [{k: v for k, v in r.items() if not k.startswith("_")}
                        for r in rows] for m, rows in report.items()},
    }
    # 타일 실행은 **파일명을 따로 쓴다.** 기본 실행(120 s 단일 창)과 타일 실행은
    # 다른 질문에 답하는 다른 산출물인데, 둘 다 hub_diagnosis.json에 쓰면 나중에
    # 돌린 쪽이 앞의 것을 조용히 지운다 — 2026-07-29에 실제로 그렇게 날렸고
    # 기본 실행을 다시 돌려야 했다. 플롯은 이미 이렇게 갈라져 있었다(_tile60).
    name = (f"hub_diagnosis_tile{args.window:g}.json" if args.tile
            else "hub_diagnosis.json")
    (OUT / name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n기록: out/{name}")


if __name__ == "__main__":
    main()
