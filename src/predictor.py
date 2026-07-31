"""§4 — causal kernel-mixture 예측기. **이 프로젝트가 직접 만드는 것은 여기뿐이다.**

```
컨텍스트    c_t = [x_{t-K+1..t}]
가설 가중치  w_τ(t) ∝ exp( sim_L(c_t, c_τ) / T ),   τ ≤ t - m
예측분포     p(x_{t+1}|h_t) = Σ_τ w_τ(t) · N(x_{t+1}; x_{τ+1}, σ²I)

S(t)   = -log p(x_{t+1}|h_t)                  놀람
H_w(t) = -Σ_τ w_τ log w_τ                     유예
H_x(t) ≈ 혼합분포 엔트로피 (근사 + 해석적 상하한)
B(t)   = KL( w(t+1) ‖ w(t) )                  해석 갱신  ← (d) 주 트리거
```

두 곡선을 별개 메커니즘으로 내면 비교가 불가능하고 엔트로피에 스케일이 없다.
**하나의 확률 모델에서 뽑는다.**

## 철학적 약속이 걸린 한 줄 — `τ ≤ t - m`

미래 마스킹 + 자기 근방 배제. 이 프로젝트는 "인과적 청취"라는 주장 하나로
서 있으므로 이 줄이 무너지면 나머지가 다 무의미하다. 그래서 여기 걸리는 것을
전부 적어 둔다.

| | 인과적인가 | 근거 |
|---|---|---|
| 후보 마스킹 `τ ≤ t−m` | **예** | 아래 `_allow` |
| 혼합 성분 `x_{τ+1}` | **예** | `m ≥ 1`이므로 `τ+1 ≤ t`. 이미 들은 것이다 |
| 표준화 통계 `σ_t` | **예** | `[0, 블록시작)`의 자료만. 아래 §"러닝 표준화" |
| `T`·`σ` 보정 | **아니다 (트랙 상수 둘)** | 같은 트랙 held-out log-loss로 정한다([M-21]) |
| 특징 자체 | **아니다 (스칼라 게인)** | 파일 단위 LUFS · mel `ref=np.max` |
| 비트 이상 스케일의 격자 | **아니다** | `beat_this`. [R-09] 선언 아래, 범위는 산출물에 전파([M-27]) |

**`T`·`σ`가 트랙 전체를 보고 정해진다는 것은 감출 수 없는 비인과다.** 다만
값이 스칼라 둘이고 held-out 손실로만 정해지며([D-21] — 출력을 보고 고르지
않는다) 산출물에 `noncausal_span_s["calibration"] = "whole_file (스칼라 2개)"`로
적힌다. 온라인 보정으로 바꾸는 것은 슬라이스 2다.

## 러닝 표준화 — 왜 트랙 전체 z-score를 안 쓰는가

특징 17종은 스케일이 제각각이다(`centroid` ~10³, 비율 ~10⁻¹). 표준화 없이
거리를 재면 `centroid` 하나가 전 렌즈를 지배한다. 그런데 트랙 전체의 평균·
표준편차를 쓰면 **미래를 본다.**

그래서 `[0, 블록시작)`까지의 통계만 쓴다. 블록마다 갱신되므로 엄밀히
인과적이다. 거리 `Σ(a_d − b_d)²/s_d²`에서 위치는 소거되므로 거리에 실제로
쓰이는 것은 척도 `s_d`뿐이고, 위치(중앙값)는 주변분포 기준선을 낼 때만 쓴다.

**척도는 표준편차가 아니라 MAD다.** 표준편차로 갔다가 첫 실행에서 깨졌다 —
곡 앞머리 열 몇 단위로 추정한 `σ_d`가 어떤 특징에서 거의 0이 되고, 그러면
그 뒤 모든 거리가 폭발해 `w`가 하드 argmax가 된다. `crest:8000`처럼 꼬리가
긴 특징에서 특히 그렇다. 그래서:

```
s_d = max( 1.4826 · MAD_d ,  SCALE_FLOOR_REL · |중앙값_d| ,  아주 작은 값 )
```

상대 하한이 요점이다 — **절대 하한만 두면 "값이 작은 특징"과 "변동이 없는
특징"을 구별하지 못한다.**

## 꼬리 자르기 — 왜 `Z_CLIP`이 필요한가

MAD로 재도 이 특징들은 꼬리가 길다. `crest:120`은 중앙 대비 20 로버스트편차
까지 튀고, 마디 스케일에서 `‖z‖²`의 중앙이 15인데 최댓값이 644다. 그리고
러닝 통계는 곡 앞머리 열몇 단위로 추정되므로 앞이 조용한 트랙에서 특히 심하다.

그대로 두면 **가우시안 혼합이 이상치 몇 개에 지배당하고, 보정이 σ를 최대로
밀어 올려 예측기를 균일 가중으로 만든다.** 첫 실행에서 실제로 그랬다 — 다섯
렌즈 중 둘이 `T` 격자 끝에 붙었고 `H_w/천장`이 0.95였다. 그 상태의 `B`는
0에 가깝고 surrogate 바닥과 구별되지 않는다.

그래서 표준화 좌표를 `±Z_CLIP`으로 자른다. **"6 로버스트편차 너머는 전부
똑같이 멀다"**는 선언이고, 인과성에는 영향이 없다(현재 통계만 쓴다).

## 렌즈는 검색 메트릭이지 예측 대상이 아니다 ([R-06])

`w_τ`는 **렌즈 부분공간**의 컨텍스트 거리로 정하고, 예측 분포는 **전체 17차원
벡터** 위에서 낸다. 렌즈마다 예측 대상을 바꾸면 `S(t)`가 렌즈 간 비교 불가가
되어 발산 지도가 사과와 오렌지를 비교하게 된다.

그래서 이 파일에서 `E2`(타깃 거리, 전체 벡터)는 렌즈 루프 **밖**에서 한 번
계산되고, `D2`(컨텍스트 거리, 부분공간)만 렌즈마다 다시 계산된다. 코드 구조가
그 규율이다.

`L_all`은 렌즈가 아니라 **참조**다. 전체 벡터로 검색했을 때의 log-loss를 알아야
"각 렌즈가 기준선을 이기는가"(`Slice01.md` §10)를 판정할 수 있다. 발산 지도에는
넣지 않는다 — 사후에 렌즈를 늘리는 것은 [D-13]이 막는다.

## ⚠ `B(t)`는 공통 지지집합에서 잰다 — 안 그러면 무한대다

`w(t)`의 후보는 `τ ≤ t−m`, `w(t+1)`은 `τ ≤ t+1−m`이다. 후보가 정확히 하나
늘어난다. 그 새 후보에서 `w(t)`가 0이므로 `KL(w(t+1)‖w(t))`는 **정의상
무한대**다. 그래서:

- `B` = 공통 지지집합(= `w(t)`의 후보)에서 `w(t+1)`을 재정규화한 뒤의 KL
- `new_mass` = 새로 자격을 얻은 후보 하나가 가져간 질량. **따로 보고한다**

둘을 합쳐 하나의 수로 만들지 않는다. 앞은 "이미 알던 과거들 사이에서 해석을
바꿨다"이고 뒤는 "방금 지나간 것이 후보가 됐다"라 뜻이 다르다.

## 실행 순서를 지킬 것 — [D-18]

```
1. 보정 (T·σ)         held-out log-loss. 손으로 고르지 말 것
2. 천장·바닥          B·H_w를 **읽기 전에**
3. 그다음에 관측값
```

`--skip-reference`로 2번을 건너뛸 수 있게 해 두었으나 **기본값이 아니다.**
이번 프로젝트에서 2번을 안 해서 지표 하나를 통째로 버린 적이 있고([L-17]),
했더니 null이 항등원인 것을 잡은 적이 있다([L-19]).

### 그리고 실제로 2번이 곧바로 값을 했다 — surrogate는 `B`의 **바닥이 아니다**

단위 순서를 깬 surrogate를 `B`의 바닥으로 쓸 작정이었는데, 첫 실행에서
**surrogate의 `B`가 관측보다 컸다**(마디 스케일 `L_spectral`: 관측 중앙 0.021
vs surrogate 0.229).

돌아보면 당연하다. 순서를 깨면 이웃 단위가 서로 무관해지므로 가설 분포가 매
단위 뒤집힌다 — `B`가 커진다. 실곡에서는 이웃이 이어지므로 가설이 유지된다.
즉 이 surrogate가 주는 것은 **"연속성이 없을 때의 `B` 수준"**이고, 읽어야 할
방향은 `관측 < surrogate`다.

그래서 이름을 `B_floor`에서 `B_surrogate`로 바꿨다. **바닥이라고 불렀으면
부호를 거꾸로 읽었을 것이다.**

사용:
  python src/predictor.py                        # 대상 4곡 × 5스케일 × 5렌즈
  python src/predictor.py --track 07 --scale bar
  python src/predictor.py --no-frame             # 프레임 스케일 빼고 (빠르다)
  python src/predictor.py --skip-reference       # [D-18] 위반. 이유가 있을 때만
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# torch가 CUDA 할당자를 세우기 **전에** 걸어야 한다. 프레임 스케일에서 (질의블록, n)
# 행렬을 계속 만들고 버리므로 조각화가 실제로 OOM을 냈다
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np    # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod    # noqa: E402
import features as feat_mod     # noqa: E402
import multirate as mr          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CURVES = OUT / "predictor"

K_CONTEXT = 4          # 지연 좌표 임베딩 길이 (단위). `Slice01.md` §4 파라미터 표의 K
TOP_K = 50             # `Slice01.md` §5-1b. D1과 같은 k
MIN_CAND = 6           # 이보다 후보가 적으면 콜드 스타트 — 결함이 아니라 정당한 null
MIN_QUERIES = 5        # 이보다 질의가 적으면 스케일 자체를 못 돌린다
QBLOCK = 384           # 질의 블록. 표준화 통계 갱신 단위이기도 하다
N_CAL = 400            # 보정에 쓰는 질의 수 상한. 나머지가 보고 집합이다
SCALE_FLOOR_REL = 0.05  # 러닝 척도의 상대 하한. 아래 §"러닝 표준화" 참조
Z_CLIP = 6.0           # 표준화 좌표 절단. 아래 §"꼬리 자르기" 참조
DEGENERATE_MULT = 0.5  # [M-41] 퇴화 단위 = 단위 중앙의 이 배수 미만. §5-d 자격 1

# 보정 격자는 **무차원 배수**다 ([M-21] [D-21]).
#
# 처음에는 `T ∈ [0.05, 8]`처럼 절대값 격자를 썼고, 그게 틀렸다. 첫 실행에서
# 다섯 렌즈가 전부 격자 끝(T=8)에 붙었다 — 거리 규모가 격자 범위보다 훨씬 컸기
# 때문이고, 그 상태의 `w`는 하드 argmax라 `B`가 "분포가 얼마나 바뀌었나"가
# 아니라 "최빈값이 바뀌었나"를 재고 있었다.
#
# 그래서 격자를 **관측된 거리 중앙값의 배수**로 바꿨다. 거리 규모는 지표의
# 성질이지 우리가 고르는 값이 아니므로 이건 [D-21]이 막는 사후 선택이 아니다 —
# 고르는 것은 여전히 배수이고, 그 배수는 출력을 보기 전에 고정돼 있다.
T_MULT = [0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 3.0, 6.0]
S_MULT = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0]

LENS_ORDER = ["L_rhythm", "L_timbre", "L_spectral", "L_space"]
REFERENCE_LENS = "L_all"        # 렌즈가 아니라 참조. 발산 지도에 넣지 않는다
DESIGNATED_LENS = "L_spectral"  # [R-07]. 산문은 이 렌즈에서만 낸다

LOG2PI = float(np.log(2 * np.pi))


# ─────────────────────────────────────────────────────────── 준비

def lens_index(names: list[str], lens: str) -> np.ndarray:
    """렌즈 이름 → 특징 인덱스 집합.

    `L_all`은 전체(렌즈가 아니라 참조), `L_all-L_timbre`처럼 쓰면 **그 렌즈의
    특징만 뺀 전체**다 — leave-one-group-out ablation용이고 `src/lens_diagnosis.py`가
    쓴다. **여기서 만든 부분공간을 렌즈 집합에 넣지 않는다** ([D-13]).
    """
    if lens == REFERENCE_LENS:
        return np.arange(len(names), dtype=int)
    if lens.startswith(REFERENCE_LENS + "-"):
        drop = set(lens_index(names, lens.split("-", 1)[1]).tolist())
        return np.asarray([i for i in range(len(names)) if i not in drop], dtype=int)
    pref = feat_mod.LENSES[lens]
    return np.asarray([i for i, n in enumerate(names) if n.split(":")[0] in pref], dtype=int)


def _context(X: np.ndarray, k: int) -> np.ndarray:
    """(n, k*D). `c_t = [x_{t-k+1}, …, x_t]`. 앞쪽 k−1개는 무효다."""
    n, d = X.shape
    C = np.zeros((n, k * d), dtype=np.float32)
    for j in range(k):
        C[j:, (k - 1 - j) * d: (k - j) * d] = X[: n - j]
    return C


@dataclass
class Setup:
    """한 (트랙, 스케일)에서 예측기가 도는 데 필요한 전부."""

    series: "mr.ScaleSeries"
    queries: np.ndarray      # 유효 질의 단위 인덱스
    cal: np.ndarray          # 보정 집합 (queries의 부분집합)
    report: np.ndarray       # 보고 집합 = queries − cal
    n_elig: np.ndarray       # (n,) 각 t의 후보 수
    n_cold: int
    # ── §5-d 인용 자격. 기본값 None/`m_units`면 §4와 같은 거동이다
    cand_mask: np.ndarray | None = None   # (n,) True인 τ만 후보로 쓴다
    lag: int = 0                          # 최소 지연. `τ ≤ t − lag`


def degenerate_units(series: "mr.ScaleSeries") -> np.ndarray:
    """[M-41] 퇴화 단위 — 길이가 단위 중앙의 **절반 미만**인 단위.

    임계가 격자 자신에 상대적이라 자유 파라미터가 아니다. 프레임 스케일은
    단위가 균일하므로 항상 전부 False다.
    """
    dur = np.diff(series.edges)
    return dur < DEGENERATE_MULT * float(np.median(dur))


def setup(series: "mr.ScaleSeries", k: int = K_CONTEXT,
          cand_mask: np.ndarray | None = None,
          lag: int | None = None) -> Setup | None:
    """질의 자격 판정 + 보정/보고 분할.

    콜드 스타트는 **결함이 아니라 기능**이다(`Slice01.md` §4). 히스토리가 빈
    곡 시작부에는 "어느 과거를 잇는가"에 답이 없다 — 정당한 null로 보고하고
    통계에서 뺀다. 명시적으로 처리하지 않으면 초반에 허위 확신이 나온다.

    `cand_mask`·`lag`은 §5-d 인용 자격이다. **기본값은 원래 거동이다** —
    §4 발표 수치를 재현할 수 있어야 하므로 마스크는 옵트인이다.
    """
    n = series.n
    m = series.m_units if lag is None else int(lag)
    t = np.arange(n)
    # 후보 τ의 조건: 컨텍스트가 있고(τ ≥ k−1), 타깃 x_{τ+1}이 존재하고, τ ≤ t−m
    base = np.zeros(n, dtype=bool)
    base[k - 1: max(k - 1, n - 1)] = True
    if cand_mask is not None:
        base &= np.asarray(cand_mask, dtype=bool)
    cs = np.cumsum(base)
    j = t - m
    n_elig = np.where(j >= 0, cs[np.clip(j, 0, n - 1)], 0)
    ok = (t >= k - 1) & (t + 1 <= n - 1) & (n_elig >= MIN_CAND)
    q = np.flatnonzero(ok)
    if len(q) < MIN_QUERIES:
        return None
    step = max(1, len(q) // N_CAL)
    cal = q[::step][:N_CAL]
    report = np.setdiff1d(q, cal)
    return Setup(series=series, queries=q, cal=cal, report=report,
                 n_elig=n_elig, n_cold=int((~ok).sum()),
                 cand_mask=(None if cand_mask is None
                            else np.asarray(cand_mask, dtype=bool)),
                 lag=m)


# ─────────────────────────────────────────────────────────── 블록 순회

def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _qblock(n: int) -> int:
    """`(질의블록, n)` 행렬이 대략 일정 크기가 되게 잡는다.

    표준화 통계 갱신 주기이기도 하므로 너무 크면 인과성이 거칠어지고, 너무
    작으면 커널 실행 횟수가 늘어 느려진다.
    """
    return int(np.clip(2.0e7 // max(n, 1), 32, QBLOCK))


class Engine:
    """블록 단위로 `D2`(렌즈별 컨텍스트 거리)와 `E2`(전체 벡터 타깃 거리)를 낸다.

    표준화 `σ`는 블록 시작 시점까지의 자료로만 추정한다. `D2`·`E2` 둘 다 그
    `σ`로 나눈 좌표에서 재므로 두 거리가 같은 눈금 위에 있다.
    """

    def __init__(self, st: Setup, lenses: list[str], k: int = K_CONTEXT,
                 dims: "dict[str, np.ndarray] | None" = None):
        """`dims`가 있으면 **그 렌즈의 특징 인덱스를 명시로 받는다.**

        `lens_index()`는 접두사로만 매칭하므로 `bandratio:120` 같은 개별 차원이나
        임의의 차원 집합을 렌즈로 쓸 수 없다. §7-a(자생 렌즈)가 그것을 필요로
        한다. **`features.LENSES`를 건드리지 않는다** — 거기 넣으면 정본 렌즈
        집합이 오염되고 [D-13]에 걸린다.
        """
        import torch

        self.st, self.k, self.lenses = st, k, lenses
        s = st.series
        self.dev = _device()
        self.n, self.D = s.X.shape
        self.m = st.lag or s.m_units
        # §5-d 자격 1. `allow()`에서 AND로 걸린다
        self.cmask = (None if st.cand_mask is None else
                      torch.from_numpy(st.cand_mask).to(self.dev))
        self.Xr = torch.from_numpy(np.ascontiguousarray(s.X)).to(self.dev)
        self.Cr = torch.from_numpy(_context(s.X, k)).to(self.dev)
        gi = (lambda ln: np.asarray(dims[ln], dtype=int)) if dims else              (lambda ln: lens_index(s.names, ln))
        self.lidx = {
            ln: torch.from_numpy(
                np.concatenate([gi(ln) + j * self.D for j in range(k)])
            ).to(self.dev)
            for ln in lenses
        }
        self.ldim = {ln: len(gi(ln)) for ln in lenses}
        self.cols = torch.arange(self.n, device=self.dev)

    def stats_at(self, t0: int):
        """`[0, t0)`의 (중앙값, 로버스트 척도). 인과적이다.

        척도는 MAD. 표준편차로 하면 앞머리 몇 단위에서 0에 붙어 뒤가 폭발한다 —
        위 docstring §"러닝 표준화" 참조.
        """
        import torch

        pre = self.Xr[:max(t0, 2)]
        med = pre.median(dim=0).values
        mad = (pre - med).abs().median(dim=0).values * 1.4826
        floor = SCALE_FLOOR_REL * med.abs().clamp(min=1e-12)
        return med, torch.maximum(mad, floor).clamp(min=1e-9)

    def allow(self, q):
        """`τ ≤ t−m` + 컨텍스트 있음 + 타깃 있음. **철학적 약속이 이 한 줄이다.**

        §5-d가 여기에 자격 둘을 더 얹는다 — 둘 다 **후보 층**이다.
        봉우리를 사후에 거르면 퇴화 후보가 부풀린 `B` 값이 그대로 남는다.

        - `cmask`: 퇴화 단위 제외 ([M-41])
        - `m = max(m_units, K)`: `τ > t−K` 제외 (§5-b 결함 ③ 컨텍스트 누설)
        """
        c = self.cols[None, :]
        a = ((c <= q[:, None] - self.m) & (c >= self.k - 1)
             & (c + 1 <= self.n - 1))
        return a if self.cmask is None else (a & self.cmask[None, :])

    def block(self, qnp: np.ndarray, t0: int):
        """한 블록. 반환 `(q, allow, E2, d2_of, Bs, scale)`.

        **`d2_of`는 렌즈별 거리를 그때그때 만드는 함수다. 딕셔너리가 아니다** —
        프레임 스케일(50366단위)에서 `(질의블록, n)` 행렬 하나가 74 MB라,
        렌즈 다섯을 동시에 들면 그것만 370 MB다. 실제로 거기서 CUDA가 터졌다.
        호출자가 렌즈 하나씩 받아 쓰고 버린다.
        """
        import torch

        med, sc = self.stats_at(t0)
        q = torch.from_numpy(qnp).to(self.dev)
        allow = self.allow(q)

        # 표준화 + 꼬리 자르기. 자르지 않으면 이상치 몇 개가 혼합을 지배한다
        Bs = torch.clamp((self.Xr - med) / sc, -Z_CLIP, Z_CLIP)
        tgt_q = Bs[q + 1]                                    # (B, D)
        # 열 τ는 **후보 τ의 다음 단위** x_{τ+1}이다. τ = n−1은 `allow`가 이미 뺀다
        Tc = torch.cat([Bs[1:], Bs[:1]])
        E2 = (tgt_q.pow(2).sum(1)[:, None] + Tc.pow(2).sum(1)[None, :]
              - 2 * tgt_q @ Tc.T)
        E2.clamp_(min=0.0)
        del Tc, tgt_q

        medK, scK = med.repeat(self.k), sc.repeat(self.k)
        # 전 차원 표준화 컨텍스트. **렌즈와 무관하게 전체를 들고 있는다** —
        # `anchor`(§4-h)가 "그 렌즈의 검색 결과, 어느 차원이 가까웠나"를 묻기
        # 때문이다. 검색에 안 쓰인 차원의 답도 알아야 한다
        Cs = torch.clamp((self.Cr - medK) / scK, -Z_CLIP, Z_CLIP)   # (n, k·D)

        def d2_of(ln: str):
            idx = self.lidx[ln]
            A = Cs[:, idx]                                   # (n, k|L|)
            d = (A[q].pow(2).sum(1)[:, None] + A.pow(2).sum(1)[None, :]
                 - 2 * A[q] @ A.T)
            del A
            return d.clamp_(min=0.0).div_(self.k * self.ldim[ln])

        return q, allow, E2, d2_of, Bs, sc, Cs


# ─────────────────────────────────────────────────────────── 보정 ([M-21])

def calibrate(eng: Engine) -> dict:
    """held-out 온라인 log-loss 최소화로 `T`·`σ`를 정한다. 손으로 고르지 않는다.

    격자 전체의 손실을 함께 돌려준다 — **최적점이 격자 끝에 붙으면 값이 아니라
    격자가 틀린 것**이므로 그 사실이 보이게 남긴다.

    기준선 **셋**을 같이 낸다. 셋째가 진짜다.

    | 기준선 | 무엇 | 무엇을 가리나 |
    |---|---|---|
    | `marginal` | 러닝 주변 가우시안 | 아무것도 안 배운 예측기 |
    | `persistence` | 바로 앞 단위를 그대로 | 관성 |
    | **`uniform`** | **같은 혼합인데 `w`가 균일** | **렌즈가 하는 일이 있는가** |

    **앞의 둘을 이기는 것은 증거가 아니다.** `T → ∞`면 이 모형은 과거 타깃 전체
    위의 KDE가 되는데, 꼬리가 긴 자료에서 KDE는 가우시안 주변분포를 아주 쉽게
    이긴다. 즉 "주변분포를 이겼다"는 커널 혼합을 썼다는 말이지 **`sim_L`이 뭔가
    골라냈다는 말이 아니다.**

    `uniform`은 성분도 σ도 같고 `w`만 균일하다. 그래서 `uniform`과의 차이가
    **정확히 렌즈가 기여한 몫**이다. `Slice01.md` §10이 자생 렌즈에 건 조건
    ("각 렌즈는 자기 메트릭 아래 held-out log-loss에서 베이스라인을 이겨야
    한다")의 베이스라인은 이것이어야 한다 — 손 렌즈에도 그대로 적용한다.
    """
    import torch

    st = eng.st
    D = eng.D
    qb = _qblock(eng.n)
    blocks = [st.cal[a: a + qb] for a in range(0, len(st.cal), qb)]

    # ── 1단: 거리 규모를 잰다. 격자는 이 값의 배수다 (위 T_MULT 주석)
    d2_ref = {ln: [] for ln in eng.lenses}
    e2_ref: list[float] = []
    for qnp in blocks:
        _, allow, E2, d2_of, _, _, _ = eng.block(qnp, int(qnp[0]))
        e2_ref.append(float(E2[allow].median()))
        del E2
        for ln in eng.lenses:
            d2 = d2_of(ln)
            d2_ref[ln].append(float(d2[allow].median()))
            del d2
        del allow
    e2_med = max(float(np.median(e2_ref)), 1e-6)
    T_of = {ln: [c * max(float(np.median(d2_ref[ln])), 1e-6) for c in T_MULT]
            for ln in eng.lenses}
    S_of = [float(np.sqrt(c * e2_med / D)) for c in S_MULT]
    Sg = torch.tensor(S_of, device=eng.dev)[:, None]

    # ── 2단: (T, σ) 격자 위의 held-out 온라인 log-loss
    acc = {ln: torch.zeros(len(T_MULT), len(S_MULT), device=eng.dev, dtype=torch.float64)
           for ln in eng.lenses}
    base_marg = 0.0
    base_pers = torch.zeros(len(S_MULT), device=eng.dev, dtype=torch.float64)
    base_unif = torch.zeros(len(S_MULT), device=eng.dev, dtype=torch.float64)
    n_seen, jac = 0, 0.0

    for qnp in blocks:
        q, allow, E2, d2_of, Bs, sc, _ = eng.block(qnp, int(qnp[0]))
        neg = torch.finfo(E2.dtype).min / 4
        jac += float(torch.log(sc).sum()) * len(qnp)
        n_seen += len(qnp)

        tgt = Bs[q + 1]
        base_marg += float((0.5 * tgt.pow(2).sum(1) + 0.5 * D * LOG2PI).sum())
        d_pers = (tgt - Bs[q]).pow(2).sum(1)          # persistence = 직전 단위
        base_pers += ((d_pers[None, :] / (2 * Sg ** 2)
                       + 0.5 * D * (LOG2PI + 2 * torch.log(Sg))).sum(1)).double()
        # 균일 가중 혼합 = `T → ∞`. 성분도 σ도 같고 렌즈만 안 쓴다
        logu = torch.where(allow, torch.zeros_like(E2), torch.full_like(E2, neg))
        Zu = torch.logsumexp(logu, dim=1)
        for j, sg in enumerate(S_of):
            llu = torch.logsumexp(
                torch.where(allow, logu - E2 / (2 * sg ** 2),
                            torch.full_like(logu, neg)), dim=1)
            base_unif[j] += (-(llu - Zu)
                             + 0.5 * D * (LOG2PI + 2 * np.log(sg))).sum().double()
        del logu, Zu

        for ln in eng.lenses:
            d2 = d2_of(ln)
            for i, T in enumerate(T_of[ln]):
                logw = torch.where(allow, -d2 / T, torch.full_like(d2, neg))
                Z = torch.logsumexp(logw, dim=1)
                for j, sg in enumerate(S_of):
                    ll = torch.logsumexp(
                        torch.where(allow, logw - E2 / (2 * sg ** 2),
                                    torch.full_like(logw, neg)), dim=1)
                    acc[ln][i, j] += (-(ll - Z)
                                      + 0.5 * D * (LOG2PI + 2 * np.log(sg))).sum().double()
                del logw, Z
            del d2
        del allow, E2, Bs

    jac /= max(n_seen, 1)
    out = {"n_cal": n_seen, "jacobian_mean": jac,
           "d2_median": {ln: float(np.median(d2_ref[ln])) for ln in eng.lenses},
           "e2_median": e2_med,
           "baseline_marginal": base_marg / max(n_seen, 1) + jac,
           "baseline_persistence": float(base_pers.min()) / max(n_seen, 1) + jac,
           "baseline_persistence_sigma": S_of[int(base_pers.argmin())],
           "baseline_uniform": float(base_unif.min()) / max(n_seen, 1) + jac,
           "baseline_uniform_sigma": S_of[int(base_unif.argmin())],
           "T_mult": T_MULT, "sigma_mult": S_MULT, "lens": {}}
    for ln in eng.lenses:
        M = (acc[ln] / max(n_seen, 1)).cpu().numpy() + jac
        i, j = np.unravel_index(np.nanargmin(M), M.shape)
        out["lens"][ln] = {
            "T": T_of[ln][i], "sigma": S_of[j],
            "T_mult": T_MULT[i], "sigma_mult": S_MULT[j],
            "logloss_cal": float(M[i, j]),
            "on_grid_edge": bool(i in (0, len(T_MULT) - 1) or j in (0, len(S_MULT) - 1)),
            "grid": M.tolist(),
        }
    return out


# ─────────────────────────────────────────────────────────── 본 계산

def _mixture_entropy(logw_k, mu_k, sigma: float, D: int):
    """상위 k만으로 낸 혼합분포 엔트로피 근사 (expected-likelihood / ELK).

        H_x ≈ −Σ_i w_i log Σ_j w_j N(μ_i; μ_j, 2σ²I)

    `H_x` 계산 방식은 `Slice01.md` §11이 미결로 남긴 자리다(mixture 근사 vs MC).
    여기서는 **상위 k 위의 ELK 근사**를 쓰고, 해석적 상하한을 같이 실어 어디쯤
    앉았는지 보이게 한다. MC로 바꾸려면 이 함수만 갈면 된다.

      하한  D/2·log(2πeσ²)              (성분 하나짜리와 같음)
      상한  H_w + D/2·log(2πeσ²)        (성분이 완전히 안 겹칠 때)
    """
    import torch

    w = logw_k.exp()
    d2 = (mu_k.pow(2).sum(-1)[:, :, None] + mu_k.pow(2).sum(-1)[:, None, :]
          - 2 * torch.bmm(mu_k, mu_k.transpose(1, 2))).clamp_(min=0.0)
    logN = -d2 / (4 * sigma ** 2) - 0.5 * D * (LOG2PI + np.log(2 * sigma ** 2))
    return -(w * torch.logsumexp(logw_k[:, None, :] + logN, dim=2)).sum(1)


def run(eng: Engine, params: dict[str, dict], keep_topk: bool = True) -> dict:
    """전 질의에 대해 곡선 4종 + 상위 k `(τ, w_τ)`.

    상위 k 보존은 선택이 아니다(`Slice01.md` §5-1b) — `S`·`H_w`는 `w_τ`를
    **요약해 버린** 값이라 복원되지 않는데, [M-24](스케일 선택 채점)와
    [R-18](청크·유형 하류 판독) 둘 다 `w_τ`가 **어디를** 가리켰는지를 요구한다.
    지금 한 줄, 나중엔 전 트랙 재실행이다.
    """
    import torch

    st = eng.st
    n, D = eng.n, eng.D
    qall = st.queries
    res = {ln: {kk: np.full(len(qall), np.nan, dtype=np.float32)
                for kk in ("S", "H_w", "H_w_norm", "H_x", "H_x_lo", "H_x_hi", "B",
                           "new_mass", "B_ceiling", "B_mode_collapse", "H_w_ceiling")}
           for ln in eng.lenses}
    kk = min(TOP_K, n)
    topk = {ln: {"idx": np.full((len(qall), kk), -1, dtype=np.int32),
                 "w": np.zeros((len(qall), kk), dtype=np.float32)}
            for ln in eng.lenses} if keep_topk else {}
    # §4-h 차원별 증거 분해. (질의, D) 두 장 — 프레임 스케일에서 4 MB씩이다
    ev = {ln: {"retrieval_proximity": np.full((len(qall), D), np.nan, dtype=np.float32),
               "predicted": np.full((len(qall), D), np.nan, dtype=np.float32)}
          for ln in eng.lenses}
    prev = {ln: None for ln in eng.lenses}     # (마지막 질의 인덱스, 전체 w 행)

    qb = _qblock(n)
    pos = 0
    for a in range(0, len(qall), qb):
        qnp = qall[a: a + qb]
        q, allow, E2, d2_of, Bs, sc, Cs = eng.block(qnp, int(qnp[0]))
        neg = torch.finfo(E2.dtype).min / 4
        jac = float(torch.log(sc).sum())
        nel = allow.sum(1).double()
        # §4-h 분해가 쓰는 것 — 블록마다 한 번만 만든다
        Tc = torch.cat([Bs[1:], Bs[:1]])          # 열 τ = x̃_{τ+1}
        Tc2, Cs2 = Tc.pow(2), Cs.pow(2)
        tgt = Bs[q + 1]
        Cq = Cs[q]

        for ln in eng.lenses:
            T, sg = params[ln]["T"], params[ln]["sigma"]
            d2 = d2_of(ln)
            logw = torch.where(allow, -d2 / T, torch.full_like(d2, neg))
            del d2
            logw = logw - torch.logsumexp(logw, dim=1, keepdim=True)
            w = logw.exp()

            S = -(torch.logsumexp(
                torch.where(allow, logw - E2 / (2 * sg ** 2),
                            torch.full_like(logw, neg)), dim=1)
                - 0.5 * D * (LOG2PI + 2 * np.log(sg))) + jac
            Hw = -(w * torch.where(allow, logw, torch.zeros_like(logw))).sum(1)

            kb = max(1, min(kk, int(nel.min().item()) if nel.numel() else kk))
            tw, ti = w.topk(kb, dim=1)
            twn = tw / tw.sum(1, keepdim=True).clamp(min=1e-30)
            mu = Bs[ti + 1]                                   # (B, kb, D)
            Hx = _mixture_entropy(twn.clamp(min=1e-30).log(), mu, sg, D) + jac
            lo = 0.5 * D * (LOG2PI + 1 + 2 * np.log(sg)) + jac

            sl = slice(pos, pos + len(qnp))
            r = res[ln]
            r["S"][sl] = S.float().cpu().numpy()
            r["H_w"][sl] = Hw.float().cpu().numpy()
            r["H_x"][sl] = Hx.float().cpu().numpy()
            r["H_x_lo"][sl] = lo
            r["H_x_hi"][sl] = (Hw + lo).float().cpu().numpy()
            # ── [D-18] 천장·바닥을 관측과 같은 자리에서 낸다
            #    H_w  : 천장 log(후보 수), 바닥 0. 정규화값도 같이 낸다 —
            #           H_w/천장이 0에 붙으면 혼합이 붕괴한 것이고 그때 B는
            #           "분포가 바뀌었나"가 아니라 "최빈값이 바뀌었나"를 잰다
            #    B    : 점질량 갱신이 낼 수 있는 최댓값 −log(min w)가 상한,
            #           최빈값으로 붕괴할 때의 −log(max w)가 아래쪽 참조점.
            #           **KL은 위로 안 막혀 있어서 형식적 상한은 무의미하다**
            ceil = nel.log()
            r["H_w_ceiling"][sl] = ceil.float().cpu().numpy()
            r["H_w_norm"][sl] = (Hw / ceil.clamp(min=1e-9)).float().cpu().numpy()
            lw_ok = torch.where(allow, logw, torch.full_like(logw, float("inf")))
            r["B_ceiling"][sl] = (-lw_ok.min(dim=1).values).float().cpu().numpy()
            r["B_mode_collapse"][sl] = (-logw.max(dim=1).values).float().cpu().numpy()
            if keep_topk:
                topk[ln]["idx"][sl, :kb] = ti.cpu().numpy().astype(np.int32)
                topk[ln]["w"][sl, :kb] = tw.float().cpu().numpy()

            B, NM = _bayes(qnp, w, allow, prev, ln)
            r["B"][sl] = B
            r["new_mass"][sl] = NM

            # ── §4-h 차원별 증거. ρ는 **관측을 본 뒤의** 사후분포다
            rho = torch.where(allow, logw - E2 / (2 * sg ** 2),
                              torch.full_like(logw, neg))
            rho = (rho - torch.logsumexp(rho, dim=1, keepdim=True)).exp()
            a_, p_ = _evidence(tgt, Cq, allow, nel, w, rho, Tc, Tc2, Cs, Cs2,
                               eng.k, D)
            ev[ln]["retrieval_proximity"][sl] = a_.float().cpu().numpy()
            ev[ln]["predicted"][sl] = p_.float().cpu().numpy()

            del logw, w, S, Hw, mu, tw, ti, twn, lw_ok, rho, a_, p_
        pos += len(qnp)
        del allow, E2, Bs, Cs, Tc, Tc2, Cs2, tgt, Cq
        if eng.dev.type == "cuda":
            torch.cuda.empty_cache()

    return {"queries": qall, "times": st.series.times[qall],
            "n_elig": st.n_elig[qall], "curves": res, "topk": topk,
            "evidence": ev}


def _weighted_sq(a, P, Bm, Bm2):
    """`Σ_τ p_τ (a_d − b_{τ,d})²`를 **가중 1·2차 적률로 접는다.**

    ```
    Σ_τ p_τ (a_d − b_{τ,d})²  =  a_d² − 2 a_d (Σ_τ p_τ b_{τ,d}) + (Σ_τ p_τ b_{τ,d}²)
    ```

    **이렇게 안 하면 `(질의블록, n, D)` 텐서가 필요하고, 프레임 스케일에서
    그건 1.5 GB다.** 적률로 접으면 `(질의블록, D)` 두 장이면 된다 —
    행렬곱 두 번으로 끝난다.
    """
    return (a.pow(2) - 2 * a * (P @ Bm) + (P @ Bm2)).clamp_(min=0.0)


def _evidence(a_tgt, Cq, allow, nel, w, rho, Tc, Tc2, Cs, Cs2, k, D):
    """§4-h — 차원별 **검색 근접도**와 **예측 설명력**. 둘 다 무차원, 상한 1.

    ```
    proximity[d] = 1 − (Σ_τ w_τ · 컨텍스트거리²_d) / (후보 평균 컨텍스트거리²_d)
    predicted[d] = 1 − (Σ_τ ρ_τ · 타깃오차²_d)     / (후보 평균 타깃오차²_d)
    ```

    ## ⚠ 이 양은 처음에 `anchor`(검색 앵커)라고 불렸다. **이름을 내렸다** ([L-27])

    §4-k에서 차원을 하나씩 셔플해 검증했고 **불성립**이었다(예측 I, ρ=+0.182,
    p=0.106). 그리고 차원 분산을 통제하면 부분상관이 **−0.360**(p=0.001, 4곡
    전부 음수)으로 **부호가 뒤집힌다.** 즉 이 값이 높다는 것은 *"그 좌표가
    검색을 떠받친다"*가 아니라 **"그 좌표가 검색을 가르지 않는다"**에 가깝다.

    **계산과 서술은 그대로 유효하다** — 바뀐 것은 이름 하나다. `anchor`는
    "떠받친다"를 함의했고 그건 인증에 실패했다([D-23]: 이름은 인증으로 얻는다).

    **관측 문장은 여기까지다** ([D-24]) — `retrieval_proximity`가 높다는 것은 "뽑힌
    과거들이 그 차원에서 유난히 가깝다"이고, `predicted`가 낮다는 것은 "그
    차원의 다음 값을 못 맞혔다"이다.

    `ρ_τ ∝ w_τ · N(x_{t+1}; x_{τ+1}, σ²I)`는 **관측을 본 뒤의** 성분 사후분포다.
    `w_τ`(사전)와 다르다 — 앵커는 사전으로, 설명력은 사후로 재는 것이 요점이다.
    """
    import torch

    # `nel`이 float64라 그냥 나누면 전체가 double로 승격돼 행렬곱이 깨진다
    Pu = allow.to(Tc.dtype) / nel.to(Tc.dtype).clamp(min=1).unsqueeze(1)
    mean_e2 = _weighted_sq(a_tgt, Pu, Tc, Tc2)
    mean_c2 = _weighted_sq(Cq, Pu, Cs, Cs2).view(-1, k, D).mean(1)
    del Pu
    post_e2 = _weighted_sq(a_tgt, rho, Tc, Tc2)
    w_c2 = _weighted_sq(Cq, w, Cs, Cs2).view(-1, k, D).mean(1)
    eps = 1e-12
    return (1.0 - w_c2 / mean_c2.clamp(min=eps),
            1.0 - post_e2 / mean_e2.clamp(min=eps))


def _kl_common(w_next, w_prev, common):
    """공통 지지집합 위의 `KL(w_next ‖ w_prev)`와 새 후보가 가져간 질량.

    `common`은 `w_prev`의 후보 집합이다. `w_next`는 후보가 하나 더 많으므로
    그대로 KL을 잡으면 무한대가 된다 — 위 docstring §"⚠ `B(t)`는 공통
    지지집합에서 잰다" 참조.
    """
    import torch

    # 프레임 스케일에서 (질의블록, n) 한 장이 74 MB다. 임시배열을 늘리지 않으려고
    # 되도록 제자리 연산으로 간다 — 여기서 실제로 CUDA가 터진 적이 있다
    pm = (w_next * common).sum(-1)
    wr = torch.where(common, w_next, torch.zeros_like(w_next))
    wr = wr.div_(pm.clamp(min=1e-30).unsqueeze(-1))
    lr = wr.clamp(min=1e-30).log_()
    lr.sub_(w_prev.clamp(min=1e-30).log())
    lr.mul_(wr)
    return lr.sum(-1), 1.0 - pm


def _bayes(qnp, w, allow, prev, ln):
    """블록 안의 `B`·`new_mass`. 이웃한 질의 쌍에만 정의된다.

    콜드 스타트나 질의가 끊긴 자리는 **NaN으로 남긴다** — 0으로 채우면 "갱신이
    없었다"로 잘못 읽힌다. 둘은 다른 말이다([D-19]).
    """
    import torch

    nb = len(qnp)
    B = np.full(nb, np.nan, dtype=np.float32)
    NM = np.full(nb, np.nan, dtype=np.float32)

    if nb > 1:
        adj = torch.from_numpy(np.diff(qnp) == 1).to(w.device)
        kl, nm = _kl_common(w[1:], w[:-1], allow[:-1])
        kl = torch.where(adj, kl, torch.full_like(kl, float("nan")))
        nm = torch.where(adj, nm, torch.full_like(nm, float("nan")))
        B[1:] = kl.float().cpu().numpy()
        NM[1:] = nm.float().cpu().numpy()

    p = prev.get(ln)
    if p is not None and qnp[0] == p[0] + 1:
        kl, nm = _kl_common(w[0], p[1], p[2])
        B[0], NM[0] = float(kl), float(nm)
    prev[ln] = (int(qnp[-1]), w[-1].clone(), allow[-1].clone())
    return B, NM


# ─────────────────────────────────────────────────────────── [D-18] 천장·바닥

def surrogate_series(s: "mr.ScaleSeries", rng: np.random.Generator,
                     block_s: float = 2.0) -> "mr.ScaleSeries":
    """`B`의 **바닥**을 줄 surrogate. 단위 순서를 깨고 나머지는 보존한다.

    [M-30] — null은 **검증하려는 가설만** 제거한다. 여기서 검정하는 가설은
    "`B` 봉우리가 시간 구조에 매인 해석 갱신을 표시한다"이므로, 지워야 할 것은
    **단위의 시간 순서**이고 남겨야 할 것은 특징 분포와 국소 텍스처다.

    | 스케일 | 방식 | 왜 |
    |---|---|---|
    | `frame` | 2 s 블록 셔플 | 단위 하나를 섞으면 국소 텍스처까지 지워져 **너무 강한 null**이 된다 |
    | `beat` 이상 | 단위 순열 | 단위 자체가 이미 집계값이라 안쪽 텍스처가 보존된다. `Slice01.md` §6-V2의 "마디 셔플" |

    **주의**: 이건 `B`의 바닥이지 `S`의 바닥이 아니다. surrogate를 지표 사이에
    옮겨 쓰지 않는다 — [L-19]가 그렇게 걸렸다.
    """
    X = s.X
    if s.scale == "frame":
        L = max(2, int(round(block_s / max(s.unit_s, 1e-6))))
        nb = len(X) // L
        blocks = X[: nb * L].reshape(nb, L, X.shape[1])
        Y = np.concatenate([blocks[rng.permutation(nb)].reshape(-1, X.shape[1]),
                            X[nb * L:]])
    else:
        Y = X[rng.permutation(len(X))]
    out = mr.ScaleSeries(
        track=s.track + " [surrogate]", scale=s.scale, X=Y.astype(np.float32),
        edges=s.edges, names=s.names, unit_s=s.unit_s, m_units=s.m_units,
        causal=s.causal, noncausal_span_s=dict(s.noncausal_span_s),
        n_frames_per_unit=s.n_frames_per_unit,
        warnings=s.warnings + ["surrogate: 단위 순서 파괴. [D-18]의 바닥"],
    )
    return out


def _describe(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "max": float(v.max())}


def reference_levels(s: "mr.ScaleSeries", params: dict, lenses: list[str],
                     seed: int = 0) -> dict:
    """관측을 읽기 **전에** 천장과 바닥을 낸다 ([D-18]).

    ```
    H_w  천장 = log(후보 수)      바닥 = 0          둘 다 해석적
    B    천장 = −log w_t(최빈)    바닥 = surrogate  천장은 "지금 최빈에 붕괴했다면"
    ```

    `B`의 천장을 **최빈값 붕괴**로 잡은 이유: KL은 위로 안 막혀 있어서 형식적
    상한이 무의미하다. 실제로 도달 가능하고 뜻이 있는 최댓값은 "가설 분포가
    지금의 최빈 후보 하나로 무너지는 갱신"이다.
    """
    sur = surrogate_series(s, np.random.default_rng(seed))
    st = setup(sur)
    if st is None:
        return {"available": False, "why": "surrogate 질의가 모자란다"}
    eng = Engine(st, lenses)
    r = run(eng, params, keep_topk=False)
    return {"available": True,
            "lens": {ln: {"B_surrogate": _describe(r["curves"][ln]["B"]),
                          "H_w_norm_surrogate": _describe(r["curves"][ln]["H_w_norm"]),
                          "S_surrogate": _describe(r["curves"][ln]["S"])}
                     for ln in lenses},
            "note": "단위 순서를 깬 surrogate. [M-30]대로 지표에 맞춰 고른 null이다"}


# ─────────────────────────────────────────────────────────── 저장 · 보고

def save_npz(track: str, scale: str, lens: str, s: "mr.ScaleSeries",
             r: dict, params: dict) -> Path:
    """곡선 + **상위 k `(τ, w_τ)`** + 인과성 메타. `Slice01.md` §5-1, §5-1b."""
    CURVES.mkdir(parents=True, exist_ok=True)
    dest = CURVES / f"{track}__{scale}__{lens}.npz"
    c = r["curves"][lens]
    payload = dict(
        times=r["times"], queries=r["queries"], n_elig=r["n_elig"],
        unit_edges=s.edges, unit_s=np.float32(s.unit_s), m_units=np.int32(s.m_units),
        K=np.int32(K_CONTEXT), T=np.float32(params["T"]),
        sigma=np.float32(params["sigma"]), causal=np.bool_(s.causal),
        noncausal_span_s=np.asarray(json.dumps(s.noncausal_span_s, ensure_ascii=False)),
        feature_names=np.asarray(s.names),
        lens_index=lens_index(s.names, lens).astype(np.int32),
        **{k: v for k, v in c.items()},
    )
    if r["topk"]:
        payload["topk_idx"] = r["topk"][lens]["idx"]
        payload["topk_w"] = r["topk"][lens]["w"].astype(np.float16)
    if r.get("evidence"):
        # §4-h. 차원별 검색 근접도 / 예측 설명력. **관측이지 해석이 아니다** ([D-24])
        # 이 양은 §4-k까지 `anchor`로 불렸다. 인증 실패로 이름을 내렸다 ([L-27]).
        payload["dim_retrieval_proximity"] = r["evidence"][lens]["retrieval_proximity"]
        payload["dim_predicted"] = r["evidence"][lens]["predicted"]
    np.savez_compressed(dest, **payload)
    return dest


def peaks(B: np.ndarray, times: np.ndarray, min_gap_s: float,
          z: float = 1.0) -> np.ndarray:
    """`B` 봉우리 시각. 국소 최대 + 중앙값 대비 z·MAD 이상 + 최소 간격.

    **`B`가 주 트리거다. `S`가 아니다** ([M-22]) — Shannon surprisal은 노이즈에서
    최대가 되고(white snow paradox) 이 소재는 노이즈 riser로 가득하다.

    `z=1.0`과 최소 간격은 **손으로 고른 값이고 봉우리 목록을 보기 전에 정했다.**
    판정에 쓰지 않는다 — 봉우리는 [M-25] 중첩 검사와 (d) 서술의 후보 목록일
    뿐이고, 어느 임계가 옳은지 가릴 자료가 없다([D-21]).
    """
    fin = np.isfinite(B)
    if fin.sum() < 3:
        return np.array([])
    v = np.where(fin, B, -np.inf)
    med = float(np.median(B[fin]))
    mad = float(np.median(np.abs(B[fin] - med)))
    thr = med + z * 1.4826 * mad
    loc = np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:]) & (v[1:-1] > thr)) + 1
    out: list[int] = []
    for i in sorted(loc.tolist(), key=lambda i: -v[i]):
        if all(abs(times[i] - times[j]) >= min_gap_s for j in out):
            out.append(i)
    return times[np.sort(np.asarray(out, dtype=int))] if out else np.array([])


def plot(track: str, per_scale: dict, dest: Path) -> None:
    """지정 렌즈 `L_spectral`의 `B`를 스케일별로 쌓아 본다 ([R-07])."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for cand in ("Malgun Gothic", "Yu Gothic", "MS Gothic", "DejaVu Sans"):
        if any(f.name == cand for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    scales = [s for s in mr.SCALES if s in per_scale]
    if not scales:
        return
    fig, axes = plt.subplots(len(scales), 1, figsize=(13, 2.0 * len(scales)),
                             sharex=True, squeeze=False)
    for ax, sc in zip(axes[:, 0], scales):
        r = per_scale[sc]["result"]
        c = r["curves"][DESIGNATED_LENS]
        t = r["times"]
        ax.plot(t, c["B"], lw=0.7, color="#c0392b", label="B(t) 해석 갱신")
        ax.plot(t, c["H_w_norm"], lw=0.7,
                color="#2980b9", alpha=0.6, label="H_w / 천장 (유예)")
        fl = per_scale[sc].get("surrogate")
        if fl is not None:
            ax.axhline(fl, color="#7f8c8d", ls=":", lw=1.0,
                       label=f"B surrogate 중앙 {fl:.2f}")
        for p in per_scale[sc]["peaks"]:
            ax.axvline(p, color="#c0392b", alpha=0.16, lw=1.2)
        ax.set_ylabel(sc)
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=7)
    axes[0, 0].set_title(f"{track} — 지정 렌즈 {DESIGNATED_LENS}. "
                         f"세로선 = B 봉우리.  causal: false (격자)")
    axes[-1, 0].set_xlabel("초")
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)


# ─────────────────────────────────────────────────────────── main

def process(path: Path, args, lenses: list[str]) -> dict:
    want = args.scale.split(",") if args.scale else mr.SCALES
    scales = [s for s in mr.SCALES if s in want]
    if args.no_frame and "frame" in scales:
        scales.remove("frame")
    series = mr.build_track(path, args.checkpoint, args.dbn, args.device,
                            scales=scales, halve_bar=args.halve_bar)
    track = path.stem
    out: dict = {"track": track, "file": path.name, "scales": {},
                 "warnings": next(iter(series.values())).warnings if series else []}
    per_scale: dict = {}

    for sc in scales:
        s = series.get(sc)
        if s is None:
            out["scales"][sc] = {"skipped": "단위가 8개 미만"}
            continue
        st = setup(s)
        if st is None:
            out["scales"][sc] = {"skipped": "질의가 모자란다 — 콜드 스타트가 트랙을 덮는다"}
            continue
        t0 = time.time()
        eng = Engine(st, lenses)

        # ── 1. 보정. 손으로 고르지 않는다 ([M-21] [D-21])
        cal = calibrate(eng)
        params = {ln: cal["lens"][ln] for ln in lenses}

        # ── 2. 천장·바닥을 관측 **전에** ([D-18])
        ref = ({"available": False, "why": "--skip-reference"} if args.skip_reference
               else reference_levels(s, params, lenses))

        # ── 3. 그다음에 관측
        keep = not (args.no_topk or (sc == "frame" and args.no_frame_topk))
        r = run(eng, params, keep_topk=keep)

        entry = {
            "n_units": s.n, "unit_s": s.unit_s, "m_units": s.m_units, "K": K_CONTEXT,
            "n_queries": int(len(st.queries)), "n_cold_start": st.n_cold,
            "cold_start_ratio": st.n_cold / s.n,
            "causal": s.causal, "noncausal_span_s": s.noncausal_span_s,
            "calibration": {"baseline_marginal": cal["baseline_marginal"],
                            "baseline_persistence": cal["baseline_persistence"],
                            "baseline_uniform": cal["baseline_uniform"],
                            "d2_median": cal["d2_median"], "e2_median": cal["e2_median"],
                            "n_cal": cal["n_cal"], "n_report": int(len(st.report))},
            "reference": ref, "lens": {}, "seconds": None,
        }
        for ln in lenses:
            c = r["curves"][ln]
            p = params[ln]
            ref_b = (ref["lens"][ln]["B_surrogate"].get("median")
                     if ref.get("available") else None)
            entry["lens"][ln] = {
                "T": p["T"], "sigma": p["sigma"],
                "T_mult": p["T_mult"], "sigma_mult": p["sigma_mult"],
                "logloss_cal": p["logloss_cal"],
                "on_grid_edge": p["on_grid_edge"],
                "beats_marginal": bool(p["logloss_cal"] < cal["baseline_marginal"]),
                "beats_persistence": bool(p["logloss_cal"] < cal["baseline_persistence"]),
                # 이게 진짜 시험이다 — 렌즈가 실제로 골라내는 것이 있는가
                "beats_uniform": bool(p["logloss_cal"] < cal["baseline_uniform"]),
                "gain_over_uniform": cal["baseline_uniform"] - p["logloss_cal"],
                "S": _describe(c["S"]), "H_w": _describe(c["H_w"]),
                "H_w_norm": _describe(c["H_w_norm"]),
                "H_x": _describe(c["H_x"]), "B": _describe(c["B"]),
                "new_mass": _describe(c["new_mass"]),
                "B_ceiling": _describe(c["B_ceiling"]),
                "B_mode_collapse": _describe(c["B_mode_collapse"]),
                "H_w_ceiling": _describe(c["H_w_ceiling"]),
                "B_surrogate_median": ref_b,
                "B_vs_surrogate": (None if not ref_b
                                   else _describe(c["B"]).get("median", np.nan) / ref_b),
                "npz": (str(save_npz(track, sc, ln, s, r, p).relative_to(ROOT))
                        if keep or True else None),
            }
        entry["seconds"] = round(time.time() - t0, 1)
        pk = peaks(r["curves"][DESIGNATED_LENS]["B"], r["times"],
                   min_gap_s=max(2.0, 2 * s.unit_s))
        entry["B_peaks_designated_lens"] = [round(float(x), 3) for x in pk]
        out["scales"][sc] = entry
        per_scale[sc] = {
            "result": r, "peaks": pk,
            "surrogate": (ref["lens"][DESIGNATED_LENS]["B_surrogate"].get("median")
                          if ref.get("available") else None),
        }

    if per_scale and not args.no_plot:
        plot(track, per_scale, OUT / f"predictor_{track}.png")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="§4 causal kernel-mixture 예측기")
    ap.add_argument("--track")
    ap.add_argument("--scale", help="쉼표로 여럿. 기본은 전부")
    ap.add_argument("--checkpoint", default=mr.DEFAULT_CHECKPOINT)
    ap.add_argument("--dbn", action="store_true", help="격자 후처리 조건 교체 ([M-26])")
    ap.add_argument("--halve-bar", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-frame", action="store_true", help="프레임 스케일 제외")
    ap.add_argument("--no-frame-topk", action="store_true",
                    help="프레임 스케일의 상위 k만 안 남긴다 (용량)")
    ap.add_argument("--no-topk", action="store_true", help="§5-1b 위반. 이유가 있을 때만")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--skip-reference", action="store_true",
                    help="[D-18] 위반 — 천장·바닥을 안 낸다. 이유가 있을 때만")
    ap.add_argument("--out", default="predictor.json")
    args = ap.parse_args()

    lenses = LENS_ORDER + [REFERENCE_LENS]
    reg, why = ann_mod.registered(ROOT / "Docs" / "annotations")
    for w in why:
        print(f"[제외] {w}")

    print("⚠ causal: false — 비트 이상 스케일이 beat_this 격자를 탄다. "
          "산출물에 전파된다 ([D-04] [M-27] [R-09])")
    print("   T·σ 보정도 트랙 전체를 본다 (스칼라 둘). 그것도 적어서 내보낸다")
    if args.skip_reference:
        print("⚠ --skip-reference: 천장·바닥 없이 B를 읽는다. [D-18] 위반이다")

    results = []
    for p in mr.target_paths(args.track):
        if p.name not in reg:
            print(f"\n▸ {p.name}\n  [잠금] 사전 등록된 주석이 없다 — 측정하지 않는다 (§8)")
            continue
        print(f"\n▸ {p.name}")
        r = process(p, args, lenses)
        results.append(r)
        for w in r["warnings"]:
            print(f"  ⚠ {w}")
        for sc, e in r["scales"].items():
            if "skipped" in e:
                print(f"  {sc:6} — {e['skipped']}")
                continue
            print(f"  {sc:6} 단위 {e['n_units']:6d} · 질의 {e['n_queries']:6d} · "
                  f"콜드 {e['cold_start_ratio']:5.1%} · {e['seconds']}s")
            cb = e["calibration"]
            print(f"         기준선 logloss — 주변 {cb['baseline_marginal']:.2f} · "
                  f"persistence {cb['baseline_persistence']:.2f} · "
                  f"**균일가중 {cb['baseline_uniform']:.3f}** (렌즈를 안 쓴 같은 혼합)")
            print(f"         {'렌즈':11} {'T':>7} {'σ':>5} {'logloss':>9} {'균일대비':>8} "
                  f"{'H_w/천장':>8} {'B중앙':>8} {'B_surr':>8}")
            for ln in lenses:
                v = e["lens"][ln]
                fl = v["B_surrogate_median"]
                mark = "" if v["beats_uniform"] else "  ← 균일가중을 못 이긴다"
                edge = " [격자끝]" if v["on_grid_edge"] else ""
                print(f"         {ln:11} {v['T']:7.3f} {v['sigma']:5.2f} "
                      f"{v['logloss_cal']:9.3f} {v['gain_over_uniform']:+8.3f} "
                      f"{v['H_w_norm'].get('median', float('nan')):8.3f} "
                      f"{v['B'].get('median', float('nan')):8.3f} "
                      f"{(fl if fl is not None else float('nan')):8.3f}{edge}{mark}")
            print(f"         B 봉우리({DESIGNATED_LENS}) "
                  f"{len(e['B_peaks_designated_lens'])}개: "
                  f"{e['B_peaks_designated_lens'][:10]}")

    OUT.mkdir(exist_ok=True)
    doc = {
        "causal": False,
        "causal_note": ("프레임 스케일은 격자를 안 타지만 파일 단위 LUFS 정규화와 "
                        "mel ref=np.max가 남는다. 비트 이상은 beat_this 격자를 탄다. "
                        "T·σ 보정은 트랙 전체를 보는 스칼라 둘이다. [D-04] [M-27] [R-09]"),
        "noncausal_span_s": {"calibration": "whole_file (스칼라 2개: T·σ)",
                             **mr.FEATURE_NONCAUSAL},
        "grid_condition": {"checkpoint": args.checkpoint, "dbn": bool(args.dbn),
                           "halve_bar": bool(args.halve_bar),
                           "note": "[M-26] — 정답이 아니라 조건이다"},
        "params_fixed": {"K": K_CONTEXT, "top_k": TOP_K, "min_cand": MIN_CAND,
                         "note": ("K·m은 손으로 고정한 값이다 (`Slice01.md` §4 파라미터 "
                                  "표). T·σ만 보정으로 정한다 [M-21]")},
        "lenses": LENS_ORDER, "reference_lens": REFERENCE_LENS,
        "designated_lens": DESIGNATED_LENS,
        "trigger": "B(t). S(t)가 아니다 ([M-22])",
        "tracks": results,
    }
    (OUT / args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                           default=float), encoding="utf-8")
    print(f"\n→ out/{args.out}  ·  out/predictor/*.npz  ·  out/predictor_*.png")


if __name__ == "__main__":
    main()
