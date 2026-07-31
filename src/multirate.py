"""§3 다중 레이트 — 격자 위에서 특징을 단위별로 접는다.

`Slice01.md` §3이 "단일 스케일은 결함"이라 못 박았다. 프레임 단위 causal SSM은
텍스처만 추적하고 **모든 킥마다 novelty 피크**를 찍는다. 그래서 예측기를 네
스케일(+후보 하나)에서 따로 돌린다.

```
프레임 (5.8 ms)  → 온셋, 미세 surprisal          격자를 안 탄다. **엄밀히 인과적**
비트   (~340 ms) → 리듬 패턴 가설
마디   (~1.3 s)  → 국소 구조 가설
4마디  (~5.3 s)  → 기능 구조 가설   ← (d) 서술의 주 단위
8마디  (~10.6 s) → **후보 칸.** [M-24]가 채택 여부를 판정한다
```

8마디를 후보로 넣은 이유는 주석 구간 최빈값이 **8~9 s**로 사다리 최상단(4마디
≈ 5.3 s)보다 위이기 때문이다(HANDOFF §9). D3으로는 고를 수 없었고, 사전 등록된
`(t, τ)` 쌍 5개로 고른다 — 그 채점은 `src/predictor_score.py`가 한다.

## ⚠ 인과성 — 격자를 쓰는 순간 비인과가 섞인다 ([D-04] [M-27] [R-09])

`beat_this`는 파일 전체를 본다. `out/beat_grid.json`의 `causal: false`와
`noncausal_span_s`를 **이 모듈의 산출물이 그대로 전파한다.** 그리고 [M-27]대로
"비인과"라고만 적지 않고 **의존 범위를 스케일마다 따로** 적는다 — 프레임
스케일은 격자를 안 타므로 여기서만 사정이 다르다.

| 스케일 | 격자 | 이 스케일의 비인과 의존 범위 |
|---|---|---|
| `frame` | 안 씀 | 파일 단위 LUFS 정규화(스칼라 게인) + mel `ref=np.max` |
| `beat` 이상 | 씀 | 위 + 활성값 청크 30 s (dbn이면 `whole_file`) |

**프레임 스케일도 완전 인과는 아니다.** `features.load`가 파일 전체를 보고
LUFS를 맞추고(스칼라 게인 하나), SuperFlux의 log-mel이 `ref=np.max`를 쓴다.
둘 다 트랙 단위 상수라 프레임 간 상대 구조는 안 바꾸지만, **"안 바꾼다"와
"안 본다"는 다른 말이므로** 적어 둔다.

## ⚠ 마디 격자가 2배 긴 트랙 둘 — 고치지 않고 표시만 한다

`src/tempo_lowband.py`(저역 킥 자기상관, 격자와 입력·방법을 공유하지 않는 독립
추정)가 두 트랙에서 `격자가 절반`을 낸다.

```
Grievous Lady        격자 103.45 BPM  vs  저역 210.94   비 2.04
Viyella's Nightmare  격자 111.11 BPM  vs  저역 219.92   비 1.98
```

**그 위에 사다리를 세우면 "마디"가 실제로는 2마디, "4마디"가 8마디다.**
HANDOFF §9는 이걸 [R-16](활성값 층 교체) 관할로 넘겼다 — 후처리 조건화로는
못 뚫는다는 것이 5조건 × 4곡 실측으로 확인됐다.

여기서 택한 것은 **(a) 알고 쓰되 표시를 붙인다**이다. 격자를 손으로 2배 하지
않는다 — 그건 출력을 보고 파라미터를 고치는 것에 가깝고([D-21]), 게다가 이
프로젝트에서 판정할 수단이 없다. 대신 `bar_doubled_suspect` 필드를 산출물에
싣고, **[M-24] 스케일 채점이 이 트랙들에서 한 칸 밀린 스케일을 고르는지**를
본다. 밀린다면 그 자체가 격자 배율에 대한 증거다.

`--halve-bar`로 마디를 반으로 쪼개 보는 조건도 열어 뒀다. **기본값이 아니다.**

## 집계 — 왜 평균인가

단위 안의 프레임을 **평균**한다. 차원이 안 바뀌므로 `features.LENSES`의 인덱스
집합이 모든 스케일에서 그대로 성립한다([R-06] — 렌즈는 같은 벡터 위의 부분공간
이지 다른 대상이 아니다).

**그리고 이 집계가 사이드체인 펌핑의 처방이다.** `Slice01.md` §2가 "특징
포락선을 비트 동기화하거나 고역통과할 것"이라 적은 그것이다 — 고BPM 펌핑은
비트 주기의 진폭 변조이므로 비트 단위로 접으면 주기 성분이 상수로 접힌다.
**프레임 스케일에는 그 처방이 없다.** 프레임 곡선을 주기성 분석에 넣지 말 것.

사용:
  python src/multirate.py                    # 대상 4곡 요약
  python src/multirate.py --track 07         # 하나만
  python src/multirate.py --dbn              # 후처리 조건 교체 ([M-26])
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod   # noqa: E402
import features as feat_mod    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
TARGET_DIR = ROOT / "audio" / "target"
GRID_CACHE = OUT / "grid_cache.json"
FEATURE_CACHE = OUT / "features_cache"

# 사다리. `8bar`는 후보 칸이고 [M-24]가 채택 여부를 판정한다.
SCALES = ["frame", "beat", "bar", "4bar", "8bar"]
BAR_MULTIPLE = {"bar": 1, "4bar": 4, "8bar": 8}

# 기본 격자 조건. [M-26]대로 **정답이 아니라 조건**이다 — `beat_this` 논문이
# 권장하는 기본값(dbn=False)을 기본으로 두고 다른 조건은 플래그로 연다.
DEFAULT_CHECKPOINT = "final0"
DEFAULT_DBN = False

# 프레임 스케일이 격자를 안 타도 남아 있는 비인과 의존 — [M-27]. 크기를 적는다.
FEATURE_NONCAUSAL = {
    "file_lufs_norm": "whole_file (스칼라 게인 하나)",
    "melspec_ref_max": "whole_file (SuperFlux용 log-mel의 dB 기준점)",
}


@dataclass
class ScaleSeries:
    """한 스케일에서의 단위 시계열. 예측기가 받는 단위다."""

    track: str
    scale: str
    X: np.ndarray            # (n_units, D) float32. 단위 안 프레임의 평균
    edges: np.ndarray        # (n_units + 1,) 초. 단위 경계
    names: list[str]
    unit_s: float            # 단위 길이 중앙값
    m_units: int             # 최소 지연 = 1마디를 이 스케일의 단위로 환산
    causal: bool
    noncausal_span_s: dict
    n_frames_per_unit: np.ndarray
    warnings: list[str] = field(default_factory=list)

    @property
    def times(self) -> np.ndarray:
        """단위 대표 시각 = 시작 시각. 주석 대조는 이 값으로 한다."""
        return self.edges[:-1]

    @property
    def n(self) -> int:
        return len(self.X)


# ─────────────────────────────────────────────────────────── 격자

def grid_cache_key(track: str, checkpoint: str, dbn: bool) -> str:
    return f"{track}|{checkpoint}|dbn={int(dbn)}"


def load_grid(path: Path, checkpoint: str, dbn: bool, device: str,
              refresh: bool = False) -> dict:
    """비트·다운비트를 초 단위로. 캐시가 있으면 재실행하지 않는다.

    `out/beat_grid.json`에는 격자 배열이 없다 — 저장할 때 `_beats`/`_downbeats`가
    제거된다(HANDOFF §4-b ②가 그 결함을 이미 적어 뒀다). 그래서 여기서 다시
    돌리고 **캐시를 남긴다.** `beat_grid.run_grid`를 그대로 부르므로 D3이 잰
    것과 같은 격자다.
    """
    import beat_grid as bg

    key = grid_cache_key(path.stem, checkpoint, dbn)
    cache = {}
    if GRID_CACHE.exists():
        cache = json.loads(GRID_CACHE.read_text(encoding="utf-8"))
    if not refresh and key in cache:
        c = cache[key]
        return {"beats": np.asarray(c["beats"]), "downbeats": np.asarray(c["downbeats"])}

    g = bg.run_grid(path, checkpoint, dbn, device)
    cache[key] = {"beats": g["beats"].tolist(), "downbeats": g["downbeats"].tolist()}
    OUT.mkdir(exist_ok=True)
    GRID_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return g


def load_features(path: Path, refresh: bool = False) -> "feat_mod.Features":
    """`features.extract`의 디스크 캐시. 292 s 트랙에서 2분 가까이 걸린다.

    캐시 키에 `features.py`의 수정 시각을 넣는다 — 특징 정의를 고치고 낡은
    캐시를 읽으면 그 순간 무엇을 쟀는지 알 수 없게 된다.
    """
    stamp = int(Path(feat_mod.__file__).stat().st_mtime)
    dest = FEATURE_CACHE / f"{path.stem}__{stamp}.npz"
    if not refresh and dest.exists():
        z = np.load(dest, allow_pickle=False)
        return feat_mod.Features(X=z["X"], names=[str(s) for s in z["names"]],
                                 times=z["times"], sr=int(z["sr"]), hop=int(z["hop"]))
    F = feat_mod.extract(path)
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, X=F.X, names=np.asarray(F.names), times=F.times,
                        sr=F.sr, hop=F.hop)
    return F


def lowband_verdict(filename: str) -> dict | None:
    """`src/tempo_lowband.py`의 독립 템포 추정 판정. 없으면 None.

    **이 판정을 우리가 만들지 않는다는 것이 요점이다.** 격자와 입력·방법·사전
    지식을 공유하지 않는 별도 측정이 이미 `격자가 절반`을 적어 뒀다([D-09]와
    같은 논리 — 상관된 출처 하나로 판정하지 않는다).
    """
    p = OUT / "tempo_lowband.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    for r in d.get("results", []):
        if r["file"] == filename:
            return r
    return None


# ─────────────────────────────────────────────────────────── 집계

def _fold(X: np.ndarray, frame_times: np.ndarray,
          edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """경계 사이 프레임의 평균.

    반환은 `(단위벡터, (시작, 끝) 쌍)`이다. **경계를 1차원 배열로 돌려주지
    않는 이유**: 프레임이 하나도 없는 단위를 버리면 남은 단위가 시간축에서
    붙어 있지 않을 수 있고, 그때 `edges[i+1] == edges[i+1]의 시작`이 깨진다.
    쌍으로 들고 다니면 그 경우가 조용히 뭉개지지 않는다.
    """
    lo = np.searchsorted(frame_times, edges[:-1], side="left")
    hi = np.searchsorted(frame_times, edges[1:], side="left")
    keep = hi > lo
    lo, hi = lo[keep], hi[keep]
    csum = np.concatenate([np.zeros((1, X.shape[1]), dtype=np.float64),
                           np.cumsum(X.astype(np.float64), axis=0)])
    M = (csum[hi] - csum[lo]) / (hi - lo).astype(np.float64)[:, None]
    return M.astype(np.float32), np.stack([edges[:-1][keep], edges[1:][keep]])


def build_scale(track: str, scale: str, F: "feat_mod.Features",
                beats: np.ndarray, downbeats: np.ndarray,
                bar_s: float, causal_meta: dict,
                warnings: list[str]) -> ScaleSeries | None:
    """한 스케일의 단위 시계열을 만든다. 단위가 너무 적으면 None."""
    ft = F.times
    hop_s = F.hop / F.sr

    if scale == "frame":
        edges = np.concatenate([ft, [ft[-1] + hop_s]])
        X = F.X.copy()
        pairs = np.stack([edges[:-1], edges[1:]])
        # 최소 지연 = 1마디. 프레임에서는 마디 길이를 프레임 수로 환산한다
        m_units = max(1, int(round(bar_s / hop_s)))
        causal = False        # 완전 인과는 아니다 — 위 docstring 표 참조
        span = dict(FEATURE_NONCAUSAL)
    else:
        marks = beats if scale == "beat" else downbeats[:: BAR_MULTIPLE[scale]]
        if len(marks) < 4:
            return None
        edges = np.asarray(marks, dtype=float)
        X, pairs = _fold(F.X, ft, edges)
        if scale == "beat":
            # 1마디 = 몇 비트인가. 격자에서 직접 센다
            bpb = max(1, int(round(bar_s / float(np.median(np.diff(beats))))))
            m_units = bpb
        else:
            m_units = 1       # 마디 이상에서는 바로 앞 단위가 이미 1마디 이상이다
        causal = False
        span = dict(FEATURE_NONCAUSAL)
        span.update(causal_meta)

    if len(X) < 8:
        return None
    unit_s = float(np.median(pairs[1] - pairs[0]))
    # ── 퇴화 단위 진단 (2026-07-31). **격자에 0.08~0.4 s짜리 "마디"가 있다.**
    #
    # `beat_this`의 `minimal` 후처리가 다운비트를 촘촘히 찍는 자리가 있고 그
    # 사이가 그대로 한 단위가 된다. **DBN 조건에서는 0개**이므로 후처리 산물이다
    # (체크포인트에 따라도 다르다 — `final2`/Swift Swing은 0개).
    #
    # 시간 몫은 0.0~2.5%로 작고 **집계 결과에는 검출 가능한 오염이 없다** —
    # 상위 k 점유가 기저율과 같다. 그런데 **`B` 최대 봉우리의 상위1 후보가
    # 짧은 단위인 트랙이 3/4**였다(p = 0.00095). (d)가 인용할 자리를 "최대 `B`
    # 봉우리"로 고르면 거기가 걸린다 — HANDOFF §5-c.
    dur = pairs[1] - pairs[0]
    degen = dur < 0.5 * unit_s if scale != "frame" else np.zeros(len(dur), bool)
    if degen.any():
        warnings = warnings + [
            f"degenerate_units[{scale}]: {int(degen.sum())}/{len(dur)}개가 "
            f"단위 중앙({unit_s:.2f}s)의 절반 미만이다 (최소 {dur.min():.3f}s, "
            f"시간 몫 {dur[degen].sum() / dur.sum():.1%}). 후처리 산물이고 "
            f"DBN 조건에서는 0개다 — 집계는 안 흔들리지만 **인용 자리 선택이 "
            f"걸린다** (HANDOFF §5-c)"]
    n_in = np.round((pairs[1] - pairs[0]) / hop_s).astype(int)
    edges_flat = np.concatenate([pairs[0], [pairs[1][-1]]])
    return ScaleSeries(
        track=track, scale=scale, X=X, edges=edges_flat, names=list(F.names),
        unit_s=unit_s, m_units=m_units, causal=causal,
        noncausal_span_s=span, n_frames_per_unit=n_in, warnings=list(warnings),
    )


def build_track(path: Path, checkpoint: str = DEFAULT_CHECKPOINT,
                dbn: bool = DEFAULT_DBN, device: str = "cuda",
                scales: list[str] | None = None,
                halve_bar: bool = False,
                refresh_grid: bool = False,
                features: "feat_mod.Features | None" = None,
                ) -> dict[str, ScaleSeries]:
    """트랙 하나의 전 스케일. 반환은 `{scale: ScaleSeries}`.

    `features`를 주면 파일에서 안 뽑고 그걸 쓴다. **교란본을 원본과 같은
    격자 위에 올리려고 열어 둔 것이다**(`src/anchor_test.py`, §4-h 예측 G) —
    격자는 원본 오디오에서 뽑은 것을 그대로 쓰므로 단위 경계가 어긋나지
    않고, 그래야 `w_τ` 겹침이 같은 시간축에서 비교된다.
    """
    F = features if features is not None else load_features(path)
    g = load_grid(path, checkpoint, dbn, device, refresh_grid)
    beats, downs = g["beats"], g["downbeats"]

    bar_s = float(np.median(np.diff(downs))) if len(downs) > 2 else 2.0
    warnings: list[str] = []

    lb = lowband_verdict(path.name)
    if lb and lb.get("verdict") == "격자가 절반":
        warnings.append(
            f"bar_doubled_suspect: 격자 {lb['grid_bpm']:.1f} BPM vs 저역 킥 "
            f"{lb['lowband_bpm']:.1f} BPM (비 {lb['ratio']:.2f}). "
            "이 트랙의 '마디'는 실제로 2마디일 수 있다 — 고치지 않고 표시만 한다 "
            "(HANDOFF §9, [R-16] 관할)"
        )
    if halve_bar:
        mid = (downs[:-1] + downs[1:]) / 2.0
        downs = np.sort(np.concatenate([downs, mid]))
        bar_s /= 2.0
        warnings.append("halve_bar: 마디를 반으로 쪼갠 조건이다. 기본값이 아니다")

    causal_meta = {
        "beat_grid": "whole_file" if dbn else 30.0,
        "beat_grid_source": f"beat_this {checkpoint} dbn={dbn}",
    }

    out: dict[str, ScaleSeries] = {}
    for sc in (scales or SCALES):
        s = build_scale(path.stem, sc, F, beats, downs, bar_s, causal_meta, warnings)
        if s is not None:
            out[sc] = s
    return out


# ─────────────────────────────────────────────────────────── main

def target_paths(track: str | None) -> list[Path]:
    paths = sorted(p for p in TARGET_DIR.iterdir()
                   if p.suffix.lower() in {".wav", ".flac"})
    return [p for p in paths if track in p.name] if track else paths


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="다중 레이트 단위 집계 자체 점검")
    ap.add_argument("--track")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--dbn", action="store_true")
    ap.add_argument("--halve-bar", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--refresh-grid", action="store_true")
    args = ap.parse_args()

    reg, why = ann_mod.registered(ROOT / "Docs" / "annotations")
    for w in why:
        print(f"[제외] {w}")

    print("⚠ causal: false — 비트 이상 스케일은 beat_this 격자를 탄다. "
          "산출물에 전파된다 ([D-04] [M-27])")

    for p in target_paths(args.track):
        if p.name not in reg:
            print(f"\n▸ {p.name}\n  [잠금] 사전 등록된 주석이 없다 — 측정하지 않는다 (§8)")
            continue
        series = build_track(p, args.checkpoint, args.dbn, args.device,
                             halve_bar=args.halve_bar, refresh_grid=args.refresh_grid)
        print(f"\n▸ {p.name}")
        for w in next(iter(series.values())).warnings:
            print(f"  ⚠ {w}")
        print(f"  {'스케일':7} {'단위':>7} {'단위길이':>9} {'m(1마디)':>9}  비인과 범위")
        for sc in SCALES:
            s = series.get(sc)
            if s is None:
                print(f"  {sc:7} {'—':>7}   단위가 8개 미만이라 뺐다")
                continue
            span = s.noncausal_span_s.get("beat_grid", "격자 안 씀")
            print(f"  {sc:7} {s.n:7d} {s.unit_s:8.3f}s {s.m_units:9d}  {span}")


if __name__ == "__main__":
    main()
