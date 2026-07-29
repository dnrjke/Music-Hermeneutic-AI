"""라우드니스 측정 — Slice01 §2의 조건부 특징 설정을 결정한다.

integrated LUFS / LRA / peak을 재고, **천장 점유율** 기준으로 특징 설정을 고른다.
  점유율 >= 50%  → `ceiling_bound`. 에너지 계열 전면 배제
  점유율 <  50%  → `energy_ok`. RMS/loudness novelty 복원

**LRA로 판정하던 자리였다. 폐기됐다** (`Docs/Canon/METHOD.md` [X-1], 현행 [M-01]·[M-02]).
LRA 8.49가 인트로/아웃트로가 만든 값이었고 전곡 통계는 몸통을 못 본다 —
LRA는 참고로만 찍는다.

단기 라우드니스 곡선도 함께 낸다. 이건 시스템의 판독이 아니라 원시 진단이다 —
주석 대조는 "에너지에 찍히는가"만 보는 것이지 사건 검출이 아니다.

사용: python src/measure_loudness.py [wav...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

ST_WINDOW = 3.0      # s, EBU 단기 라우드니스
ST_HOP = 0.1         # s

# FLAC은 무손실이라 wav와 동등하다. 다만 '무손실 컨테이너'가 '무손실 소스'를
# 뜻하지는 않는다 — mp3에서 만든 FLAC은 브릭월을 그대로 보존한다.
# 소스 판별은 src/check_provenance.py가 한다.
AUDIO_EXT = {".wav", ".flac", ".aiff", ".aif", ".w64"}
LOSSY_EXT = {".mp3", ".ogg", ".opus", ".m4a", ".aac"}

# 특징 설정 판정 (Slice01 §2)
# LRA 단독은 못 쓴다 — 전곡 통계라 인트로/아웃트로에 속는다. cry of viyella는
# LRA 8.49 LU인데도 몸통 61.9%가 천장에 붙어 있었다. 천장 점유율로 판정한다.
CEILING_BAND = 3.0     # LU. p95 아래 이만큼까지를 '천장'으로 본다
OCCUPANCY_MAX = 0.50   # 이 이상이면 몸통에서 에너지 계열 사용 금지


def true_peak_db(x: np.ndarray, oversample: int = 4) -> float:
    """4배 오버샘플 근사 트루 피크 (dBTP).

    조각내어 처리한다. 통짜로 올리면 CD 한 장짜리 이미지(78분)에서 오버샘플
    결과만 6 GB를 넘는다. 조각 경계에서 필터 과도가 생기므로 겹쳐서 자르고
    겹친 부분은 버린다.
    """
    from scipy.signal import resample_poly

    chunk, pad = 1 << 22, 1 << 13        # ~4.2M 샘플씩, 8k 샘플 겹침
    peak = 0.0
    for start in range(0, len(x), chunk):
        lo = max(0, start - pad)
        hi = min(len(x), start + chunk + pad)
        up = resample_poly(x[lo:hi], oversample, 1)
        # 겹쳐 읽은 앞뒤를 오버샘플 좌표로 환산해 잘라낸다
        head = (start - lo) * oversample
        tail = len(up) - (hi - (start + chunk)) * oversample
        peak = max(peak, float(np.max(np.abs(up[head:tail]))))
    return 20 * np.log10(peak) if peak > 0 else -np.inf


def short_term_loudness(
    data: np.ndarray, rate: int, meter: pyloudnorm.Meter,
    window: float = ST_WINDOW, hop: float = ST_HOP,
) -> tuple[np.ndarray, np.ndarray]:
    """K-가중 후 슬라이딩 창 라우드니스. 게이팅 없음.

    반환: (중심 시각 배열, LUFS 배열)
    """
    x = data if data.ndim == 2 else data[:, None]
    n_ch = x.shape[1]

    # BS.1770 전처리 필터: high-shelf → high-pass (RLB)
    y = x.astype(np.float64, copy=True)
    for name in ("high_shelf", "high_pass"):
        f = meter._filters[name]
        for c in range(n_ch):
            y[:, c] = f.apply_filter(y[:, c])

    # 채널 가중 (스테레오는 둘 다 1.0)
    G = np.ones(n_ch)

    w = int(round(window * rate))
    h = int(round(hop * rate))
    if len(y) < w:
        raise ValueError("트랙이 단기 창보다 짧다")

    # 누적합으로 슬라이딩 평균제곱
    p = (y ** 2) * G[None, :]
    csum = np.concatenate([np.zeros((1, n_ch)), np.cumsum(p, axis=0)], axis=0)
    starts = np.arange(0, len(y) - w + 1, h)
    ms = (csum[starts + w] - csum[starts]) / w   # (n_win, n_ch)
    total = ms.sum(axis=1)

    with np.errstate(divide="ignore"):
        lufs = -0.691 + 10 * np.log10(total)
    times = (starts + w / 2) / rate
    return times, lufs


def measure(path: Path) -> dict:
    data, rate = sf.read(str(path), always_2d=True)
    dur = len(data) / rate
    meter = pyloudnorm.Meter(rate)

    integrated = float(meter.integrated_loudness(data))
    try:
        lra = float(meter.loudness_range(data))
    except Exception as e:              # 구현 차이 대비
        print(f"  [경고] loudness_range 실패({e}) — 단기 곡선 백분위로 대체", file=sys.stderr)
        lra = None

    sample_peak = float(np.max(np.abs(data)))
    sp_db = 20 * np.log10(sample_peak) if sample_peak > 0 else -np.inf
    tp_db = max(true_peak_db(data[:, c]) for c in range(data.shape[1]))

    times, st = short_term_loudness(data, rate, meter)
    valid = st[np.isfinite(st) & (st > -70)]
    if lra is None and len(valid):
        lra = float(np.percentile(valid, 95) - np.percentile(valid, 10))

    p95 = float(np.percentile(valid, 95)) if len(valid) else None
    occupancy = float(np.mean(valid >= p95 - CEILING_BAND)) if len(valid) else None

    return {
        "file": path.name,
        "sample_rate": rate,
        "channels": int(data.shape[1]),
        "duration_s": round(dur, 3),
        "integrated_lufs": round(integrated, 2),
        "lra_lu": round(lra, 2) if lra is not None else None,
        "sample_peak_dbfs": round(sp_db, 2),
        "true_peak_dbtp": round(tp_db, 2),
        "short_term_p10_lufs": round(float(np.percentile(valid, 10)), 2) if len(valid) else None,
        "short_term_p95_lufs": round(float(np.percentile(valid, 95)), 2) if len(valid) else None,
        "short_term_min_lufs": round(float(valid.min()), 2) if len(valid) else None,
        "ceiling_occupancy": round(occupancy, 3) if occupancy is not None else None,
        "feature_config": (
            "energy_ok" if (occupancy is not None and occupancy < OCCUPANCY_MAX)
            else "ceiling_bound"
        ),
        "_curve": (times, st),
    }


def plot(res: dict, ann, dest: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for cand in ("Malgun Gothic", "Yu Gothic", "MS Gothic", "DejaVu Sans"):
        if any(f.name == cand for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    times, st = res["_curve"]
    fig, ax = plt.subplots(figsize=(14, 5))

    if ann is not None:
        for s in ann.null_spans:
            ax.axvspan(s.start, s.end, color="tab:green", alpha=0.13, lw=0)
        for s in ann.unsure_spans:
            ax.axvspan(s.start, s.end, color="tab:orange", alpha=0.13, lw=0)
        colors = {"전환": "tab:blue", "긴장시작": "tab:red", "해결": "tab:purple"}
        for e in ann.events:
            ax.axvline(e.t, color=colors.get(e.kind, "gray"), ls="--", lw=1.1, alpha=0.85)
            ax.text(e.t, 0.985, f" {e.kind}", transform=ax.get_xaxis_transform(),
                    rotation=90, va="top", fontsize=7.5,
                    color=colors.get(e.kind, "gray"))

    ax.plot(times, st, color="black", lw=1.3, label="단기 라우드니스 (3 s)")
    ax.axhline(res["integrated_lufs"], color="tab:gray", ls=":", lw=1,
               label=f"integrated {res['integrated_lufs']} LUFS")

    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("LUFS")
    ax.set_xlim(0, res["duration_s"])
    ax.set_title(
        f"{res['file']}   LRA {res['lra_lu']} LU · 천장 점유율 "
        f"{res['ceiling_occupancy']:.0%}  →  설정: {res['feature_config']}\n"
        "초록=주석 null, 주황=자신없음, 점선=주석 사건 (사전 등록, 사후 맞춤 아님)",
        fontsize=10,
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")   # 경고·차단 메시지도 한글이다
    OUT.mkdir(exist_ok=True)

    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    scan_all = "--all" in sys.argv
    force = "--force" in sys.argv

    if args:
        paths = [Path(p) for p in args]
    else:
        dirs = ["target", "control", "ltm"] if scan_all else ["target"]
        paths = sorted(
            p for d in dirs for p in (ROOT / "audio" / d).iterdir()
            if p.suffix.lower() in AUDIO_EXT
        )
    if not paths:
        print("오디오 없음.  (audio/control/ 도 보려면 --all)")
        return

    # libsndfile은 mp3/ogg도 읽는다. 조용히 통과하면 손실 소스가 코퍼스에 섞인다.
    lossy = [p for p in paths if p.suffix.lower() in LOSSY_EXT]
    if lossy:
        print("[경고] 손실 압축 파일이 있다 — 대조군으로 쓰지 말 것:", file=sys.stderr)
        for p in lossy:
            print(f"        {p.name}", file=sys.stderr)

    # 사전 등록 보호. 주석이 **커밋되지 않은** 대상 트랙은 측정하지 않는다 —
    # 라우드니스 곡선을 먼저 보면 "다 빠지고 ~만" 류의 사건이 그냥 읽히고, 그
    # 뒤에 쓴 주석은 관찰이 아니라 확인이 된다. 문서 경고로는 두 번 샜다.
    anns, why = ann_mod.registered(ROOT / "Docs" / "annotations")
    for w in why:
        print(f"[사전등록 미완] {w}", file=sys.stderr)

    target_dir = (ROOT / "audio" / "target").resolve()
    blocked = [
        p for p in paths
        if p.resolve().parent == target_dir and p.name not in anns
    ]
    if blocked and not force:
        for p in blocked:
            print(f"[차단] 사전 등록 안 된 대상 트랙: {p.name}", file=sys.stderr)
        print(
            "        주석을 완성하고 **커밋한 뒤에** 측정한다 (Docs/annotations/_TEMPLATE.md).\n"
            "        대조군 목적이라 정말 필요하면 --force.",
            file=sys.stderr,
        )
        paths = [p for p in paths if p not in blocked]
        if not paths:
            return

    results = []
    for p in paths:
        print(f"\n▸ {p.name}")
        res = measure(p)
        ann = anns.get(p.name)

        print(f"  {res['sample_rate']} Hz / {res['channels']}ch / {res['duration_s']:.1f}s")
        print(f"  integrated : {res['integrated_lufs']:>7.2f} LUFS")
        print(f"  LRA        : {res['lra_lu']:>7.2f} LU     (참고용 — 판정에 쓰지 않음)")
        print(f"  천장 점유율 : {res['ceiling_occupancy']:>7.1%}     (임계 {OCCUPANCY_MAX:.0%})")
        print(f"  단기 p10/p95: {res['short_term_p10_lufs']} / {res['short_term_p95_lufs']} LUFS")
        print(f"  단기 최저   : {res['short_term_min_lufs']} LUFS")
        print(f"  sample peak: {res['sample_peak_dbfs']:>7.2f} dBFS")
        print(f"  true peak  : {res['true_peak_dbtp']:>7.2f} dBTP")
        print(f"  → 특징 설정: {res['feature_config']}")

        if ann is not None:
            print(f"  주석 연결  : {ann.track_id} (사건 {len(ann.events)}, null {ann.null_ratio:.1%})")
        else:
            print("  주석 연결  : 없음")

        dest = OUT / f"loudness_{p.stem.replace(' ', '_')}.png"
        plot(res, ann, dest)
        print(f"  플롯       : {dest.relative_to(ROOT)}")

        res.pop("_curve")
        results.append(res)

    (OUT / "loudness.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n기록: out/loudness.json")


if __name__ == "__main__":
    main()
