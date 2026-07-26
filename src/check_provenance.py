"""소스 판별 — 무손실 컨테이너인가, 무손실 소스인가.

wav도 FLAC도 무손실 컨테이너지만 **무손실 소스를 뜻하지는 않는다.**
mp3를 FLAC으로 인코딩하면 코덱이 잘라낸 브릭월이 그대로 보존된다.

이게 D1에 직접 해롭다. 잘린 상단 mel 밴드는 모든 프레임에서 같은 상수
(노이즈 플로어)가 되고, 프레임별 L2 정규화를 거치면 모든 프레임 벡터에
동일한 성분으로 들어가 **프레임 간 코사인 유사도를 인위적으로 올린다.**
즉 D1이 잡으려는 hub 인공물을 대조군이 스스로 만들어 낸다 — 대조군이
뭉치면 "코드 탓"으로 오판하게 된다.

판별은 컷오프 위치만으로는 안 된다. 솔로 피아노는 8 kHz 위가 원래 조용하고,
아날로그 테이프는 완만하게 잦아든다. **기울기를 같이 봐야 한다** — 자연 감쇠는
완만하고 코덱은 절벽이다.

사용: python src/check_provenance.py [audio...]      (인자 없으면 audio/ 전부)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from measure_loudness import AUDIO_EXT, LOSSY_EXT  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

N_FFT = 8192
N_WINDOWS = 400        # 곡 전체에 고르게 뿌린다. 한 구간만 보면 편향된다
FLOOR_DB = -70.0       # 피크 대비 이 아래는 '내용 없음'
NYQ_FRAC_OK = 0.95     # 컷오프가 나이퀴스트의 이만큼 이상이면 전대역
BRICKWALL_SLOPE = -400.0   # dB/kHz. 이보다 가파르면 코덱


def average_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """곡 전체에 뿌린 창들의 평균 파워 스펙트럼. 반환 (주파수, dB(피크 정규화), sr)."""
    x, sr = sf.read(str(path), always_2d=True)
    mono = x.mean(axis=1)
    if len(mono) < N_FFT * 2:
        raise ValueError("파일이 너무 짧다")

    starts = np.linspace(0, len(mono) - N_FFT - 1, N_WINDOWS).astype(int)
    win = np.hanning(N_FFT)
    acc = np.zeros(N_FFT // 2 + 1)
    for i in starts:
        acc += np.abs(np.fft.rfft(mono[i:i + N_FFT] * win)) ** 2
    acc /= len(starts)

    freq = np.fft.rfftfreq(N_FFT, 1 / sr)
    db = 10 * np.log10(acc + 1e-30)
    return freq, db - db.max(), sr


def analyse(path: Path) -> dict:
    freq, db, sr = average_spectrum(path)
    nyquist = sr / 2

    above = np.where(db > FLOOR_DB)[0]
    cutoff = float(freq[above[-1]]) if len(above) else 0.0

    # 컷오프 직전 2 kHz에서 가장 가파른 기울기
    band = (freq > cutoff - 2000) & (freq <= cutoff)
    slope = (
        float(np.gradient(db[band], freq[band] / 1000).min())
        if band.sum() > 5 else 0.0
    )

    if path.suffix.lower() in LOSSY_EXT:
        verdict, detail = "손실", "컨테이너 자체가 손실 압축이다"
    elif cutoff >= NYQ_FRAC_OK * nyquist:
        verdict, detail = "무손실", "나이퀴스트까지 내용이 있다"
    elif slope <= BRICKWALL_SLOPE:
        verdict, detail = (
            "손실 의심",
            f"{cutoff / 1000:.1f} kHz 절벽. 자연 감쇠가 만들 수 없는 기울기다",
        )
    else:
        verdict, detail = (
            "주의",
            f"{cutoff / 1000:.1f} kHz에서 완만히 잦아든다 — "
            "아날로그 소스나 업샘플로 보인다. 코덱 절벽은 아니다",
        )

    return {
        "file": path.name,
        "sample_rate": sr,
        "cutoff_hz": cutoff,
        "cutoff_frac_nyquist": cutoff / nyquist,
        "slope_db_per_khz": slope,
        "verdict": verdict,
        "detail": detail,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    args = [Path(a) for a in sys.argv[1:]]
    paths = args or sorted(
        p
        for d in ("target", "control", "ltm")
        for p in (ROOT / "audio" / d).iterdir()
        if p.suffix.lower() in AUDIO_EXT | LOSSY_EXT
    )
    if not paths:
        print("오디오 없음.")
        return

    results = []
    for p in paths:
        try:
            r = analyse(p)
        except Exception as e:
            print(f"[실패] {p.name}: {e}", file=sys.stderr)
            continue
        results.append(r)
        print(
            f"{r['verdict']:>6}  {r['cutoff_hz'] / 1000:5.1f} kHz "
            f"({r['cutoff_frac_nyquist']:4.0%} 나이퀴스트)  "
            f"{r['slope_db_per_khz']:7.0f} dB/kHz   {r['file']}"
        )
        print(f"        └ {r['detail']}")

    bad = [r for r in results if r["verdict"] in ("손실", "손실 의심")]
    if bad:
        # 잘린 밴드를 죽은 채로 두면 유사도가 오염된다. 전 트랙을 최저
        # 컷오프에서 잘라야 죽은 밴드가 사라지고 비교가 대칭이 된다.
        fmax = min(r["cutoff_hz"] for r in results)
        print(f"\n손실 의심 {len(bad)}건. 대조군으로 쓰려면 조건이 붙는다.")
        print(f"  D1에서 모든 트랙 mel fmax ≤ {fmax / 1000:.1f} kHz "
              f"(가장 낮은 컷오프에 맞춘다)")
        print("  본 파이프라인에서는 자르지 않는다 — D1 한정 설정이다.")
    else:
        print("\n전부 무손실 소스로 보인다. fmax 제한 불필요.")


if __name__ == "__main__":
    main()
