"""소스 판별 — 무손실 컨테이너인가, 무손실 소스인가.

wav도 FLAC도 무손실 컨테이너지만 **무손실 소스를 뜻하지는 않는다.**
mp3를 FLAC으로 인코딩하면 코덱이 잘라낸 브릭월이 그대로 보존된다.
flac→wav 디코딩은 비트 단위로 동일하므로 변환 과정은 무관하다.

## 무엇을 재는가

**밴드가 시간에 따라 변하는가.** 코덱이 버린 대역은 음악을 따라가지 않는
상수(디더·노이즈 플로어)가 되고, 살아 있는 대역은 음악을 따라 오르내린다.

이게 D1에 직접 해로운 성질 **그 자체**다. 상수 밴드는 모든 프레임에서 같은
값이라, 프레임별 L2 정규화를 거치면 모든 프레임 벡터에 동일 성분으로 들어가
**프레임 간 코사인 유사도를 인위적으로 올린다.** 즉 D1이 잡으려는 hub 인공물을
대조군이 스스로 만들어 내고, 대조군이 뭉치면 "코드 탓"으로 오판하게 된다.

## 왜 컷오프 위치로는 안 되는가

평균 스펙트럼의 컷오프만 보면 오경보가 난다. 솔로 피아노는 8 kHz 위가 원래
조용하고, 클래식 녹음은 피크가 중역 총주라 상단 전체가 낮게 깔린다. 실제로
Mozart CD가 그 이유로 한 번 오분류됐다 — 20.8 kHz에서 잘린 것처럼 보였지만
나이퀴스트까지 내용이 이어지고 있었다.

시간축 변동은 그 함정이 없다. 절대 레벨이 낮아도 변하기만 하면 살아 있다.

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
N_WINDOWS = 300        # 곡 전체에 고르게 뿌린다. 한 구간만 보면 편향된다
BAND_HZ = 1000.0       # 이 폭으로 묶어서 밴드별 시간 변동을 본다
LIVE_STD_DB = 3.0      # 시간축 dB 표준편차가 이 미만이면 죽은 밴드
                       # 실측 분리: 살아 있으면 ≥ 4.8, 죽었으면 ≤ 2.7
NYQ_FRAC_OK = 0.90     # 살아 있는 대역이 나이퀴스트의 이만큼이면 전대역
BRICKWALL_SLOPE = -400.0   # dB/kHz. 죽은 지점의 기울기가 이보다 가파르면 코덱


def band_activity(path: Path) -> dict:
    """밴드별 시간축 변동 + 원해상도 평균 스펙트럼.

    필요한 창만 seek해서 읽는다. 전체를 올리면 CD 한 장짜리 이미지(78분)에서
    수 GB가 되어 터진다.

    변동은 1 kHz 밴드로 묶어서 보고(빈 단위는 잡음이 심하다), **기울기는
    원해상도에서 잰다** — 밴드로 뭉개면 절벽이 완만해 보인다.
    """
    with sf.SoundFile(str(path)) as f:
        sr, total = f.samplerate, len(f)
        if total < N_FFT * 2:
            raise ValueError("파일이 너무 짧다")

        win = np.hanning(N_FFT)
        spectra = []
        for i in np.linspace(0, total - N_FFT - 1, N_WINDOWS).astype(int):
            f.seek(int(i))
            block = f.read(N_FFT, dtype="float64", always_2d=True).mean(axis=1)
            if len(block) == N_FFT:
                spectra.append(np.abs(np.fft.rfft(block * win)) ** 2)

    power = np.asarray(spectra)                      # (창, 빈)
    freq = np.fft.rfftfreq(N_FFT, 1 / sr)
    nyquist = sr / 2

    # 바닥값은 피크 대비로 잡는다. 절대 상수(1e-30)를 쓰면 나이퀴스트 근처에서
    # 파워가 0으로 언더플로할 때 -300 dB가 튀어나와 가짜 변동을 만든다.
    eps = power.max() * 1e-12

    centers, means, stds = [], [], []
    for lo in np.arange(0.0, nyquist, BAND_HZ):
        # 나이퀴스트를 걸치는 밴드는 버린다. 안티에일리어싱 필터 전이대라
        # 소재 성질이 아니라 필터 모양을 재게 된다.
        if lo + BAND_HZ > nyquist * 0.98:
            break
        sel = (freq >= lo) & (freq < lo + BAND_HZ)
        if sel.sum() < 2:
            continue
        per_window_db = 10 * np.log10(power[:, sel].mean(axis=1) + eps)
        centers.append(lo + BAND_HZ / 2)
        means.append(per_window_db.mean())
        stds.append(per_window_db.std())

    means = np.asarray(means)
    fine_db = 10 * np.log10(power.mean(axis=0) + eps)
    return {
        "centers": np.asarray(centers),
        "band_mean_db": means - means.max(),
        "band_std_db": np.asarray(stds),
        "fine_freq": freq,
        "fine_db": fine_db - fine_db.max(),
        "sr": sr,
    }


def analyse(path: Path) -> dict:
    a = band_activity(path)
    sr = a["sr"]
    nyquist = sr / 2

    live = np.where(a["band_std_db"] >= LIVE_STD_DB)[0]
    live_bw = float(a["centers"][live[-1]] + BAND_HZ / 2) if len(live) else 0.0
    frac = live_bw / nyquist

    # 죽기 직전 2 kHz에서 평균 스펙트럼이 얼마나 가파른가 (코덱 절벽 여부).
    # 원해상도로 잰다 — 1 kHz 밴드로 뭉개면 -1956 dB/kHz가 -25쯤으로 보인다.
    ff, fd = a["fine_freq"], a["fine_db"]
    near = (ff > live_bw - 2000) & (ff <= live_bw + 1000)
    slope = (
        float(np.gradient(fd[near], ff[near] / 1000).min())
        if near.sum() > 5 else 0.0
    )

    if path.suffix.lower() in LOSSY_EXT:
        verdict, detail = "손실", "컨테이너 자체가 손실 압축이다"
    elif frac >= NYQ_FRAC_OK:
        verdict, detail = "무손실", f"{live_bw / 1000:.1f} kHz까지 살아 있다"
    elif slope <= BRICKWALL_SLOPE:
        verdict, detail = (
            "손실 의심",
            f"{live_bw / 1000:.1f} kHz 위가 상수이고 그 지점이 절벽이다 "
            f"({slope:.0f} dB/kHz). 코덱이 버린 대역으로 보인다",
        )
    else:
        verdict, detail = (
            "주의",
            f"{live_bw / 1000:.1f} kHz 위가 거의 변하지 않는다. 완만히 잦아들므로 "
            "코덱 절벽은 아니고 아날로그 소스나 업샘플로 보인다",
        )

    return {
        "file": path.name,
        "sample_rate": sr,
        "live_bandwidth_hz": live_bw,
        "live_frac_nyquist": frac,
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
            f"{r['verdict']:>6}  살아있는 대역 {r['live_bandwidth_hz'] / 1000:5.1f} kHz "
            f"({r['live_frac_nyquist']:4.0%} 나이퀴스트)   {r['file']}"
        )
        print(f"        └ {r['detail']}")

    bad = [r for r in results if r["verdict"] in ("손실", "손실 의심")]
    if bad:
        # 죽은 밴드를 남겨 두면 유사도가 오염된다. 전 트랙을 가장 좁은 대역에
        # 맞춰 잘라야 죽은 밴드가 사라지고 비교가 대칭이 된다.
        fmax = min(r["live_bandwidth_hz"] for r in results)
        print(f"\n손실 의심 {len(bad)}건. 대조군으로 쓰려면 조건이 붙는다.")
        print(f"  D1에서 모든 트랙 mel fmax ≤ {fmax / 1000:.1f} kHz "
              f"(가장 좁은 대역에 맞춘다)")
        print("  본 파이프라인에서는 자르지 않는다 — D1 한정 설정이다.")
    else:
        print("\n전부 무손실 소스로 보인다. fmax 제한 불필요.")


if __name__ == "__main__":
    main()
