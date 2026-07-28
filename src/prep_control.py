"""대조 트랙 전처리 — 리드인·런아웃 잘라내고 D1 표준 레이트로 맞춘다.

LP 한 면을 통째로 받은 파일은 그대로 못 쓴다. 앞뒤에 음악이 아닌 구간(리드인
잡음, 런아웃 그루브)이 붙어 있고, 아카이브 립은 대개 96 kHz다.

## 왜 곡 단위로 자르지 않는가

**D1의 단위는 곡이 아니라 고정 길이 창이다.** 창 하나는 그 안에서만 인과 마스킹을
걸어 독립적으로 분석되며 창끼리 아무것도 넘나들지 않는다. 그래서 한 파일에 여러
곡이 들어 있어도 통계가 오염되지 않는다.

반대로 곡 단위로 자르면 손해가 크다.

1. **곡이 창보다 짧아진다.** 평균율 프렐류드·푸가는 1~2분이라 120 s 기본 창에
   못 미치는 조각이 나온다. 전 트랙 공통 창은 D1 판정의 전제다 — 길이가 다르면
   긴 쪽이 구조적으로 더 뭉쳐 보인다(HANDOFF §4)
2. **자를 자리가 없는 소재가 있다.** 르네상스 합창 LP는 곡 사이가 잔향으로 이어져
   레벨이 노이즈 플로어까지 안 내려간다. 실측에서 23분 중 간극이 잡히지 않았다
3. **긴 파일 하나가 짧은 파일 여럿보다 낫다.** 창 위치 민감도를 재려면 트랙 하나에서
   창을 여러 개 떠야 한다(`hub_diagnosis --tile`). 23분이면 60 s 창 23개다

**대가**: 창 일부가 곡 경계를 걸친다. 그 창은 두 곡을 보므로 다양성이 실제보다
높게 나오고, 대조군을 "안 뭉치는" 쪽으로 낙관 편향시킨다. 창별 값을 전부 보고하므로
튀는 창은 눈에 띈다 — 판정에 쓰기 전에 그것부터 확인할 것.

## 레이트를 왜 맞추는가

96 kHz 파일을 그대로 D1에 넣으면 22 kHz 위 mel 밴드가 전부 노이즈 플로어 상수가
된다. 상수 밴드는 모든 프레임에 같은 성분으로 들어가 **프레임 간 코사인 유사도를
인위적으로 올린다** — `check_provenance.py`가 잡으려는 바로 그 인공물이고, 대조군이
스스로 만들면 "코드 탓" 오판을 유도한다.

원본은 `_source/`로 옮겨 보존한다. 여기서 만드는 것은 파생물이다.

사용:
  python src/prep_control.py audio/control/lp_*.flac --name "Bach WTC I - Martins"
  python src/prep_control.py <file> --dry-run          # 자를 지점만 보고
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent

TARGET_SR = 44100      # D1 세트 표준. hub_diagnosis가 이 레이트만 받는다
PROBE_S = 0.5          # 레벨 포락선 해상도
MED_S = 10.0           # 지속성 판정 창. 짧으면 런아웃 클릭에 속는다
ON_OFFSET_DB = 15.0    # 노이즈 플로어 위 이만큼을 음악으로 본다
MARGIN_S = 0.5         # 잘라낸 자리에 남기는 여유


def level_envelope(path: Path) -> tuple[np.ndarray, int]:
    """0.5 s RMS dB 포락선. 파일을 통짜로 올리지 않는다 (LP 한 면 = 수백 MB)."""
    info = sf.info(str(path))
    step = int(PROBE_S * info.samplerate)
    lv = []
    with sf.SoundFile(str(path)) as f:
        while True:
            x = f.read(step, always_2d=True, dtype="float32")
            if len(x) < step:
                break
            lv.append(20 * np.log10(np.sqrt((x.mean(axis=1) ** 2).mean()) + 1e-12))
    return np.array(lv), info.samplerate


def music_span(lv: np.ndarray) -> tuple[float, float, float]:
    """음악이 있는 구간 (시작 s, 끝 s, 노이즈 플로어 dB).

    **중앙값으로 지속성을 본다.** 순간값으로 판정하면 런아웃 그루브의 클릭·팝이
    임계를 넘어 "음악"으로 잡힌다 — 실측에서 그 때문에 끝이 1477 s로 나왔고
    실제 음악은 1381 s에서 끝났다.
    """
    floor = float(np.percentile(lv, 1))
    w = int(MED_S / PROBE_S)
    med = np.array([np.median(lv[max(0, i - w // 2): i + w // 2 + 1])
                    for i in range(len(lv))])
    on = np.flatnonzero(med > floor + ON_OFFSET_DB)
    if not len(on):
        raise ValueError("음악 구간을 못 찾았다 — 임계나 소재를 확인할 것")
    return on[0] * PROBE_S, (on[-1] + 1) * PROBE_S, floor


def convert(src: Path, dest: Path, start_s: float, end_s: float, sr_in: int) -> dict:
    """구간을 잘라 TARGET_SR로 변환해 쓴다. 리샘플은 soxr HQ."""
    import soxr

    a = max(0, int((start_s - MARGIN_S) * sr_in))
    b = int((end_s + MARGIN_S) * sr_in)
    x, _ = sf.read(str(src), start=a, frames=b - a, always_2d=True, dtype="float32")
    y = x if sr_in == TARGET_SR else soxr.resample(x, sr_in, TARGET_SR, quality="HQ")

    peak = float(np.max(np.abs(y)))
    if peak > 1.0:                     # 리샘플 오버슈트. 클리핑시키지 않는다
        y = y / peak * 0.999
    sf.write(str(dest), y, TARGET_SR, subtype="PCM_24")
    return {"peak": peak, "duration_s": len(y) / TARGET_SR}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="대조 트랙 전처리")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--name", help="출력 파일명(확장자 없이). 여러 개면 순서대로")
    ap.add_argument("--dry-run", action="store_true", help="자를 지점만 보고")
    args = ap.parse_args()

    src_dir = ROOT / "audio" / "control" / "_source"
    for path in [Path(p) for p in args.files]:
        lv, sr = level_envelope(path)
        start, end, floor = music_span(lv)
        peak = float(np.percentile(lv, 99))
        print(f"\n▸ {path.name}")
        print(f"  {sr} Hz / 전체 {len(lv) * PROBE_S:.0f} s")
        print(f"  노이즈 플로어 {floor:.1f} dB · 피크 {peak:.1f} dB · "
              f"동적범위 {peak - floor:.1f} dB")
        print(f"  음악 구간  {start:.1f} s ~ {end:.1f} s  = {(end - start) / 60:.2f} 분")
        print(f"  잘라낼 것  앞 {start:.1f} s · 뒤 {len(lv) * PROBE_S - end:.1f} s")
        print(f"  → 60 s 타일 {int((end - start) // 60)}개 확보")
        if args.dry_run:
            continue

        name = args.name or path.stem
        dest = ROOT / "audio" / "control" / f"{name}.flac"
        if dest.exists():
            print(f"  [건너뜀] 이미 있다: {dest.name}", file=sys.stderr)
            continue
        r = convert(path, dest, start, end, sr)
        print(f"  기록  {dest.name}  ({r['duration_s']:.1f} s @ {TARGET_SR} Hz)")
        if r["peak"] > 1.0:
            print(f"        리샘플 오버슈트 {20 * np.log10(r['peak']):.2f} dB — 정규화함")

        src_dir.mkdir(exist_ok=True)
        shutil.move(str(path), str(src_dir / path.name))
        print(f"  원본 보존  _source/{path.name}")


if __name__ == "__main__":
    main()
