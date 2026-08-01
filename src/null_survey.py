"""§8-l 조사 — **축 × null 표.** 어느 null이 어느 축에서 정보를 주는가.

**조사이지 채점이 아니다** ([D-25]). 사전 등록 예측이 없다.

## 왜 실측인가

언급 규칙의 문턱을 손으로 고르면 [D-21]이다. surrogate에서 받으면 자유
파라미터는 없어지는데, **「어느 null인가」가 개수를 정한다** — `K_seg`가 뒷문으로
돌아온다. **어느 null이 어느 축에서 쓸 만한지는 담론으로 못 정한다** ([R-25]).

## 무엇을 재는가 — 칸마다 셋 ([D-18] 순서)

    ① 항등원인가      null의 변화 분포가 실제와 같으면 그 null은 아무것도 안 지운다
                     ([L-19]가 물린 자리 — 위상 무작위화 × ACF)
    ② 인공물을 만드나  블록 셔플은 **이음매에서 변화점을 스스로 만든다**.
                     우리가 재려는 양을 null이 생성하면 그 칸은 못 쓴다
    ③ 발화 개수       실제 곡선이 null p95를 넘는 순간 수(1마디 병합 후).
                     **0개거나 거의 전부면 그 칸은 무정보다** ([L-30])

## 축은 두 계열이고 지시대상을 얻는 방식이 다르다

    좌표 축   특징 20종        인증에서 지시대상을 얻는다 ([M-38] [D-23])
    회계 축   B · H_w · new_mass   정의가 곧 연산적 지시대상이다 ([L-01])

**[R-23]대로 축을 단일화하지 않는다.** 표를 내고 무정보 칸만 뺀다.

용법:

    python src/null_survey.py
    python src/null_survey.py --n-real 10 --track 09
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import citation as cit            # noqa: E402
import multirate as mr            # noqa: E402
import predictor as pred          # noqa: E402
import segmenter_compare as sc    # noqa: E402
import transient_intrinsic as ti  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

ACCOUNTING = ["B", "H_w", "new_mass"]
NULLS = ["frame_perm", "block_shuffle", "circular_shift", "phase_rand_series"]
N_REAL = 20                 # null 실현 수
SEED = 20260801
LENS = cit.LENS


def make_null(x: np.ndarray, kind: str, block: int, rng) -> np.ndarray:
    """네 가지 null. **무엇을 보존하고 무엇을 파괴하는지 표에 적는다.**"""
    if kind == "frame_perm":
        # 주변분포 보존 · 시간 구조 **완전** 파괴 (자기상관까지)
        return rng.permutation(x)
    if kind == "block_shuffle":
        # 블록 안 구조 보존 · 블록 간 순서 파괴. ⚠ **이음매를 만든다**
        n = (len(x) // block) * block
        b = x[:n].reshape(-1, block)
        return np.concatenate([rng.permutation(b).ravel(), x[n:]])
    if kind == "circular_shift":
        # 분포·자기상관 **완전 보존** · 정렬만 파괴 → 항등원 위험이 가장 크다
        return np.roll(x, int(rng.integers(1, max(2, len(x)))))
    if kind == "phase_rand_series":
        # 파워 스펙트럼(=자기상관) 보존 · 위상 파괴
        F = np.fft.rfft(x - x.mean())
        ph = rng.uniform(0, 2 * np.pi, len(F))
        ph[0] = 0.0
        return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(x)) + x.mean()
    raise ValueError(kind)


def survey_axis(x: np.ndarray, fps: float, block: int, bar_s: float,
                n_real: int, rng) -> dict:
    """한 축 × 네 null. 실제 변화 곡선과 null 변화 분포를 견준다."""
    z = ti._z(np.asarray(x, dtype=np.float64))
    real = sc.change_curve(z, fps)
    out: dict = {"real_median_change": round(float(np.median(real)), 5),
                 "real_p95_change": round(float(np.percentile(real, 95)), 5),
                 "null": {}}
    merge = max(1, int(round(bar_s * fps)))
    for kind in NULLS:
        vals, seam, off = [], [], []
        for _ in range(n_real):
            y = make_null(z, kind, block, rng)
            c = sc.change_curve(y, fps)
            vals.append(c)
            if kind == "block_shuffle":
                idx = np.arange(len(c))
                m = (idx % block) < max(1, int(0.1 * block))    # 이음매 근방
                seam.append(float(np.median(c[m])))
                off.append(float(np.median(c[~m])))
        v = np.concatenate(vals)
        thr = float(np.percentile(v, 95))
        # ── ③ 발화 개수 — 1마디 창으로 병합한다
        fire = real > thr
        n_fire = 0
        i = 0
        while i < len(fire):
            if fire[i]:
                n_fire += 1
                i += merge
            else:
                i += 1
        rec = {"null_median_change": round(float(np.median(v)), 5),
               "threshold_p95": round(thr, 5),
               # ① 항등원 지표 — 1에 가까우면 null이 아무것도 안 지웠다
               "identity_ratio": round(float(np.median(v) /
                                             max(np.median(real), 1e-12)), 3),
               "n_fire": int(n_fire),
               "fire_rate_per_min": round(n_fire / (len(real) / fps / 60.0), 2)}
        if kind == "block_shuffle":
            rec["seam_median"] = round(float(np.median(seam)), 5)
            rec["offseam_median"] = round(float(np.median(off)), 5)
            # ② 인공물 지표 — 1보다 크면 null이 이음매에서 변화점을 만든다
            rec["seam_artifact"] = round(
                float(np.median(seam) / max(np.median(off), 1e-12)), 3)
        out["null"][kind] = rec
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-l 축 × null 조사")
    ap.add_argument("--track")
    ap.add_argument("--n-real", type=int, default=N_REAL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="null_survey.json")
    args = ap.parse_args()

    print("§8-l — 축 × null 조사. **조사이지 채점이 아니다** ([D-25])\n")
    print("⚠ 무정보 칸을 빼는 것은 [D-21]에 안 걸린다 — 0개나 전부면 공허하다 [L-30]")
    print("⚠ null마다 보존/파괴하는 것이 다르다. **하나를 고르지 않는다** ([R-23])\n")

    rng = np.random.default_rng(SEED)
    doc: dict = {"nulls": NULLS, "n_real": args.n_real, "lens": LENS,
                 "note": "조사. 사전 등록 예측 없음 [D-25]",
                 "null_semantics": {
                     "frame_perm": "주변분포 보존 · 시간 구조 완전 파괴",
                     "block_shuffle": "블록 안 보존 · 블록 간 파괴. ⚠ 이음매 인공물",
                     "circular_shift": "분포·자기상관 완전 보존 · 정렬만 파괴",
                     "phase_rand_series": "파워 스펙트럼 보존 · 위상 파괴"},
                 "track": {}}

    for p in mr.target_paths(args.track):
        bars = mr.build_track(p, device=args.device, scales=["bar"]).get("bar")
        fr = mr.build_track(p, device=args.device, scales=["frame"]).get("frame")
        if bars is None or fr is None:
            continue
        fps = 1.0 / float(np.median(np.diff(fr.times)))
        bar_s = float(bars.unit_s)
        block = max(4, int(round(bar_s * fps)))
        rec: dict = {"bar_s": round(bar_s, 3), "block_frames": block, "axis": {}}

        print(f"▸ {p.stem[:34]:36}마디 {bar_s:.2f}s · 블록 {block} 프레임")
        # ── 좌표 축
        for i, nm in enumerate(fr.names):
            rec["axis"][nm] = {"family": "coordinate",
                               **survey_axis(fr.X[:, i], fps, block, bar_s,
                                             args.n_real, rng)}
        # ── 회계 축 — 예측기를 한 번 돌려 곡선을 받는다
        st = pred.setup(fr, cand_mask=~pred.degenerate_units(fr),
                        lag=max(int(fr.m_units), pred.K_CONTEXT))
        if st is not None:
            eng = pred.Engine(st, [LENS])
            cal = pred.calibrate(eng)
            r = pred.run(eng, {LENS: cal["lens"][LENS]}, keep_topk=False)
            c = r["curves"][LENS]
            qfps = 1.0 / float(np.median(np.diff(r["times"])))
            for nm in ACCOUNTING:
                v = np.asarray(c[nm], dtype=np.float64)
                v = v[np.isfinite(v)]
                if len(v) < 100:
                    continue
                rec["axis"][nm] = {"family": "accounting",
                                   **survey_axis(v, qfps, block, bar_s,
                                                 args.n_real, rng)}
            del eng, cal, r
        doc["track"][p.stem] = rec

        # ── 트랙 요약 — 발화율과 항등원 지표
        print(f"   {'축':16}" + "".join(f"{k[:10]:>13}" for k in NULLS))
        for nm, a in rec["axis"].items():
            row = "".join(
                f"{a['null'][k]['fire_rate_per_min']:6.1f}/{a['null'][k]['identity_ratio']:<6.2f}"
                for k in NULLS)
            fam = "회" if a["family"] == "accounting" else " "
            print(f" {fam} {nm:14}{row}")
        sa = [a["null"]["block_shuffle"].get("seam_artifact") for a in rec["axis"].values()]
        sa = [x for x in sa if x is not None]
        print(f"   블록 셔플 이음매 인공물 배율 중앙 {np.median(sa):.2f} "
              f"(1.0이면 인공물 없음)\n")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"→ out/{args.json}   (표기: 발화/분 · 항등원비)")


if __name__ == "__main__":
    main()
