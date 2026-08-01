"""§8-m 조사 — **문턱을 어떻게 정할 것인가.** 네 방식을 나란히 잰다.

**조사이지 채점이 아니다** ([D-25]). 사전 등록 예측이 없다.

## 배경

§8-l이 **트랙 내부 대리본으로는 변화점 문턱을 못 받는다**를 실측했다(넷 다
실패, [L-42]). 남은 길이 둘이었고 이 파일은 그중 첫째를 **여러 판본으로** 잰다.

## 네 방식 — 무엇이 문턱을 정하는가

    A 절대        문턱 = n `z`.  n은 **고르지 않고 훑는다** ([M-28] 패턴)
    B 분포 파생   문턱 = **Otsu** — 변화 분포를 두 무리로 가장 잘 가르는 값.
                  **자유 파라미터가 0개다**
    C 구조 파생   문턱 = n × `u_bar`.  `u_bar` = **마디 전이의 전형적 변화량**
                  (곡 내부에서 나온 단위. 웹의 `em`처럼 상대인데 절대처럼 쓴다)
    D 분위수      문턱 = 자기 곡선 p95. **퇴화 대조군** — 개수가 구조적으로 고정된다

**주석자 제안 (2026-08-01)**: *"`z`가 n만큼 변했다에서 **n을 곡 내부에서 파생**하면
어떤가 … 웹 프론트엔드에서 가변 단위를 써서 절대 단위와 유사한 결과를 보여주려는
것과 유사한 시도 … 고르는 게 아니라 비율이나 분포도 복합 비율에 따라 파생/구성되는
식으로 한다면 손으로 고르는 것에 대한 경계가 될 수도."* → **B와 C가 그 판본이다.**

## 무엇으로 가르는가 — 셋

    ① 가변성    트랙마다 발화 개수가 **다른가**. 고정되면 `K_seg` 재발이다 ([L-41])
    ② 커버리지  최장 무언급 구간 / 전체. 몰리면 §8-b가 죽은 그 병이다
    ③ 퇴화      D가 개수를 고정하는 것을 **보여서** ①의 기준을 세운다

용법:

    python src/threshold_survey.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import multirate as mr            # noqa: E402
import segmenter_compare as sc    # noqa: E402
import transient_intrinsic as ti  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

ABS_LEVELS = (0.25, 0.5, 1.0, 1.5, 2.0)      # A — 고르지 않고 훑는다
BAR_LEVELS = (1.0, 1.5, 2.0, 3.0)            # C — `u_bar` 배수
SEED = 20260801


def otsu(x: np.ndarray, bins: int = 256) -> float:
    """**자유 파라미터 0개.** 분포를 두 무리로 가장 잘 가르는 값.

    무리 간 분산을 최대화한다 — 문턱을 손으로 고르는 대신 **분포 형태가 정한다.**
    """
    h, e = np.histogram(x, bins=bins)
    c = 0.5 * (e[:-1] + e[1:])
    w = h.astype(np.float64) / max(h.sum(), 1)
    w0 = np.cumsum(w)
    m0 = np.cumsum(w * c)
    mt = m0[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        var_b = (mt * w0 - m0) ** 2 / (w0 * (1 - w0))
    var_b = np.nan_to_num(var_b, nan=-np.inf)
    return float(c[int(np.argmax(var_b))])


def bar_unit(z: np.ndarray, times: np.ndarray, edges: np.ndarray) -> float:
    """`u_bar` — **마디 전이의 전형적 변화량.** 곡 내부에서 나온 단위.

    이웃 마디의 중앙값 차이의 중앙값. 격자는 이미 비인과 컴포넌트로 선언돼
    있으므로([R-09]) **새 자유도가 아니다.** 웹의 `em`처럼 상대인데 절대처럼 쓴다.
    """
    med = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (times >= a) & (times < b)
        if m.sum() >= 3:
            med.append(float(np.median(z[m])))
    if len(med) < 3:
        return float("nan")
    return float(np.median(np.abs(np.diff(med))))


def fires(curve: np.ndarray, times: np.ndarray, thr: float,
          merge_s: float) -> tuple[int, float]:
    """문턱 초과 순간을 `merge_s` 창으로 병합. 개수와 **최장 무언급 구간 비율**."""
    if not np.isfinite(thr):
        return 0, 1.0
    idx = np.flatnonzero(curve > thr)
    if not len(idx):
        return 0, 1.0
    t = times[idx]
    keep = [t[0]]
    for x in t[1:]:
        if x - keep[-1] >= merge_s:
            keep.append(x)
    span = float(times[-1] - times[0])
    pts = np.array([times[0], *keep, times[-1]])
    return len(keep), float(np.max(np.diff(pts)) / max(span, 1e-9))


def run_axis(z: np.ndarray, times: np.ndarray, fps: float, edges: np.ndarray,
             merge_s: float) -> dict:
    curve = sc.change_curve(z, fps)
    minutes = float(times[-1] - times[0]) / 60.0
    ub = bar_unit(z, times, edges)
    out: dict = {"u_bar": (None if not np.isfinite(ub) else round(ub, 5)),
                 "curve_median": round(float(np.median(curve)), 5),
                 "scheme": {}}

    def rec(thr):
        n, gap = fires(curve, times, thr, merge_s)
        return {"threshold": round(float(thr), 5), "n_fire": n,
                "per_min": round(n / max(minutes, 1e-9), 2),
                "max_gap_rel": round(gap, 3)}

    out["scheme"]["A_absolute"] = {f"{v:g}z": rec(v) for v in ABS_LEVELS}
    out["scheme"]["B_otsu"] = {"otsu": rec(otsu(curve))}
    out["scheme"]["C_bar_unit"] = (
        {f"{v:g}u": rec(v * ub) for v in BAR_LEVELS} if np.isfinite(ub) else {})
    out["scheme"]["D_quantile"] = {"p95": rec(float(np.percentile(curve, 95)))}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-m 문턱 방식 조사")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="threshold_survey.json")
    args = ap.parse_args()

    print("§8-m — 문턱 방식 넷을 나란히. **조사이지 채점이 아니다** ([D-25])\n")
    print("⚠ A는 **고르지 않고 훑는다** ([M-28]). B는 자유 파라미터 0개.")
    print("   C는 곡 내부에서 단위를 파생한다. **D는 퇴화 대조군**이다\n")

    doc: dict = {"abs_levels": list(ABS_LEVELS), "bar_levels": list(BAR_LEVELS),
                 "note": "조사. 사전 등록 예측 없음 [D-25]", "track": {}}
    for p in mr.target_paths(None):
        bars = mr.build_track(p, device=args.device, scales=["bar"]).get("bar")
        fr = mr.build_track(p, device=args.device, scales=["frame"]).get("frame")
        if bars is None or fr is None:
            continue
        times = np.asarray(fr.times, dtype=float)
        fps = 1.0 / float(np.median(np.diff(times)))
        merge_s = float(bars.unit_s)
        rec = {"bar_s": round(merge_s, 3), "axis": {}}
        for i, nm in enumerate(fr.names):
            z = ti._z(np.asarray(fr.X[:, i], dtype=np.float64))
            rec["axis"][nm] = run_axis(z, times, fps, bars.edges, merge_s)
        doc["track"][p.stem] = rec
        print(f"▸ {p.stem[:34]:36}마디 {merge_s:.2f}s")

    # ── ① 가변성 · ② 커버리지 · ③ 퇴화
    print(f"\n{'방식':16}{'발화/분 중앙':>12}{'트랙간 CV':>11}{'최장무언급 중앙':>15}"
          f"{'0발화 칸':>9}")
    summary: dict = {}
    keys = [("A_absolute", f"{v:g}z") for v in ABS_LEVELS] \
        + [("B_otsu", "otsu")] \
        + [("C_bar_unit", f"{v:g}u") for v in BAR_LEVELS] \
        + [("D_quantile", "p95")]
    for sch, lv in keys:
        per_axis: dict = {}
        for tr, t in doc["track"].items():
            for nm, a in t["axis"].items():
                r = a["scheme"].get(sch, {}).get(lv)
                if r:
                    per_axis.setdefault(nm, []).append((r["per_min"], r["max_gap_rel"]))
        pm = [v for xs in per_axis.values() for v, _ in xs]
        gp = [g for xs in per_axis.values() for _, g in xs]
        # **트랙 간 변동계수** — 축마다 트랙 4개의 발화율이 얼마나 다른가.
        # 0에 가까우면 개수가 곡과 무관하게 고정된 것이다 ([L-41] 재발 신호)
        cv = [float(np.std(v) / max(np.mean(v), 1e-9))
              for v in ([x for x, _ in xs] for xs in per_axis.values()) if len(v) > 1]
        summary[f"{sch}:{lv}"] = {
            "per_min_median": round(float(np.median(pm)), 2) if pm else None,
            "across_track_cv_median": round(float(np.median(cv)), 3) if cv else None,
            "max_gap_rel_median": round(float(np.median(gp)), 3) if gp else None,
            "n_zero_cells": int(sum(v == 0 for v in pm)), "n_cells": len(pm)}
        s = summary[f"{sch}:{lv}"]
        print(f"{sch.split('_')[0]+' '+lv:16}{s['per_min_median']:12.2f}"
              f"{s['across_track_cv_median']:11.3f}{s['max_gap_rel_median']:15.3f}"
              f"{s['n_zero_cells']:5d}/{s['n_cells']:<4d}")
    doc["summary"] = summary

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")
    print("   **트랙간 CV가 0에 가까우면 개수가 곡과 무관하게 고정된 것이다** [L-41]")


if __name__ == "__main__":
    main()
