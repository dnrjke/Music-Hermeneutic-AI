"""§8-n — **언급 규칙 + 검증 과제.** 선언은 커밋 `bb5e7e2`에 잠겨 있다.

## 이 파일이 §8-a와 다른 점

§8-a는 **사전 선언된 분절기**를 만들었다 — `B` 봉우리 상위 6개로 분할. `K_seg`가
그 증거이고, 개수를 고정하는 순간 **가변 구간이 죽었다** ([L-41]).

여기서는 **분절기가 없다.** 축들이 각자 문턱을 넘는 순간을 내고, 그것을 1마디로
병합한 것이 **언급**이며, **언급 사이 간격이 구간**이다. 개수도 크기도 **파생**된다.

## 손으로 고른 값이 없다

    문턱(주)    Otsu — 변화 분포를 두 무리로 가장 잘 가르는 값. **자유 파라미터 0개**
    강도 등급   A 1 `z` (절대) · C 2 `u_bar` (마디 전이 배수). **둘 다 싣는다** ([R-23])
    병합 창     1마디 — 격자에서 온다 ([R-09]). 새 자유도가 아니다
    변화 곡선   `|중앙(뒤 1.5 s) − 중앙(앞 1.5 s)|`. §8-c/d/e/j/m과 같은 정의

§8-l이 **트랙 내부 대리본으로는 문턱을 못 받는다**를 실측했고([L-42]),
§8-m이 위 넷을 재서 정했다. **실측 위에 선다.**

## 밀도는 시간축 위에서만 쓴다 ([R-26])

*"이 곡의 언급 밀도는 8.4/분"*은 판단할 게 없다. **언급 간격을 Otsu로 갈라
「옅은 구간 / 짙은 구간」을 내고, 그 자리에서 발화한 축을 함께 적는다.**

용법:

    python src/mentions.py                # 언급 생성 + AR 채점 + 보고문
    python src/mentions.py --report-only  # 이미 만든 json에서 보고문만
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
import predictor_score as ps      # noqa: E402
import segmenter_compare as sc    # noqa: E402
import threshold_survey as thsv   # noqa: E402
import transient_intrinsic as ti  # noqa: E402
import legend as lg               # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

ACCOUNTING = ["B", "H_w", "new_mass"]
ABS_LEVEL = 1.0        # 강도 등급 A. §8-m에서 2z는 커버리지가 무너져 뺐다
BAR_LEVEL = 2.0        # 강도 등급 C
N_REF = 3              # 참조 상위 몇 개
N_NULL = 2000          # AR 균등 배치 null
SEED = 20260801
LENS = cit.LENS


# ─────────────────────────────────────────────────────────── 언급

def axis_fires(z, times, fps, edges) -> dict:
    """한 축의 발화 시각 + 세 문턱. **어느 문턱까지 넘었는지**를 남긴다."""
    curve = sc.change_curve(z, fps)
    ub = thsv.bar_unit(z, times, edges)
    thr = {"otsu": float(thsv.otsu(curve)), "abs": ABS_LEVEL,
           "bar": (float(BAR_LEVEL * ub) if np.isfinite(ub) else float("inf"))}
    out = {"thresholds": {k: round(v, 5) for k, v in thr.items()},
           "u_bar": (None if not np.isfinite(ub) else round(float(ub), 5))}
    m = curve > thr["otsu"]
    idx = np.flatnonzero(m)
    out["fire_times"] = times[idx]
    out["fire_values"] = curve[idx]
    out["grade"] = np.stack([curve[idx] > thr["otsu"],
                             curve[idx] > thr["abs"],
                             curve[idx] > thr["bar"]], axis=1) if len(idx) else \
        np.zeros((0, 3), dtype=bool)
    return out


def build_mentions(per_axis: dict, bar_s: float, span: float) -> list[dict]:
    """전 축의 발화를 **1마디 창으로 병합.** 한 언급 = 그 창에서 발화한 축 집합."""
    rows = []
    for nm, a in per_axis.items():
        for t, v, g in zip(a["fire_times"], a["fire_values"], a["grade"]):
            rows.append((float(t), nm, float(v), g))
    rows.sort(key=lambda r: r[0])
    out: list[dict] = []
    for t, nm, v, g in rows:
        if out and t - out[-1]["t0"] < bar_s:
            m = out[-1]
        else:
            m = {"t0": t, "axes": {}, "n_axes": 0}
            out.append(m)
        prev = m["axes"].get(nm)
        if prev is None or v > prev["change"]:
            m["axes"][nm] = {"change": round(v, 4),
                             "grade": ["otsu", "abs", "bar"],
                             "passed": [k for k, ok in
                                        zip(("otsu", "abs", "bar"), g) if ok]}
    for m in out:
        m["n_axes"] = len(m["axes"])
        m["t"] = round(m.pop("t0"), 2)
        # **강도 등급** = 그 언급에서 어느 문턱까지 넘은 축이 있는가
        p = {k for a in m["axes"].values() for k in a["passed"]}
        m["strength"] = [k for k in ("otsu", "abs", "bar") if k in p]
    return out


def density_regimes(mt: np.ndarray, span: float) -> dict:
    """**[R-26]** — 밀도를 시간축 위에서. 간격을 Otsu로 갈라 옅은/짙은 구간을 낸다.

    트랙 일괄 밀도를 쓰지 않는다. *"이 곡의 언급 밀도는 N/분"*은 판단할 게 없다.
    """
    if len(mt) < 4:
        return {"undecidable": "언급이 4건 미만이라 밀도 서술을 못 만든다"}
    gaps = np.diff(np.concatenate([[0.0], mt, [span]]))
    thr = float(thsv.otsu(gaps))
    dense = gaps <= thr                      # 짧은 간격 = 짙다
    pts = np.concatenate([[0.0], mt, [span]])
    regimes, i = [], 0
    while i < len(dense):
        j = i
        while j + 1 < len(dense) and dense[j + 1] == dense[i]:
            j += 1
        regimes.append({"t0": round(float(pts[i]), 1),
                        "t1": round(float(pts[j + 1]), 1),
                        "kind": "짙다" if dense[i] else "옅다",
                        "n_gaps": int(j - i + 1),
                        "mean_gap_s": round(float(gaps[i:j + 1].mean()), 2)})
        i = j + 1
    return {"gap_otsu_s": round(thr, 2), "regimes": regimes}


def references(cv: dict, s, mt: np.ndarray) -> list[dict]:
    """언급 시각에서 `w_τ` 상위 k가 **어느 과거**를 가리키는가. 타임코드로 낸다."""
    if cv is None:
        return [{} for _ in mt]
    tk_t, tk_w = ps.topk_times({"topk_idx": cv["topk"]["idx"],
                                "topk_w": cv["topk"]["w"], "unit_edges": s.edges})
    q_t = np.asarray(cv["times"], dtype=float)
    out = []
    for t in mt:
        k = int(np.argmin(np.abs(q_t - t)))
        w = tk_w[k].astype(np.float64)
        tot = w.sum()
        if tot <= 1e-12:
            out.append({})
            continue
        wn = w / tot
        o = np.argsort(-wn)[:N_REF]
        out.append({"top": [{"t": round(float(tk_t[k][j]), 1),
                             "share": round(float(wn[j]), 3)}
                            for j in o if tk_t[k][j] >= 0],
                    "topk_coverage": round(float(tot), 3),
                    "query_t": round(float(q_t[k]), 2)})
    return out


# ─────────────────────────────────────────────────────────── 예측 AR

def score_ar(mt: np.ndarray, span: float, rng) -> dict:
    """AR — **언급 간격이 균등하지 않은가.** 균등하면 §8-a를 다른 이름으로 만든 것.

    바닥은 **같은 개수의 균등 배치**가 아니라 **같은 개수의 무작위 배치**다 —
    완전 균등은 변동계수 0이라 비교가 자명하다. 무작위 배치가 진짜 바닥이다.
    """
    n = len(mt)
    if n < 4:
        return {"undecidable": "언급이 4건 미만이다 [D-19]", "n": n}
    def cv_of(t):
        g = np.diff(np.concatenate([[0.0], np.sort(t), [span]]))
        return float(np.std(g) / max(np.mean(g), 1e-9))
    obs = cv_of(mt)
    null = np.array([cv_of(rng.uniform(0, span, n)) for _ in range(N_NULL)])
    p95 = float(np.percentile(null, 95))
    return {"n_mentions": n, "interval_cv": round(obs, 4),
            "null_p95": round(p95, 4), "null_median": round(float(np.median(null)), 4),
            "p": round(float((null >= obs).mean()), 4),
            "rule": "언급 간격 변동계수가 같은 개수 무작위 배치 p95 초과",
            "verdict": "성립" if obs > p95 else "불성립 — 간격이 무작위 배치와 구별 안 된다"}


# ─────────────────────────────────────────────────────────── 실행

def run_track(p: Path, device: str, rng) -> dict:
    bars = mr.build_track(p, device=device, scales=["bar"]).get("bar")
    fr = mr.build_track(p, device=device, scales=["frame"]).get("frame")
    if bars is None or fr is None:
        return {"skipped": "단위가 모자라다"}
    times = np.asarray(fr.times, dtype=float)
    fps = 1.0 / float(np.median(np.diff(times)))
    # ⚠ 프레임 시각이 마디 격자 끝을 넘어간다 — 격자는 마지막 다운비트에서
    #   끝나고 오디오는 더 간다. span을 격자에서 받으면 언급 시각이 span을
    #   넘어 밀도 구간이 뒤집힌다(실제로 그랬다). **프레임 축에서 받는다.**
    bar_s, span = float(bars.unit_s), float(times[-1])

    per_axis: dict = {}
    for i, nm in enumerate(fr.names):
        z = ti._z(np.asarray(fr.X[:, i], dtype=np.float64))
        per_axis[nm] = axis_fires(z, times, fps, bars.edges)

    # ── 회계 축 + 참조용 상위 k
    cv = cit.curves(fr, cand_mask=~pred.degenerate_units(fr),
                    lag=max(int(fr.m_units), pred.K_CONTEXT))
    st = pred.setup(fr, cand_mask=~pred.degenerate_units(fr),
                    lag=max(int(fr.m_units), pred.K_CONTEXT))
    if st is not None:
        eng = pred.Engine(st, [LENS])
        cal = pred.calibrate(eng)
        r = pred.run(eng, {LENS: cal["lens"][LENS]}, keep_topk=False)
        qt = np.asarray(r["times"], dtype=float)
        qfps = 1.0 / float(np.median(np.diff(qt)))
        for nm in ACCOUNTING:
            v = np.asarray(r["curves"][LENS][nm], dtype=np.float64)
            ok = np.isfinite(v)
            if ok.sum() < 100:
                continue
            per_axis[nm] = axis_fires(ti._z(v[ok]), qt[ok], qfps, bars.edges)
        del eng, cal, r

    mentions = build_mentions(per_axis, bar_s, span)
    mt = np.array([m["t"] for m in mentions], dtype=float)
    for m, ref in zip(mentions, references(cv, fr, mt)):
        m["reference"] = ref
    return {"span_s": round(span, 2), "bar_s": round(bar_s, 3),
            "n_mentions": len(mentions),
            "thresholds": {nm: a["thresholds"] for nm, a in per_axis.items()},
            "u_bar": {nm: a["u_bar"] for nm, a in per_axis.items()},
            "mentions": mentions,
            "density": density_regimes(mt, span),
            "AR": score_ar(mt, span, rng)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-n 언급 규칙")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="mentions.json")
    args = ap.parse_args()

    print("§8-n — 언급 규칙. 선언은 커밋 bb5e7e2에 잠겨 있다\n")
    print("⚠ **분절기가 없다.** 언급 사이 간격이 구간이고 개수·크기가 파생된다")
    print("⚠ 문턱은 Otsu(자유 파라미터 0개). A 1z · C 2u_bar를 강도 등급으로 나란히")
    print("⚠ 밀도는 **시간축 위에서만** 쓴다 ([R-26])\n")

    rng = np.random.default_rng(SEED)
    doc: dict = {"declared_commit": "bb5e7e2", "abs_level": ABS_LEVEL,
                 "bar_level": BAR_LEVEL, "accounting": ACCOUNTING,
                 "lens": LENS, "track": {}}
    for p in mr.target_paths(None):
        r = run_track(p, args.device, rng)
        doc["track"][p.stem] = r
        if "mentions" not in r:
            print(f"▸ {p.stem[:30]:32}{r.get('skipped')}")
            continue
        ar = r["AR"]
        print(f"▸ {p.stem[:30]:32}언급 {r['n_mentions']:3d}건 · "
              f"{r['span_s']/60:.1f}분")
        d = r["density"]
        if "regimes" in d:
            seq = " · ".join(f"{g['t0']:.0f}–{g['t1']:.0f}s {g['kind']}"
                             for g in d["regimes"][:6])
            print(f"   밀도(시간축): {seq}"
                  + ("  …" if len(d["regimes"]) > 6 else ""))
        if "verdict" in ar:
            print(f"   AR 간격 변동계수 {ar['interval_cv']:.3f} vs 무작위 배치 "
                  f"p95 {ar['null_p95']:.3f} (p={ar['p']:.4f}) → **{ar['verdict']}**")

    ok = [r["AR"] for r in doc["track"].values() if "AR" in r and "verdict" in r["AR"]]
    n_ok = sum(a["verdict"] == "성립" for a in ok)
    doc["AR_overall"] = {"n_pass": n_ok, "n": len(ok),
                         "verdict": "성립" if ok and n_ok == len(ok) else "불성립"}
    print(f"\n━━ AR (계기) — {n_ok}/{len(ok)} → **{doc['AR_overall']['verdict']}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"→ out/{args.json}")


if __name__ == "__main__":
    main()
