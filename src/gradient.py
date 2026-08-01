"""§8-r — **트리거/귀속 분리 + 문턱 스윕.** 선언은 커밋 `6956790`에 잠겨 있다.

## 층을 나눈다

    트리거   회계 축 `B` · `H_w` · `new_mass`     [M-22] 정본 그대로
    귀속     그 마디에서 발화한 **좌표 축 전부**   [R-23] [R-26] — 하나도 안 줄인다
    기록     축별 발화 전체 보존                  §8-o ④안의 실질

§8-n은 좌표 20축을 전부 트리거로 승격시켜 [M-22]를 어겼다. **축을 줄이는 것과
역할을 나누는 것은 다르다.**

## 문턱은 스윕이다 — **고르지 않는다** ([R-27])

각 언급의 **강도 = 그것이 사라지는 사다리 칸**(생존 문턱)이다. 축들의 `max`가
아니므로 [L-43]의 `max` 함정이 정의상 없다. 읽는 깊이는 **독자가 고른다.**

용법:

    python src/gradient.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod      # noqa: E402
import citation as cit            # noqa: E402
import multirate as mr            # noqa: E402
import predictor as pred          # noqa: E402
import segmenter_compare as sc    # noqa: E402
import threshold_survey as thsv   # noqa: E402
import predictor_score as ps      # noqa: E402
import transient_intrinsic as ti  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

TRIGGER = ["B", "H_w", "new_mass"]            # [M-22]
LADDER = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)   # 선언에 잠긴 사다리
HUMAN_RATE = (4.6, 10.7)                      # 주석 사건 밀도 실측 (분당)
SATURATE = 0.80                               # 마디 상한의 이 비율 초과 = 포화
N_PERM = 2000
SEED = 20260801
LENS = cit.LENS


def curves_for(names: list[str], series: dict) -> dict:
    """축 이름 → (표준화 z, 시각, fps)."""
    out = {}
    for nm in names:
        z, t = series.get(nm, (None, None))
        if z is None:
            continue
        out[nm] = (z, t, 1.0 / float(np.median(np.diff(t))))
    return out


def sweep(trig: dict, bar_s: float, span: float) -> dict:
    """사다리 칸마다 언급을 만든다. **한 칸을 고르지 않는다.**"""
    ch = {nm: (sc.change_curve(z, fps), t) for nm, (z, t, fps) in trig.items()}
    per_level = {}
    for lv in LADDER:
        times = []
        for nm, (c, t) in ch.items():
            times.append(t[c > lv])
        allt = np.sort(np.concatenate(times)) if times else np.array([])
        keep = []
        for x in allt:
            if not keep or x - keep[-1] >= bar_s:
                keep.append(float(x))
        per_level[f"{lv:g}"] = np.asarray(keep)
    return per_level


def survival(per_level: dict, bar_s: float) -> list[dict]:
    """각 언급의 **생존 문턱** — 사다리를 올릴 때 사라지는 칸.

    낮은 칸의 언급을 기준으로 두고, 더 높은 칸에 **1마디 안에** 대응이 있으면
    살아남은 것으로 본다. `max` 함정이 없다 — 강도가 축의 최대가 아니라
    **그 언급 자신이 버티는 높이**다.
    """
    levels = [f"{lv:g}" for lv in LADDER]
    base = per_level[levels[0]]
    out = []
    for t in base:
        top = LADDER[0]
        for lv, key in zip(LADDER[1:], levels[1:]):
            m = per_level[key]
            if len(m) and np.min(np.abs(m - t)) < bar_s:
                top = lv
            else:
                break
        out.append({"t": round(float(t), 2), "survival": float(top)})
    return out


def references(cv: dict, s, mt: np.ndarray, bar_s: float,
               n_ref: int = 3) -> list[dict]:
    """**어느 과거를 불러왔나** — `w_τ` 상위 k를 타임코드로. [R-24]대로 공개한다.

    §9-a 선언이 언급 항목에 「참조」를 요구하는데 §8-r 구현이 빠뜨렸다.
    """
    if cv is None:
        return [{} for _ in mt]
    tk_t, tk_w = ps.topk_times({"topk_idx": cv["topk"]["idx"],
                                "topk_w": cv["topk"]["w"], "unit_edges": s.edges})
    q_t = np.asarray(cv["times"], dtype=float)
    out = []
    for x in mt:
        k = int(np.argmin(np.abs(q_t - x)))
        w = tk_w[k].astype(np.float64)
        tot = w.sum()
        if tot <= 1e-12:
            out.append({})
            continue
        wn = w / tot
        # ⚠ **덩어리로 묶는다** ([M-09]). 프레임 스케일은 이웃 프레임이 거의
        #    중복이라, 상위 k를 그냥 늘어놓으면 `0:29.4 · 0:29.5 · 0:29.5`처럼
        #    **한 군데를 세 번** 보여 준다 — 읽는 쪽이 "과거 세 곳"으로 오독한다.
        #    1마디 안의 후보를 한 덩어리로 합치고 몫을 더한다.
        ok = [(float(tk_t[k][j]), float(wn[j])) for j in range(len(wn))
              if tk_t[k][j] >= 0 and wn[j] > 0]
        ok.sort()
        blobs = []
        for tt, ww in ok:
            if blobs and tt - blobs[-1]["t1"] < bar_s:
                blobs[-1]["t1"] = tt
                blobs[-1]["share"] += ww
                if ww > blobs[-1]["_peak"]:
                    blobs[-1]["_peak"], blobs[-1]["t"] = ww, tt
            else:
                blobs.append({"t": tt, "t0": tt, "t1": tt, "share": ww, "_peak": ww})
        blobs.sort(key=lambda b: -b["share"])
        out.append({"top": [{"t": round(b["t"], 1),
                             "span": [round(b["t0"], 1), round(b["t1"], 1)],
                             "share": round(b["share"], 3)}
                            for b in blobs[:n_ref]],
                    "n_blobs": len(blobs),
                    "topk_coverage": round(float(tot), 3)})
    return out


def attribution(coord: dict, mt: np.ndarray, bar_s: float) -> list[dict]:
    """**귀속** — 그 마디에서 발화한 좌표 축 전부. 하나도 안 줄인다 ([R-23])."""
    fired = {}
    for nm, (z, t, fps) in coord.items():
        c = sc.change_curve(z, fps)
        thr = float(thsv.otsu(c))
        fired[nm] = t[c > thr]
    out = []
    for x in mt:
        axes = [nm for nm, ft in fired.items()
                if len(ft) and np.min(np.abs(ft - x)) < bar_s]
        out.append({"axes": sorted(axes), "n_axes": len(axes)})
    return out


# ─────────────────────────────────────────────────────────── 채점

def score_au(per_level: dict, bar_s: float, span: float) -> dict:
    """AU — 회계 축이 트리거로 설 수 있는가. **사람 밀도와 겹치는 칸이 있는가.**"""
    cap = span / bar_s
    minutes = span / 60.0
    rows = {}
    for k, v in per_level.items():
        n = len(v)
        rows[k] = {"n": n, "per_min": round(n / max(minutes, 1e-9), 2),
                   "saturation": round(n / max(cap, 1e-9), 3)}
    ok = [k for k, r in rows.items()
          if r["n"] > 0 and r["saturation"] <= SATURATE
          and HUMAN_RATE[0] <= r["per_min"] <= HUMAN_RATE[1]]
    return {"bar_capacity": round(cap, 1), "levels": rows,
            "human_rate_window": list(HUMAN_RATE),
            "levels_in_human_window": ok,
            "rule": f"사다리 어딘가에서 0도 포화(>{SATURATE:.0%})도 아니고 "
                    f"사람 밀도 {HUMAN_RATE[0]}~{HUMAN_RATE[1]}/분과 겹친다",
            "verdict": "성립" if ok else "불성립 — 회계 축은 트리거가 못 된다"}


def score_av(surv: list[dict], rng) -> dict:
    """AV — **그라디언트가 균일 솎임과 구별되는가.** 주석을 안 쓴다 ([R-27] 검사).

    이웃 언급 간 생존 문턱 차의 중앙값이 **무작위 재배정보다 작으면** 위계가
    시간축에서 국소적으로 일관된다는 뜻이다.
    """
    if len(surv) < 8:
        return {"undecidable": "언급 8건 미만이다 [D-19]", "n": len(surv)}
    s = np.array([x["survival"] for x in surv])
    if len(np.unique(s)) < 2:
        return {"undecidable": "생존 문턱이 한 값뿐이다 — 그라디언트가 없다 [L-30]",
                "n": len(s), "unique": 1}
    obs = float(np.median(np.abs(np.diff(s))))
    null = np.array([float(np.median(np.abs(np.diff(rng.permutation(s)))))
                     for _ in range(N_PERM)])
    p05 = float(np.percentile(null, 5))
    return {"n": len(s), "n_unique_levels": int(len(np.unique(s))),
            "neighbor_diff_median": round(obs, 4),
            "null_p05": round(p05, 4), "null_median": round(float(np.median(null)), 4),
            "p": round(float((null <= obs).mean()), 4),
            "rule": "이웃 생존 문턱 차 중앙 < 무작위 재배정 p05",
            "verdict": "성립" if obs < p05 else "불성립 — 균일 솎임과 구별 안 된다"}


def score_aw(surv: list[dict], events: list[float], rng) -> dict:
    """AW — **생존 문턱이 높을수록 주석 사건에 가까운가.**

    주석으로 좌표를 고른 것이 아니라 **주석 없이 만든 위계가 주석을 예측하는가**를
    묻는다 — 순환이 아니다. `kind`는 안 쓴다 ([L-38]).
    """
    from scipy.stats import spearmanr

    if not events or len(surv) < 8:
        return {"undecidable": "주석 사건이 없거나 언급 8건 미만이다 [D-19]"}
    s = np.array([x["survival"] for x in surv])
    if len(np.unique(s)) < 2:
        return {"undecidable": "생존 문턱이 한 값뿐이다 [L-30]"}
    ev = np.asarray(events, dtype=float)
    d = np.array([float(np.min(np.abs(ev - x["t"]))) for x in surv])
    rho = float(spearmanr(s, d).statistic)
    null = np.array([float(spearmanr(rng.permutation(s), d).statistic)
                     for _ in range(N_PERM)])
    return {"n": len(s), "spearman": round(rho, 4),
            "null_p05": round(float(np.percentile(null, 5)), 4),
            "p": round(float((null <= rho).mean()), 4),
            "median_dist_high": round(float(np.median(d[s >= np.median(s)])), 2),
            "median_dist_low": round(float(np.median(d[s < np.median(s)])), 2),
            "rule": "생존 문턱과 최근접 주석 사건 거리의 Spearman이 음수, 순열 p<0.05",
            "verdict": ("성립" if rho < 0 and (null <= rho).mean() < 0.05
                        else "불성립 — 위계가 사람이 짚은 것과 무관하다")}


# ─────────────────────────────────────────────────────────── 실행

def run_track(p: Path, device: str, events: list[float] | None, rng,
              trigger: str = "accounting") -> dict:
    bars = mr.build_track(p, device=device, scales=["bar"]).get("bar")
    fr = mr.build_track(p, device=device, scales=["frame"]).get("frame")
    if bars is None or fr is None:
        return {"skipped": "단위가 모자라다"}
    ftimes = np.asarray(fr.times, dtype=float)
    bar_s, span = float(bars.unit_s), float(ftimes[-1])

    # ── 좌표 축 (귀속용)
    coord = {nm: (ti._z(np.asarray(fr.X[:, i], dtype=np.float64)), ftimes,
                  1.0 / float(np.median(np.diff(ftimes))))
             for i, nm in enumerate(fr.names)}

    # ── 트리거. **AX는 좌표 축을 트리거로 쓴 판본이다** ([R-23] — 축을 안 줄인다)
    if trigger == "coord":
        # §8-n 판본: 좌표 20축을 트리거로. §8-o에서 Otsu 단일 문턱으로 포화했는데
        # **사다리를 걸면 위쪽 칸에서 안 포화할 수 있다** — 그것을 보는 것이 AX다
        per_level = sweep(coord, bar_s, span)
        surv = survival(per_level, bar_s)
        mt = np.array([x["t"] for x in surv], dtype=float)
        cvx = cit.curves(fr, cand_mask=~pred.degenerate_units(fr),
                         lag=max(int(fr.m_units), pred.K_CONTEXT))
        for x, a, rf in zip(surv, attribution(coord, mt, bar_s),
                            references(cvx, fr, mt, bar_s)):
            x.update(a)
            x["reference"] = rf
        au = score_au(per_level, bar_s, span)
        per_axis = {"**20축 합집합(병합)**": {k: v["per_min"]
                                              for k, v in au["levels"].items()}}
        return {"span_s": round(span, 2), "bar_s": round(bar_s, 3),
                "trigger": "coord", "per_axis_rate": per_axis, "AU": au,
                "mentions": surv, "n_mentions": len(surv),
                "AV": score_av(surv, rng),
                "AW": (score_aw(surv, events, rng) if events else
                       {"undecidable": "사전 등록 주석이 없다"})}

    st = pred.setup(fr, cand_mask=~pred.degenerate_units(fr),
                    lag=max(int(fr.m_units), pred.K_CONTEXT))
    trig: dict = {}
    if st is not None:
        eng = pred.Engine(st, [LENS])
        cal = pred.calibrate(eng)
        r = pred.run(eng, {LENS: cal["lens"][LENS]}, keep_topk=False)
        qt = np.asarray(r["times"], dtype=float)
        for nm in TRIGGER:
            v = np.asarray(r["curves"][LENS][nm], dtype=np.float64)
            ok = np.isfinite(v)
            if ok.sum() < 100:
                continue
            trig[nm] = (ti._z(v[ok]), qt[ok], 1.0 / float(np.median(np.diff(qt[ok]))))
        del eng, cal, r
    if not trig:
        return {"skipped": "회계 곡선이 100점 미만 — 침묵(판정 불가) [D-19]"}

    per_level = sweep(trig, bar_s, span)
    surv = survival(per_level, bar_s)
    mt = np.array([x["t"] for x in surv], dtype=float)
    # **참조를 붙인다** — §9-a 선언이 언급 항목에 요구하는데 §8-r 구현이 빠뜨렸다
    cvr = cit.curves(fr, cand_mask=~pred.degenerate_units(fr),
                     lag=max(int(fr.m_units), pred.K_CONTEXT))
    for x, a, rf in zip(surv, attribution(coord, mt, bar_s),
                        references(cvr, fr, mt, bar_s)):
        x.update(a)
        x["reference"] = rf

    # ── [L-44] 조사 표의 마지막 행 = 선언이 소비할 결합 그대로
    per_axis = {}
    for nm, (z, t, fps) in trig.items():
        c = sc.change_curve(z, fps)
        per_axis[nm] = {f"{lv:g}": round(float((c > lv).sum()) / (span / 60.0), 2)
                        for lv in LADDER}
    au = score_au(per_level, bar_s, span)
    per_axis["**3축 합집합(병합)**"] = {k: v["per_min"] for k, v in au["levels"].items()}

    return {"span_s": round(span, 2), "bar_s": round(bar_s, 3),
            "per_axis_rate": per_axis, "AU": au,
            "mentions": surv, "n_mentions": len(surv),
            "AV": score_av(surv, rng),
            "AW": (score_aw(surv, events, rng) if events else
                   {"undecidable": "사전 등록 주석이 없다"})}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-r 트리거/귀속 + 문턱 스윕")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--trigger", choices=("accounting", "coord"),
                    default="accounting",
                    help="§8-r 예측 AX — 좌표 축을 트리거로 쓴 판본을 나란히 낸다")
    ap.add_argument("--json", default="gradient.json")
    args = ap.parse_args()

    print("§8-r — 트리거/귀속 분리 + 문턱 스윕. 선언은 커밋 6956790\n")
    print("⚠ 트리거는 **회계 축**이다 ([M-22]). 좌표 축은 **귀속**이고 하나도 안 줄인다")
    print("⚠ 문턱은 **스윕**이고 고르지 않는다 ([R-27]). 강도 = 생존 문턱")
    print(f"⚠ 사람 밀도 실측 {HUMAN_RATE[0]}~{HUMAN_RATE[1]}/분 — **보고용이고 "
          f"연산자를 조이는 데 안 쓴다** ([L-45])\n")

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    rng = np.random.default_rng(SEED)
    doc: dict = {"declared_commit": "6956790", "ladder": list(LADDER),
                 "trigger_mode": args.trigger,
                 "trigger": TRIGGER if args.trigger == "accounting" else "좌표 20축",
                 "human_rate": list(HUMAN_RATE), "track": {}}
    for p in mr.target_paths(None):
        a = reg.get(p.name)
        r = run_track(p, args.device, [e.t for e in a.events] if a else None,
                      rng, args.trigger)
        doc["track"][p.stem] = r
        if "AU" not in r:
            print(f"▸ {p.stem[:30]:32}{r.get('skipped')}")
            continue
        print(f"▸ {p.stem[:30]:32}마디 상한 {r['AU']['bar_capacity']:.0f}건")
        print("   사다리    " + "".join(f"{k:>7}" for k in r["AU"]["levels"]))
        print("   언급/분   " + "".join(f"{v['per_min']:7.1f}"
                                        for v in r["AU"]["levels"].values()))
        print("   포화율    " + "".join(f"{v['saturation']:7.0%}"
                                        for v in r["AU"]["levels"].values()))
        print(f"   사람 밀도 창에 드는 칸: {r['AU']['levels_in_human_window'] or '없음'}"
              f"  → AU **{r['AU']['verdict']}**")
        for k in ("AV", "AW"):
            s = r[k]
            if "undecidable" in s:
                print(f"   {k} {s['undecidable']}")
            else:
                print(f"   {k} → **{s['verdict']}**  " +
                      (f"(이웃차 {s['neighbor_diff_median']:.3f} vs p05 {s['null_p05']:.3f}, "
                       f"수준 {s['n_unique_levels']}종)" if k == "AV" else
                       f"(ρ={s['spearman']:+.3f}, p={s['p']:.4f}, "
                       f"고 {s['median_dist_high']:.1f}s vs 저 {s['median_dist_low']:.1f}s)"))
        print()

    for k in ("AU", "AV", "AW"):
        got = [r[k] for r in doc["track"].values() if k in r and "verdict" in r[k]]
        n = sum(x["verdict"].startswith("성립") for x in got)
        doc[k + "_overall"] = {"n_pass": n, "n": len(got),
                               "verdict": "성립" if got and n == len(got) else "불성립"}
        print(f"━━ {k} — {n}/{len(got)} → **{doc[k + '_overall']['verdict']}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
