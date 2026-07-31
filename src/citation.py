"""§5-d — (d) 인용 자리 선택 규칙. **선언은 커밋 `4fc7a0b`에 잠겨 있다.**

## 규칙 — 자격 두 겹, 그 위에 `B` 최대

    자격 1 (구조적)  후보에서 **퇴화 단위 제외** ([M-41], 단위 중앙의 절반 미만)
    자격 2 (구조적)  후보에서 **`τ > t−K` 제외** (§5-b 결함 ③ 컨텍스트 누설)
    자격 3 (계측적)  **6조건 재현** 자리만 (체크포인트 3 × 후처리 2)
    순위             자격 통과 자리 중 **`B` 최대 하나** — [M-22] 보존

**자격 1·2는 후보 층이다. 봉우리 층이 아니다.** §5-c 실측이 둘을 갈랐다 —
봉우리 시각이 퇴화 단위인 적은 0건이고 오염된 것은 그 봉우리의 후보 `τ`다.
봉우리만 사후에 거르면 퇴화 후보가 부풀린 `B` 값이 그대로 남는다.

## 허용창을 안 고른다 — 그리고 [X-7]

자격 3의 허용창은 `final0`/minimal **마디 중앙값의 절반**이다. 격자에서
유도하므로 자유도가 없다. 그런데 [X-7]이 그대로 걸린다 — 조밀한 대상에 창을
대면 우연 적중률이 폭발한다. 그래서 **우연율을 먼저 계산해 나란히 찍고**([D-18]),
관측이 우연율을 이항 `p` < 0.05로 못 넘으면 자격 3은 **판정 불가**로 보고한다.
**구제하려고 창을 줄이지 않는다.**

## 사전 등록 예측

    구성상 보장   퇴화 단위·컨텍스트 겹침 인용 0/4 — **증거로 안 센다**
    K            후보 제외 후 `B` 최대가 **2곡 이상에서 이동**한다
                 → 불성립이면 §5-c의 기전 가설을 **취소한다**
    L            자격 3 재현이 우연율을 이항 `p` < 0.05로 넘는다
    M            고른 마디 자리에 **프레임 `B` 봉우리 중첩** ([M-25]) 4/4

## 스케일 — 고르지 않는다

`bar`가 주 조건이고 `frame`을 나란히 낸다([M-26] 패턴). "프레임은 못 쓴다"는
전제는 철회됐지만 **지금 갈아타면 사후 선택이라 안 고른다.**

**프레임에는 자기 이상치 출처가 있다**(hub 프레임, 노이즈 riser). V6 하향
가중이 아직 이 경로에 안 탔고, **안 탄 채로 낸다는 것을 산출물에 적는다.**

용법:

    python src/citation.py                 # 전체
    python src/citation.py --track 09 --scale bar
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import multirate as mr        # noqa: E402
import predictor as pred      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

LENS = "L_spectral"           # §5-a에서 고정. [R-07] 지정 렌즈이자 §4-f 인증 통과
CONDITIONS = [(c, d) for c in ("final0", "final1", "final2") for d in (False, True)]
THRESH_SWEEP = (0.4, 0.5, 0.6)   # [M-28] 패턴. 보고만 하고 다시 고르지 않는다


# ─────────────────────────────────────────────────────────── 곡선

def curves(s, cand_mask=None, lag=None) -> dict | None:
    """한 (트랙, 스케일)에서 `B`·상위 k·봉우리. 자격이 걸린 채로 낸다."""
    st = pred.setup(s, cand_mask=cand_mask, lag=lag)
    if st is None:
        return None
    eng = pred.Engine(st, [LENS])
    cal = pred.calibrate(eng)
    params = {LENS: cal["lens"][LENS]}
    r = pred.run(eng, params, keep_topk=True)
    c = r["curves"][LENS]
    pk = pred.peaks(c["B"], r["times"], min_gap_s=max(2.0, 2 * s.unit_s))
    out = {"times": r["times"], "B": c["B"], "peaks": pk,
           "topk": r["topk"][LENS], "queries": st.queries,
           "n_elig": st.n_elig, "lag": st.lag,
           "params": {k: float(v) for k, v in params[LENS].items()
                      if isinstance(v, (int, float))}}
    del eng, r, cal
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:                                   # noqa: BLE001
        pass
    return out


def best(cv: dict) -> float | None:
    """봉우리 중 `B` 최대의 시각. 없으면 None."""
    if cv is None or not len(cv["peaks"]):
        return None
    m = np.isin(cv["times"], cv["peaks"])
    B = np.nan_to_num(cv["B"], nan=-np.inf)
    return float(cv["times"][int(np.argmax(np.where(m, B, -np.inf)))])


# ─────────────────────────────────────────────────────────── 자격 3

def chance_rate(pk: np.ndarray, tol: float, span: float) -> float:
    """**우연 적중률 — 관측 전에 낸다** ([D-18] [X-7]).

    임의로 찍은 한 점이 `pk`의 어느 봉우리 ±`tol` 안에 들어갈 확률. 봉우리
    창들이 겹칠 수 있으므로 합집합 길이로 잰다.
    """
    if not len(pk) or span <= 0:
        return float("nan")
    iv = sorted((max(0.0, t - tol), min(span, t + tol)) for t in pk)
    tot, a, b = 0.0, iv[0][0], iv[0][1]
    for lo, hi in iv[1:]:
        if lo > b:
            tot += b - a
            a, b = lo, hi
        else:
            b = max(b, hi)
    return min(1.0, (tot + b - a) / span)


def reproduced(t: float, others: list[np.ndarray], tol: float) -> int:
    """`t`가 다른 조건들의 봉우리 집합에서 몇 개나 재현되는가."""
    return sum(bool(len(o)) and bool(np.min(np.abs(np.asarray(o) - t)) <= tol)
               for o in others)


# ─────────────────────────────────────────────────────────── 실행

def run_track(p: Path, scale: str, device: str) -> dict:
    rec: dict = {"track": p.stem, "scale": scale}

    s0 = mr.build_track(p, device=device, scales=[scale]).get(scale)
    if s0 is None:
        return {**rec, "skipped": "단위가 8개 미만"}
    deg = pred.degenerate_units(s0)
    rec["n_units"] = int(s0.n)
    rec["unit_s"] = float(s0.unit_s)
    rec["n_degenerate"] = int(deg.sum())
    rec["causal"] = bool(s0.causal)
    rec["noncausal_span_s"] = s0.noncausal_span_s
    rec["warnings"] = [w for w in s0.warnings if "degenerate" in w]

    # ── 무자격(§4 거동)과 자격 1+2를 나란히 낸다
    lag_q = max(int(s0.m_units), pred.K_CONTEXT)
    # **공허성을 산출물에 박는다** ([D-25]). 프레임 스케일은 단위가 균일해
    # 퇴화가 0개이고 `m`(1마디 = 수백 프레임)이 `K`=4보다 훨씬 크다. 즉
    # **자격 1·2가 아무것도 안 한다** — §5-d가 "프레임은 이 결함 계급에
    # 구조적으로 면역"이라고 선언한 것의 코드상 대응이다. 여기서 "이동 없음"이
    # 나오면 그것은 관측이 아니라 **구성상 참**이고 예측 K의 증거가 아니다.
    rec["qual1_vacuous"] = bool(deg.sum() == 0)
    rec["qual2_vacuous"] = bool(lag_q == int(s0.m_units))
    rec["structurally_immune"] = bool(rec["qual1_vacuous"] and rec["qual2_vacuous"])
    base = curves(s0)
    qual = curves(s0, cand_mask=~deg, lag=lag_q)
    rec["lag_unqualified"] = int(s0.m_units)
    rec["lag_qualified"] = lag_q
    rec["B_max_unqualified_s"] = best(base)
    rec["B_max_qualified_s"] = best(qual)
    rec["n_peaks_unqualified"] = int(len(base["peaks"])) if base else 0
    rec["n_peaks_qualified"] = int(len(qual["peaks"])) if qual else 0
    if qual is None:
        return {**rec, "verdict": "자격 통과 자리 0개 — **고를 수 없다** [D-19]"}

    # ── 예측 K: 후보 제외로 `B` 최대가 움직였는가
    a, b = rec["B_max_unqualified_s"], rec["B_max_qualified_s"]
    rec["K_moved"] = (None if a is None or b is None else bool(abs(a - b) > 1e-9))

    # ── 자격 3: 6조건 재현. **우연율을 먼저 낸다**
    span = float(s0.edges[-1])
    tol = 0.5 * float(np.median(np.diff(s0.edges)))
    rec["tolerance_s"] = tol
    rec["tolerance_rule"] = "final0/minimal 마디 중앙값의 절반 — 격자에서 유도. 자유도 0"

    others, cond_peaks, n_same = [], {}, 0
    for ck, dbn in CONDITIONS:
        if (ck, dbn) == (CONDITIONS[0][0], CONDITIONS[0][1]):
            continue
        s2 = mr.build_track(p, ck, dbn, device, scales=[scale]).get(scale)
        if s2 is None:
            continue
        # **조건이 실제로 다른가.** 프레임 스케일은 격자를 안 타므로 특징이
        # 통째로 같고, `m_units`(1마디)만 격자에서 온다. 마디 길이가 조건 간
        # 같으면 **곡선이 비트 단위로 같다** — 그 재현은 관측이 아니라
        # 구성상 참이다 ([D-25]). 세면 예측 L이 자동으로 성립한다
        same = (s2.n == s0.n and s2.m_units == s0.m_units
                and np.array_equal(s2.X, s0.X))
        n_same += bool(same)
        c2 = curves(s2, cand_mask=~pred.degenerate_units(s2),
                    lag=max(int(s2.m_units), pred.K_CONTEXT))
        if c2 is None:
            continue
        others.append(np.asarray(c2["peaks"]))
        cond_peaks[f"{ck}{'+dbn' if dbn else ''}"] = (
            f"{len(c2['peaks'])}{' (동일)' if same else ''}")
    rec["conditions_ran"] = len(others) + 1
    rec["condition_peak_counts"] = cond_peaks
    rec["n_conditions_identical"] = n_same
    rec["qual3_vacuous"] = bool(others and n_same == len(others))

    ch = [chance_rate(o, tol, span) for o in others]
    rec["chance_rate_per_condition"] = [round(float(x), 4) for x in ch]
    rec["chance_rate_mean"] = float(np.nanmean(ch)) if ch else float("nan")

    qp = np.asarray(qual["peaks"])
    rec["peaks_qualified_s"] = [round(float(x), 3) for x in qp]
    rec["span_s"] = span
    rep = np.array([reproduced(float(t), others, tol) for t in qp])
    rec["n_peaks_scored"] = int(len(qp))
    rec["reproduction_counts"] = rep.tolist()
    rec["reproduction_rate"] = float(rep.mean() / max(1, len(others))) if len(qp) else float("nan")

    full = qp[rep == len(others)] if len(qp) else np.array([])
    rec["n_fully_reproduced"] = int(len(full))
    if len(full):
        B = np.nan_to_num(qual["B"], nan=-np.inf)
        m = np.isin(qual["times"], full)
        rec["citation_s"] = float(qual["times"][int(np.argmax(np.where(m, B, -np.inf)))])
    else:
        rec["citation_s"] = None
        rec["verdict"] = "6조건 전부 재현되는 자리 0개 — **고를 수 없다** [D-19]"

    # ── [M-28] 임계 둔감성. 보고만 한다
    sweep = {}
    dur = np.diff(s0.edges); med = float(np.median(dur))
    for mult in THRESH_SWEEP:
        c = curves(s0, cand_mask=~(dur < mult * med), lag=lag_q)
        sweep[str(mult)] = best(c)
    rec["threshold_sweep_B_max_s"] = sweep
    rec["threshold_sweep_stable"] = len({None if v is None else round(v, 3)
                                         for v in sweep.values()}) == 1
    return rec


def score(recs: list[dict]) -> dict:
    """사전 등록 예측 채점. **빗나간 것은 빗나갔다고 적는다.**"""
    from scipy.stats import binomtest

    # **구조적 면역 트랙은 예측 K에서 뺀다** — 자격이 공허하면 "이동 없음"은
    # 관측이 아니라 구성상 참이다 ([D-25]). 세면 예측이 자동으로 죽는다
    got = [r for r in recs if "K_moved" in r and not r.get("structurally_immune")]
    vac = [r["track"] for r in recs if r.get("structurally_immune")]
    k = sum(bool(r.get("K_moved")) for r in got)
    K = {"n": len(got), "n_moved": k, "rule": "2곡 이상 이동하면 성립",
         "excluded_structurally_immune": vac,
         "verdict": ("판정 불가 — 자격이 공허한 트랙뿐이다 [D-19]" if not got else
                     "성립" if k >= 2 else "불성립"),
         "note": ("불성립이면 §5-c의 기전 가설(퇴화 후보가 `B` 최대를 만든다)을 "
                  "**취소한다**. 구조적 면역 트랙은 구성상 참이라 안 센다")}

    # **자격 3이 공허한 트랙도 뺀다.** 조건 간 곡선이 비트 단위로 같으면
    # 재현율 100%는 관측이 아니라 항등식이다
    scored = [r for r in recs if r.get("n_peaks_scored") and not r.get("qual3_vacuous")]
    vac3 = [r["track"] for r in recs if r.get("qual3_vacuous")]
    tot = sum(r["n_fully_reproduced"] for r in scored)
    n = sum(r["n_peaks_scored"] for r in scored)
    ch = float(np.nanmean([r["chance_rate_mean"] for r in scored])) if scored else np.nan
    # 5개 조건 전부에서 우연히 맞을 확률
    p0 = float(ch ** 5) if np.isfinite(ch) else float("nan")
    pv = (binomtest(tot, n, min(max(p0, 1e-12), 1 - 1e-12),
                    alternative="greater").pvalue
          if n and np.isfinite(p0) else float("nan"))
    L = {"n_peaks": n, "n_fully_reproduced": tot,
         "chance_per_condition": round(ch, 4) if np.isfinite(ch) else None,
         "chance_all_five": p0, "binom_p": pv,
         "excluded_qual3_vacuous": vac3,
         "rule": "우연율 대비 이항 p < 0.05면 성립. 아니면 **판정 불가** [D-19]",
         "verdict": ("판정 불가 — 조건이 실제로 안 갈리는 트랙뿐이다 [D-19]" if not n
                     else "성립" if np.isfinite(pv) and pv < 0.05 else
                     "판정 불가 — 우연율을 못 넘는다 [D-19] [X-7]")}
    return {"K": K, "L": L}


def score_m(doc: dict) -> dict:
    """예측 M — 고른 마디 자리에 **프레임 `B` 봉우리가 중첩**하는가 ([M-25]).

    **기저율을 먼저 낸다** ([D-18]) — 프레임 봉우리 창의 시간 피복률이다.
    프레임 봉우리가 곡의 절반을 덮으면 4/4는 아무것도 아니다.
    """
    from scipy.stats import binomtest

    bar = {r["track"]: r for r in doc["scale"].get("bar", {}).get("tracks", [])}
    frm = {r["track"]: r for r in doc["scale"].get("frame", {}).get("tracks", [])}
    if not bar or not frm:
        return {"verdict": "판정 불가 — 두 스케일이 다 있어야 한다"}

    rows, hits, floors = [], 0, []
    for t, rb in bar.items():
        rf, cs = frm.get(t), rb.get("citation_s")
        if rf is None or cs is None:
            continue
        tol = float(rb["tolerance_s"])          # 마디 허용창을 그대로 쓴다
        fp = np.asarray(rf.get("peaks_qualified_s", []), dtype=float)
        base = chance_rate(fp, tol, float(rb["span_s"]))
        hit = bool(len(fp) and np.min(np.abs(fp - cs)) <= tol)
        hits += hit
        floors.append(base)
        rows.append({"track": t, "citation_s": cs, "tol_s": round(tol, 3),
                     "nearest_frame_peak_s": (None if not len(fp)
                                              else float(fp[np.argmin(np.abs(fp - cs))])),
                     "overlap": hit, "chance": round(float(base), 4)})
    n = len(rows)
    p0 = float(np.mean(floors)) if floors else float("nan")
    pv = (binomtest(hits, n, min(max(p0, 1e-12), 1 - 1e-12),
                    alternative="greater").pvalue if n else float("nan"))
    return {"n": n, "n_overlap": hits, "chance_floor": p0, "binom_p": pv,
            "rows": rows, "rule": "4/4 중첩이면 성립. 기저율을 나란히 낸다",
            "verdict": ("성립" if n and hits == n and np.isfinite(pv) and pv < 0.05
                        else "불성립" if n else "판정 불가")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§5-d 인용 자리 선택 규칙")
    ap.add_argument("--track")
    ap.add_argument("--scale", default="bar,frame")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="citation.json")
    args = ap.parse_args()

    print("§5-d — (d) 인용 자리 선택 규칙. 선언은 커밋 4fc7a0b에 잠겨 있다\n")
    print("⚠ causal:false — 격자를 탄다. 산출물에 전파된다 ([M-27] [R-09])")
    print("⚠ 프레임 조건에는 **V6 하향 가중이 안 탔다.** 안 탄 채로 낸다 (§5-d)")
    print("⚠ '재현된다'를 '실재한다'로 승격 금지 — [M-18]에 6조건 실측이 있다\n")

    doc: dict = {"declared_commit": "4fc7a0b", "lens": LENS,
                 "conditions": [f"{c}{'+dbn' if d else ''}" for c, d in CONDITIONS],
                 "causal": False, "scale": {}}
    for sc in args.scale.split(","):
        recs = []
        for p in mr.target_paths(args.track):
            t0 = time.time()
            r = run_track(p, sc, args.device)
            r["seconds"] = round(time.time() - t0, 1)
            recs.append(r)
            u, q = r.get("B_max_unqualified_s"), r.get("B_max_qualified_s")
            print(f"▸ {p.stem[:26]:28}{sc:7}단위 {r.get('n_units','—'):>6}  "
                  f"퇴화 {r.get('n_degenerate','—'):>3}  "
                  f"B최대 {('—' if u is None else f'{u:.1f}s'):>8} → "
                  f"{('—' if q is None else f'{q:.1f}s'):>8}  "
                  f"{'이동' if r.get('K_moved') else '그대로'}")
            cs = r.get("citation_s")
            cite = "—" if cs is None else f"{cs:.1f}s"
            print(f"   봉우리 {r.get('n_peaks_unqualified','—')} → "
                  f"{r.get('n_peaks_qualified','—')} · 허용창 "
                  f"{r.get('tolerance_s', float('nan')):.2f}s · 우연율 "
                  f"{r.get('chance_rate_mean', float('nan')):.1%} · 6조건 재현 "
                  f"{r.get('n_fully_reproduced','—')}/{r.get('n_peaks_scored','—')}"
                  f"{' **구성상**' if r.get('qual3_vacuous') else ''} · 인용 {cite}")
            if r.get("structurally_immune"):
                print("   ⚠ 자격 1·2가 **공허하다** — 퇴화 0개, m ≫ K. "
                      "'그대로'는 관측이 아니라 구성상 참이다 [D-25]")
            print(f"   임계 둔감 {r.get('threshold_sweep_stable')} "
                  f"{r.get('threshold_sweep_B_max_s')}  ({r['seconds']}s)\n")
        doc["scale"][sc] = {"tracks": recs, "prereg": score(recs)}
        s = doc["scale"][sc]["prereg"]
        print(f"━━ {sc}  예측 K {s['K']['n_moved']}/{s['K']['n']} → **{s['K']['verdict']}**")
        print(f"━━ {sc}  예측 L {s['L']['n_fully_reproduced']}/{s['L']['n_peaks']} "
              f"(우연 {s['L']['chance_all_five']:.2e}, p={s['L']['binom_p']:.3g}) "
              f"→ **{s['L']['verdict']}**\n")

    M = score_m(doc)
    doc["prereg_M"] = M
    if "rows" in M:
        print(f"━━ 예측 M — 마디 인용 자리에 프레임 봉우리 중첩 ([M-25])")
        print(f"   {'트랙':24}{'인용':>9}{'최근접 프레임 봉우리':>20}{'중첩':>6}{'기저율':>8}")
        for r in M["rows"]:
            nf = r["nearest_frame_peak_s"]
            print(f"   {r['track'][:22]:24}{r['citation_s']:8.1f}s"
                  f"{('—' if nf is None else f'{nf:.1f}s'):>20}"
                  f"{'○' if r['overlap'] else '×':>6}{r['chance']:8.1%}")
        print(f"   → {M['n_overlap']}/{M['n']} · 기저 {M['chance_floor']:.1%} · "
              f"p={M['binom_p']:.3g} → **{M['verdict']}**\n")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"→ out/{args.json}")


if __name__ == "__main__":
    main()
