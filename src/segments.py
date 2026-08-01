"""§8-a — 구간 분절 · 참조 집계 · 경향. **선언은 `d32a34f` + `34c9871`에 잠겨 있다.**

## 왜 이 파일이 있는가

§6-g의 (d)-lite는 **인용 자리 한 점**의 `S`·`B`·`H_w` 스냅샷이었다. 이 프로젝트의
기계는 처음부터 시간 위에 있는데(`w_τ(t)`·`B(t)`·창 `W`) 보고문이 한 점만 인용해
**그 연속성을 통째로 버렸다.** 사람 매칭이 0/4로 죽었고 기계는 같은 문서로 8/8을
냈다 — **회계는 성립하는데 의미가 안 건너간다** ([L-32]).

**본보기는 주석이다.** `DECISIONS.md` §2-b가 증명해 뒀듯 주석은 손으로 쓴 `w_τ`
지도다 — null 7행이 예외 없이 "앞 부분 반복"이고 `자신 없는 곳` 17행 중 12행이
"앞 파트의 반복 + [차이]"다. 이 파일은 그 형식을 기계 쪽에서 만든다.

## 규칙 — 선언에 잠긴 대로만

    경계   bar 스케일 `B(t)` 봉우리, §5-d 자격 두 겹 통과분 중 **`B` 상위 K_SEG**
           → 전 트랙 **7구간 고정** (구간 개수가 곡 길이를 누설한다)
    참조   구간 프레임들의 `w_τ` 상위 k 질량을 **과거 구간 서수로 집계**,
           **상위 3 + 잔여**. `w_τ`는 분포다 — 최빈 하나로 접으면 평평한 분포와
           뾰족한 분포가 같은 모양으로 인쇄된다
    경향   차원별 구간 중앙값의 **트랙 내 백분위**. 절대값을 안 쓴다

**임계를 안 만든다.** 참조는 몫을 그대로 싣고 잔여를 항상 함께 적는다. "앞의
계속" 라벨은 최빈 과거 = 직전 구간일 때만 **구조적으로** 붙는다 (자유 파라미터 0).

## `K_SEG` = 6의 출처 — 데이터에서 온 값이다

`out/citation.json`의 트랙별 자격 봉우리 수(6·10·9·6)의 **최솟값**이다. 이 실험의
출력은 아니지만 **데이터를 보고 고른 값은 맞다.** 그래서 선언에 박았고, 실질
손실(트랙 둘에서 봉우리 4개·3개를 버린다)과 [L-28] 오염 계급도 함께 적었다.
**매칭자에게 공개하지 않는다.**

용법:

    python src/segments.py
    python src/segments.py --track 07
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import citation as cit          # noqa: E402
import multirate as mr          # noqa: E402
import predictor as pred        # noqa: E402
import predictor_score as ps    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

K_SEG = 6                # 경계 수 → 7구간. 출처는 위 docstring. 매칭자 비공개
N_REF = 3                # 참조 상위 몇 개. **질량 임계를 안 건다** ([D-21])
N_NULL = 200             # 예측 Z 바닥
SEED = 20260801
LENS = cit.LENS          # §5-d와 같은 렌즈 — 갈아타면 사후 선택이다


# ─────────────────────────────────────────────────────────── 경계

def boundaries(cv: dict, span: float) -> tuple[np.ndarray, list[dict]]:
    """자격 통과 봉우리 중 `B` 상위 `K_SEG` → 시각순 경계 + 버린 것의 기록.

    **버린 봉우리 수를 반드시 남긴다** — `K_SEG` 절단의 실질 손실이고, 안 적으면
    "7구간이 자료의 사실"로 읽힌다.
    """
    pk = np.asarray(cv["peaks"], dtype=float)
    if not len(pk):
        return np.array([]), []
    m = np.isin(cv["times"], pk)
    B = np.nan_to_num(cv["B"], nan=-np.inf)
    tb = [(float(t), float(b)) for t, b, ok in zip(cv["times"], B, m) if ok]
    tb.sort(key=lambda x: -x[1])
    keep = sorted(tb[:K_SEG], key=lambda x: x[0])
    drop = sorted(tb[K_SEG:], key=lambda x: x[0])
    edges = np.array([t for t, _ in keep], dtype=float)
    edges = edges[(edges > 0) & (edges < span)]
    return edges, [{"t": round(t, 3), "B": round(b, 4)} for t, b in drop]


def segments_from(edges: np.ndarray, span: float) -> list[tuple[float, float]]:
    """경계 → 구간 목록. 경계 `k`개면 구간 `k+1`개다."""
    pts = [0.0, *edges.tolist(), float(span)]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def seg_of(t: float, segs: list[tuple[float, float]]) -> int:
    """시각이 속한 구간 서수(0-기반). 범위 밖이면 −1."""
    for i, (a, b) in enumerate(segs):
        if a <= t < b:
            return i
    return len(segs) - 1 if segs and t >= segs[-1][1] else -1


# ─────────────────────────────────────────────────────────── 참조

def reference(cv: dict, s, segs: list[tuple[float, float]]) -> list[dict]:
    """구간마다 `w_τ` 상위 k 질량을 **과거 구간 서수로** 집계.

    **상위 3 + 잔여를 함께 낸다.** `w_τ`는 분포이고 0.51/0.27/0.18은 한 곳을
    보는 것이 아닌데 최빈값 하나로 접으면 그 사실이 사라진다.

    몫은 **상위 k 안에서의 몫**이다 — 상위 k 밖 질량은 `topk_coverage`로 따로
    싣는다. 두 양을 섞으면 "상위 k가 전체의 몇 %를 담았나"가 지표를 지배한다
    (`predictor_score.score_pair`가 같은 이유로 같은 선택을 했다).
    """
    tk_t, tk_w = ps.topk_times({"topk_idx": cv["topk"]["idx"],
                                "topk_w": cv["topk"]["w"],
                                "unit_edges": s.edges})
    q_t = np.asarray(cv["times"], dtype=float)
    # 각 후보 τ 시각 → 구간 서수. 한 번만 만든다
    bnds = np.array([a for a, _ in segs] + [segs[-1][1]], dtype=float)
    tk_seg = np.clip(np.searchsorted(bnds, tk_t, side="right") - 1, 0, len(segs) - 1)
    tk_seg = np.where(tk_t < 0, -1, tk_seg)

    # ── [D-18] **바닥을 관측 옆에 낸다.** 큰 구간은 후보 단위를 많이 갖고 있어서
    #    질량을 그만큼 끌어간다 — 실측에서 트랙 절반을 덮는 구간이 나왔다.
    #    바닥을 안 내면 "참조 구간0 (0.81)"이 관측인지 크기인지 안 갈린다 ([L-29] [L-33]).
    #    기대 몫 = 그 질의에서 **후보 자격이 있는 단위** 중 그 구간이 가진 비율.
    q_idx = np.asarray(cv["queries"], dtype=int)
    u0 = np.asarray(s.times, dtype=float)
    lo = np.searchsorted(u0, [a for a, _ in segs], side="left")
    hi = np.append(lo[1:], len(u0))
    m_u, Kc = int(s.m_units), pred.K_CONTEXT
    hi_q = np.clip(q_idx - m_u + 1, 0, len(u0))       # 자격 상한(배타), τ ≤ t−m
    lo_q = Kc - 1                                      # 자격 하한, τ ≥ K−1

    def expected(qsel: np.ndarray) -> np.ndarray:
        """그 질의 집합에서 각 구간의 **기대 몫** (후보 단위 비율)."""
        h = hi_q[qsel][:, None]
        cnt = np.clip(np.minimum(hi[None, :], h) - max(lo_q, 0), 0, None)
        cnt = np.minimum(cnt, np.maximum(hi - np.maximum(lo, lo_q), 0)[None, :])
        tot = cnt.sum(axis=1, keepdims=True)
        return np.asarray((cnt / np.maximum(tot, 1)).mean(axis=0))

    rows = []
    for i, (a, b) in enumerate(segs):
        sel = (q_t >= a) & (q_t < b)
        rec: dict = {"seg": i, "t0": round(a, 3), "t1": round(b, 3),
                     "n_query_units": int(sel.sum())}
        if sel.sum() == 0:
            rec["undecidable"] = "이 구간에 질의 자격 단위가 없다 — 참조 판정 불가 [D-19]"
            rows.append(rec)
            continue
        w = tk_w[sel].astype(np.float64)
        tot = w.sum(axis=1, keepdims=True)
        rec["topk_coverage"] = float(np.mean(tot))      # 상위 k가 담은 전체 질량
        wn = w / np.maximum(tot, 1e-12)                 # 상위 k 안에서의 몫
        sg = tk_seg[sel]
        mass = np.zeros(len(segs))
        for j in range(len(segs)):
            mass[j] = float(np.mean(np.where(sg == j, wn, 0.0).sum(axis=1)))
        rec["mass_by_segment"] = [round(float(x), 4) for x in mass]
        exp = expected(sel)
        rec["expected_by_segment"] = [round(float(x), 4) for x in exp]
        order = np.argsort(-mass)[:N_REF]
        top = [{"seg": int(j), "share": round(float(mass[j]), 4),
                "expected": round(float(exp[j]), 4),
                "lift": (round(float(mass[j] / exp[j]), 2) if exp[j] > 1e-9 else None),
                "self": bool(j == i)}
               for j in order if mass[j] > 0]
        rec["top"] = top
        rec["residual_segments"] = round(float(1.0 - sum(t["share"] for t in top)), 4)
        # **자기 구간 참조는 정당하고 다른 것이다** — `τ ≤ t − m`(1마디)이므로 같은
        # 구간 안에서 한 마디 이상 전을 가리키는 것이고, 뜻은 "이 구간 **안에서**
        # 반복되고 있다"다. 구간 간 참조와 섞어 읽으면 안 되므로 따로 낸다
        rec["self_reference"] = round(float(mass[i]), 4)
        # ⚠ **[L-30] — 구성상 참을 증거로 세지 않는다.** 첫 구간은 바깥 과거가
        # 아예 없어서 자기 참조가 **강제된다**. 1.00이 나와도 관측이 아니다
        rec["structural_self_only"] = bool(i == 0)
        # **"앞의 계속" 라벨은 구조적으로만 붙는다** — 최빈 과거 = 직전 구간
        rec["continuation"] = bool(top and top[0]["seg"] == i - 1)
        rows.append(rec)
    return rows


# ─────────────────────────────────────────────────────────── 경향

def trend(s, segs: list[tuple[float, float]]) -> dict:
    """차원별 구간 중앙값의 **트랙 내 백분위**. 절대값을 안 쓴다.

    백분위는 그 차원의 **전 프레임 분포** 안에서 잰다 — 구간 7개 안에서 순위를
    매기면 값이 p0·p14·p29…로 뭉툭해져 경향이 안 보인다.
    """
    t = np.asarray(s.times, dtype=float)
    X = np.asarray(s.X, dtype=np.float64)
    srt = np.sort(X, axis=0)
    out: dict = {"names": list(s.names), "pct": [], "median": []}
    for a, b in segs:
        m = (t >= a) & (t < b)
        if not m.any():
            out["pct"].append([None] * X.shape[1])
            out["median"].append([None] * X.shape[1])
            continue
        med = np.median(X[m], axis=0)
        pct = [float(np.searchsorted(srt[:, d], med[d], side="left")) / len(srt) * 100.0
               for d in range(X.shape[1])]
        out["pct"].append([round(x, 1) for x in pct])
        out["median"].append([round(float(x), 6) for x in med])
    return out


# ─────────────────────────────────────────────────────────── 예측 Z

def score_z(track: str, cv: dict, s, segs: list[tuple[float, float]],
            rng) -> dict:
    """사전 등록 `(t, τ)` 쌍이 **구간 참조로도** 회수되는가 ([M-24] 재사용).

    **Z는 새 증거가 아니다** — 프레임 점 단위 회수는 이미 3/5로 관측돼 있다
    (§4-d). Z가 묻는 것은 **구간 집계가 그 신호를 보존하는가**이고, 성립해도
    강한 진술로 안 쓴다 ([D-25]).

    바닥은 **같은 길이·같은 개수의 무작위 과거 구간 배치**다 — §7-a가 크기
    교락으로 자기 대조축을 문 전철을 밟지 않으려고 **길이와 개수를 둘 다**
    맞춘다 ([L-33]).
    """
    if track != ps.PAIRS_TRACK:
        return {"skipped": f"사전 등록 쌍은 {ps.PAIRS_TRACK}에만 있다"}

    tk_t, tk_w = ps.topk_times({"topk_idx": cv["topk"]["idx"],
                               "topk_w": cv["topk"]["w"], "unit_edges": s.edges})
    q_t = np.asarray(cv["times"], dtype=float)
    m_s = float(s.m_units) * float(s.unit_s)
    u0 = s.edges[:-1]
    K = pred.K_CONTEXT

    rows = []
    for p in ps.PAIRS:
        ta, tb = p["t_span"]
        ua, ub = p["tau_span"]
        i = seg_of(0.5 * (ta + tb), segs)
        sel = (q_t >= segs[i][0]) & (q_t < segs[i][1])
        rec: dict = {"raw": p["raw"], "t_span": [ta, tb], "tau_span": [ua, ub],
                     "t_segment": i, "n_query_units": int(sel.sum())}
        if sel.sum() == 0:
            rec["undecidable"] = "t 구간에 질의 자격 단위가 없다 [D-19]"
            rows.append(rec)
            continue

        # ── [D-18] 천장을 **먼저** 낸다 ([M-35])
        elig = (np.arange(len(u0)) >= K - 1) & (u0 <= float(q_t[sel].min()) - m_s)
        n_elig = int(((u0 >= ua) & (u0 < ub) & elig).sum())
        rec["n_tau_eligible_units"] = n_elig
        if n_elig == 0:
            rec["undecidable"] = ("τ 구간에 후보 자격 단위가 0개 — 천장이 0이다. "
                                  "관측 0을 '안 가리켰다'로 읽으면 안 된다 [D-19] [M-35]")
            rows.append(rec)
            continue

        w = tk_w[sel].astype(np.float64)
        wn = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        tt = tk_t[sel]

        # τ와 겹치는 **구간들**이 관측 대상이다 — 점이 아니라 구간 참조를 잰다
        tgt = [j for j, (a, b) in enumerate(segs) if b > ua and a < ub]
        rec["tau_segments"] = tgt
        hit = np.zeros_like(wn, dtype=bool)
        for j in tgt:
            hit |= (tt >= segs[j][0]) & (tt < segs[j][1])
        obs = float(np.mean((hit * wn).sum(axis=1)))
        rec["observed"] = round(obs, 4)

        # ── 바닥: 같은 **길이**·같은 **개수**의 무작위 과거 구간 배치
        durs = [segs[j][1] - segs[j][0] for j in tgt]
        hi = float(q_t[sel].min()) - m_s
        null = []
        if hi > sum(durs):
            for _ in range(N_NULL):
                # 겹치지 않게 배치한다 — 남는 여백을 무작위로 나눠 사이사이 끼운다.
                # 구간 **개수**와 각 **길이**가 관측과 같고 위치만 무작위다
                gaps = rng.random(len(durs) + 1)
                gaps = gaps / gaps.sum() * (hi - sum(durs))
                pos, h2 = float(gaps[0]), np.zeros_like(wn, dtype=bool)
                for gi, d in enumerate(durs):
                    h2 |= (tt >= pos) & (tt < pos + d)
                    pos += d + float(gaps[gi + 1])
                null.append(float(np.mean((h2 * wn).sum(axis=1))))
        if len(null) < N_NULL:
            rec["undecidable"] = "τ 길이 합을 옮길 자리가 없다 — 바닥을 못 낸다 [D-19]"
            rows.append(rec)
            continue
        null = np.asarray(null)
        rec["null_p95"] = round(float(np.percentile(null, 95)), 4)
        rec["null_mean"] = round(float(null.mean()), 4)
        rec["beats_floor"] = bool(obs > rec["null_p95"])
        rows.append(rec)

    got = [r for r in rows if "beats_floor" in r]
    n_hit = sum(r["beats_floor"] for r in got)
    n_und = len(rows) - len(got)
    # ⚠ **[L-30] — 쌍이 몇 개의 서로 다른 관측으로 접히는가.** 여러 쌍의 `t`가 같은
    # 구간에 들어가고 `τ`도 같은 구간을 가리키면 그 쌍들은 **구성상 같은 값**이
    # 된다. 5개를 세면서 실제로는 2개를 재고 있을 수 있으므로 반드시 적는다
    seen = {(r["t_segment"], tuple(r.get("tau_segments") or [])) for r in got}
    return {"rows": rows, "n_scored": len(got), "n_beats_floor": n_hit,
            "n_undecidable": n_und,
            "n_distinct_cells": len(seen),
            "collapse_note": ("서로 다른 쌍이라도 `t` 구간과 `τ` 구간이 같으면 "
                              "**구성상 같은 값**이다. 독립 관측 수는 "
                              f"{len(seen)}이지 {len(got)}이 아니다 [L-30]"),
            "rule": "5개 쌍 중 3개 이상이 무작위 배치 p95 초과면 성립",
            "verdict": ("판정 불가 — 천장 0인 쌍이 3개 이상이다 [D-19] [M-35]"
                        if n_und >= 3 else "성립" if n_hit >= 3 else "불성립"),
            "note": ("**Z는 새 증거가 아니다** — 프레임 점 단위 회수는 이미 3/5로 "
                     "관측돼 있다(§4-d). 구간 집계가 그 신호를 보존하는가의 계기 "
                     "점검이고 성립해도 강한 진술로 안 쓴다 [D-25]")}


# ─────────────────────────────────────────────────────────── 실행

def run_track(p: Path, device: str, cite: dict) -> dict:
    rec: dict = {"track": p.stem}
    bars = mr.build_track(p, device=device, scales=["bar"]).get("bar")
    if bars is None:
        return {**rec, "skipped": "bar 단위가 8개 미만"}
    span = float(bars.edges[-1])
    deg = pred.degenerate_units(bars)
    cv_b = cit.curves(bars, cand_mask=~deg,
                      lag=max(int(bars.m_units), pred.K_CONTEXT))
    if cv_b is None:
        return {**rec, "skipped": "bar 자격 통과 질의가 없다"}

    edges, dropped = boundaries(cv_b, span)
    segs = segments_from(edges, span)
    rec["span_s"] = round(span, 3)
    rec["K_seg"] = K_SEG
    rec["boundaries_s"] = [round(float(x), 3) for x in edges]
    rec["n_segments"] = len(segs)
    rec["dropped_peaks"] = dropped
    rec["n_dropped_peaks"] = len(dropped)
    rec["segments_s"] = [[round(a, 3), round(b, 3)] for a, b in segs]
    rec["segment_rel_length"] = [
        round((b - a) / float(np.median([y - x for x, y in segs])), 3) for a, b in segs]

    # ── 자격 3(6조건 재현)은 **딱지**다. citation.json에서 가져온다 (하드 필터 아님)
    cj = cite.get(p.stem, {})
    pkq = np.asarray(cj.get("peaks_qualified_s", []), dtype=float)
    rep = np.asarray(cj.get("reproduction_counts", []), dtype=float)
    n_cond = max(1, int(cj.get("conditions_ran", 6)) - 1)
    tags = []
    for t in edges:
        if len(pkq) and len(rep) == len(pkq):
            k = int(np.argmin(np.abs(pkq - t)))
            tags.append({"t": round(float(t), 3),
                         "reproduced": int(rep[k]), "of": n_cond,
                         "matched_citation_peak_s": round(float(pkq[k]), 3),
                         "delta_s": round(float(abs(pkq[k] - t)), 4)})
        else:
            tags.append({"t": round(float(t), 3), "reproduced": None, "of": n_cond})
    rec["boundary_reproduction"] = tags

    # ── 프레임 스케일: 참조와 경향
    fr = mr.build_track(p, device=device, scales=["frame"]).get("frame")
    if fr is None:
        return {**rec, "skipped_frame": "frame 단위가 8개 미만"}
    cv_f = cit.curves(fr, cand_mask=~pred.degenerate_units(fr),
                      lag=max(int(fr.m_units), pred.K_CONTEXT))
    if cv_f is None:
        return {**rec, "skipped_frame": "frame 자격 통과 질의가 없다"}

    rec["reference"] = reference(cv_f, fr, segs)
    rec["trend"] = trend(fr, segs)
    rec["causal"] = bool(fr.causal)
    rec["noncausal_span_s"] = fr.noncausal_span_s
    rec["Z"] = score_z(p.stem, cv_f, fr, segs, np.random.default_rng(SEED))
    return rec


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-a 구간 분절 · 참조 · 경향")
    ap.add_argument("--track")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="segments.json")
    args = ap.parse_args()

    print("§8-a 구간 분절 — 선언은 커밋 d32a34f + 34c9871에 잠겨 있다\n")
    print("⚠ causal:false — 경계가 격자를 탄다 ([M-27] [R-09])")
    print("⚠ 경계는 `B` 극값 선택이라 [L-28] 오염 계급에 걸린다. 봉우리 집합을")
    print("   쓰므로 §6-g의 단일 극값보다 분산되지만 **소거는 아니다**")
    print("⚠ 구간 경계는 **마스터 판본에 의존할 것이다** ([L-31] — 같은 연주 두")
    print("   마스터에서 인용 자리가 32.6 s 움직였다)\n")

    cite = {}
    cj = OUT / "citation.json"
    if cj.exists():
        d = json.loads(cj.read_text(encoding="utf-8"))
        cite = {r["track"]: r for r in d.get("scale", {}).get("bar", {}).get("tracks", [])}
    else:
        print("⚠ out/citation.json이 없다 — 경계의 6조건 재현 딱지를 못 단다\n")

    doc: dict = {"declared_commit": ["d32a34f", "34c9871"], "lens": LENS,
                 "K_seg": K_SEG, "n_ref": N_REF, "causal": False,
                 "K_seg_source": ("out/citation.json 트랙별 자격 봉우리 수의 최솟값. "
                                  "데이터에서 온 값이고 **매칭자에게 비공개**한다"),
                 "track": {}}
    for p in mr.target_paths(args.track):
        r = run_track(p, args.device, cite)
        doc["track"][p.stem] = r
        if "segments_s" not in r:
            print(f"▸ {p.stem[:30]:32}{r.get('skipped', r.get('skipped_frame'))}")
            continue
        print(f"▸ {p.stem[:30]:32}구간 {r['n_segments']}개 · 버린 봉우리 "
              f"{r['n_dropped_peaks']}개 · 경계 "
              + " ".join(f"{x:.1f}" for x in r["boundaries_s"]))
        for row in r.get("reference", []):
            if "top" not in row:
                print(f"   구간 {row['seg']}  판정 불가")
                continue
            ref = " · ".join(
                "구간{} {:.2f}/기대{:.2f}{}".format(
                    t["seg"], t["share"], t["expected"],
                    "" if t["lift"] is None else f" ×{t['lift']:.2f}")
                for t in row["top"])
            print(f"   구간 {row['seg']}  참조 {ref} · 나머지 "
                  f"{row['residual_segments']:.2f} · 상위k 담은 질량 "
                  f"{row['topk_coverage']:.2f}"
                  + ("  [앞의 계속]" if row["continuation"] else ""))
        z = r.get("Z", {})
        if "verdict" in z:
            print(f"   ━━ 예측 Z  {z['n_beats_floor']}/{z['n_scored']} "
                  f"(판정 불가 {z['n_undecidable']}) → **{z['verdict']}**")
        print()

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"→ out/{args.json}")


if __name__ == "__main__":
    main()
