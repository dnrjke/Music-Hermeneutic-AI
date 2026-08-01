"""§8-j — 분절기를 `B`에서 갈아탄다. **선언은 커밋 `36468c6`에 잠겨 있다.**

## 순환을 피하는 방법 — 선택 근거를 **기전**에 둔다

*"`bandratio:2000`이 주석 사건에서 계단이 서니까 분절기로 쓰자"*는 **못 쓴다.**
주석으로 고르고 주석 유래 `(t, τ)`로 채점하면 순환이다. 대신:

> 분절 경계는 곡을 **분할**해야 하므로 근거가 되는 양은 **전 구간에 정의되고
> 극값 편향이 없어야** 한다. `B(t)`는 베이즈 **갱신량**이라 정의상 봉우리
> 찾기이고 갱신이 빠른 구간(빌드·드롭)에 구조적으로 몰린다(§8-b 실측).
> `bandratio:2000`은 매 프레임의 **상태량**이고, 그 **변화점**은 상태가 바뀌는
> 곳마다 생기므로 곡 전체에 분포할 이유가 있다.

**이 진술은 주석을 한 번도 안 쓰고, 주석 없이 검사된다** (예측 AO).

## 세 조건 — 경계 개수를 셋 다 맞춘다 ([L-33])

    C1  `B` 최대 상위 6            §8-b 그대로. 기준선
    C2  `bandratio:2000` 변화점 상위 6
    C3  **무작위 경계 6개 × 200회**  바닥. §8-b는 이 바닥을 안 냈다

## 예측

    AO (본·주석무관)  C2 경계가 C1보다 곡 전체에 고르게 — 최장 구간 상대 길이
    AP (본·주석유래)  C2의 Z 회수가 C3 p95 초과
    AQ (대조·감사)    C1도 같은 바닥에 — §8-b 실패가 `B` 탓인지 분절 자체 탓인지

**AQ가 §8-b에 대한 감사다.** §8-b는 무작위 경계 바닥을 안 냈고, 그래서
*"`B` 분절이 나빴다"*와 *"이 코퍼스에서 구간 참조로는 못 회수한다"*를 못 갈랐다.

⚠ **먼저 밝힌다** — §8-e에서 `bandratio`가 주석 사건과 결합하는 것을 이미 봤다.
**AP는 완전히 위험한 예측이 아니다.** 위험을 지는 것은 AO다.

용법:

    python src/segmenter_compare.py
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
import segments as seg          # noqa: E402
import transient_intrinsic as ti  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

DIM = "bandratio:2000"      # §8-g에서 **전역** 좌표로 확인된 것
STEP_S = ti.STEP_S          # 1.5 s — §8-c/d/e와 같은 값. 새 파라미터가 아니다
K_SEG = seg.K_SEG           # 6. §8-a에서 잠긴 값. 여기서 바꾸면 조건 비교가 깨진다
N_RANDOM = 200
SEED = 20260801


def change_curve_signed(z: np.ndarray, fps: float) -> np.ndarray:
    """`중앙(뒤 1.5 s) − 중앙(앞 1.5 s)`. **절댓값을 씌우기 직전의 값**이다.

    §10-a가 이 부호를 쓴다 — 응답자 요구(*"소리가 등장하는 것과 퇴장하는 경우를
    구분"*)와 §8-f의 AK가 남긴 자리. **크기는 `change_curve`와 비트 단위로 같다**
    (`change_curve`가 이 함수의 절댓값이다).

    ⚠ **축 하나의 부호에 「등장/퇴장」의 뜻이 붙지 않는다.** `centroid`가 오른 것이
    등장인지 퇴장인지는 축마다 다르고 우리는 모른다 — AK가 그것 때문에 죽었다.
    §10-a는 축 극성을 안 쓰고 **벡터 방향만** 쓴다.
    """
    from scipy.ndimage import median_filter

    W = int(round(STEP_S * fps))
    W += 1 - (W % 2)                       # 홀수로 — origin 대칭을 위해
    before = median_filter(z, size=W, origin=W // 2, mode="nearest")
    after = median_filter(z, size=W, origin=-(W // 2), mode="nearest")
    return after - before


def change_curve(z: np.ndarray, fps: float) -> np.ndarray:
    """`|중앙(뒤 1.5 s) − 중앙(앞 1.5 s)|`를 **전 프레임에서**.

    §8-c/d/e가 사건 시각 하나에서 재던 것과 **같은 정의**를 곡선으로 편 것이다.
    이동 중앙값 두 개로 만든다 — 프레임마다 다시 정렬하면 5만 프레임에서 못 쓴다.
    """
    return np.abs(change_curve_signed(z, fps))


def top_boundaries(curve: np.ndarray, times: np.ndarray, min_gap_s: float,
                   span: float, k: int) -> np.ndarray:
    """봉우리 중 **곡선값 상위 `k`**를 시각순으로. §5-d의 `B` 최대 선택과 같은 형태."""
    pk = pred.peaks(curve, times, min_gap_s=min_gap_s)
    if not len(pk):
        return np.array([])
    m = np.isin(times, pk)
    v = np.where(m, np.nan_to_num(curve, nan=-np.inf), -np.inf)
    order = np.argsort(-v)[:k]
    e = np.sort(times[order])
    return e[(e > 0) & (e < span)]


def longest_rel(segs: list[tuple[float, float]], span: float) -> float:
    """**최장 구간의 상대 길이.** 커버리지 지표 — 주석을 안 쓴다."""
    return max(b - a for a, b in segs) / span if segs and span > 0 else 1.0


def z_statistic(cv: dict, s, segs: list[tuple[float, float]]) -> float | None:
    """사전 등록 `(t, τ)` 쌍의 **회수 질량 평균**. 조건 간 비교용 스칼라.

    §8-b는 쌍마다 τ를 옮기는 바닥을 썼다. 여기서는 **경계를 흔드는 바닥**(C3)과
    견주므로 통계량은 관측 질량 그 자체다 — 두 바닥은 **다른 것을 통제한다.**
    """
    tk_t, tk_w = ps.topk_times({"topk_idx": cv["topk"]["idx"],
                                "topk_w": cv["topk"]["w"], "unit_edges": s.edges})
    q_t = np.asarray(cv["times"], dtype=float)
    m_s = float(s.m_units) * float(s.unit_s)
    u0 = s.edges[:-1]
    K = pred.K_CONTEXT
    vals = []
    for p in ps.PAIRS:
        ta, tb = p["t_span"]
        ua, ub = p["tau_span"]
        i = seg.seg_of(0.5 * (ta + tb), segs)
        sel = (q_t >= segs[i][0]) & (q_t < segs[i][1])
        if sel.sum() == 0:
            continue
        elig = (np.arange(len(u0)) >= K - 1) & (u0 <= float(q_t[sel].min()) - m_s)
        if int(((u0 >= ua) & (u0 < ub) & elig).sum()) == 0:
            continue                                   # [M-35] 천장 0
        w = tk_w[sel].astype(np.float64)
        wn = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        tt = tk_t[sel]
        hit = np.zeros_like(wn, dtype=bool)
        for j, (a, b) in enumerate(segs):
            if b > ua and a < ub:
                hit |= (tt >= a) & (tt < b)
        vals.append(float(np.mean((hit * wn).sum(axis=1))))
    return float(np.mean(vals)) if vals else None


def run_track(p: Path, device: str, rng) -> dict:
    rec: dict = {"track": p.stem}
    bars = mr.build_track(p, device=device, scales=["bar"]).get("bar")
    fr = mr.build_track(p, device=device, scales=["frame"]).get("frame")
    if bars is None or fr is None:
        return {**rec, "skipped": "단위가 모자라다"}
    span = float(bars.edges[-1])
    rec["span_s"] = round(span, 3)

    # ── C1 — `B` 최대 상위 6 (§8-b 그대로)
    cv_b = cit.curves(bars, cand_mask=~pred.degenerate_units(bars),
                      lag=max(int(bars.m_units), pred.K_CONTEXT))
    e1, _ = seg.boundaries(cv_b, span) if cv_b else (np.array([]), [])

    # ── C2 — `bandratio:2000` 변화점 상위 6
    names = list(fr.names)
    z = ti._z(np.asarray(fr.X[:, names.index(DIM)], dtype=np.float64))
    fps = 1.0 / float(np.median(np.diff(fr.times)))
    curve = change_curve(z, fps)
    e2 = top_boundaries(curve, np.asarray(fr.times, dtype=float),
                        max(2.0, 2 * float(bars.unit_s)), span, K_SEG)

    # ── 프레임 곡선 (Z 채점용) — 한 번만 낸다
    cv_f = cit.curves(fr, cand_mask=~pred.degenerate_units(fr),
                      lag=max(int(fr.m_units), pred.K_CONTEXT))

    out = {}
    for name, e in (("C1_B", e1), ("C2_bandratio", e2)):
        segs = seg.segments_from(np.asarray(e, dtype=float), span)
        out[name] = {"boundaries_s": [round(float(x), 3) for x in e],
                     "n_segments": len(segs),
                     "longest_rel": round(longest_rel(segs, span), 4),
                     "z_stat": (None if cv_f is None
                                else z_statistic(cv_f, fr, segs))}

    # ── C3 — 무작위 경계 200회. **경계 개수를 맞춘다** ([L-33])
    lr, zs = [], []
    for _ in range(N_RANDOM):
        e = np.sort(rng.uniform(0.0, span, K_SEG))
        segs = seg.segments_from(e, span)
        lr.append(longest_rel(segs, span))
        if cv_f is not None:
            v = z_statistic(cv_f, fr, segs)
            if v is not None:
                zs.append(v)
    out["C3_random"] = {
        "n": N_RANDOM,
        "longest_rel_p05": round(float(np.percentile(lr, 5)), 4),
        "longest_rel_median": round(float(np.median(lr)), 4),
        "z_stat_p95": (round(float(np.percentile(zs, 95)), 4) if zs else None),
        "z_stat_median": (round(float(np.median(zs)), 4) if zs else None)}
    rec["conditions"] = out
    return rec


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-j 분절기 대조")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="segmenter_compare.json")
    args = ap.parse_args()

    print("§8-j — 분절기를 `B`에서 갈아탄다. 선언은 커밋 36468c6에 잠겨 있다\n")
    print("⚠ 선택 근거는 **기전**이다 — 주석 결합을 근거로 쓰지 않는다 (순환)")
    print("⚠ **AP는 완전히 위험한 예측이 아니다** — §8-e에서 `bandratio`가 주석")
    print("   사건과 결합하는 것을 이미 봤다. 위험을 지는 것은 **AO**다\n")

    rng = np.random.default_rng(SEED)
    doc: dict = {"declared_commit": "36468c6", "dim": DIM, "K_seg": K_SEG,
                 "step_s": STEP_S, "n_random": N_RANDOM, "track": {}}
    for p in mr.target_paths(None):
        r = run_track(p, args.device, rng)
        doc["track"][p.stem] = r
        if "conditions" not in r:
            print(f"▸ {p.stem[:30]:32}{r.get('skipped')}")
            continue
        c = r["conditions"]
        print(f"▸ {p.stem[:30]:32}span {r['span_s']:.0f}s")
        for k in ("C1_B", "C2_bandratio"):
            zz = c[k]["z_stat"]
            print(f"   {k:14}최장 구간 {c[k]['longest_rel']:.3f} · Z 통계 "
                  f"{'—' if zz is None else f'{zz:.4f}'} · 경계 "
                  + " ".join(f"{x:.0f}" for x in c[k]["boundaries_s"]))
        c3 = c["C3_random"]
        zp = c3["z_stat_p95"]
        print(f"   {'C3_random':14}최장 구간 중앙 {c3['longest_rel_median']:.3f} "
              f"(p05 {c3['longest_rel_p05']:.3f}) · Z p95 "
              f"{'—' if zp is None else f'{zp:.4f}'}")

    # ── 채점. AO → AP → AQ
    rows = [r for r in doc["track"].values() if "conditions" in r]
    ao = [(r["track"], r["conditions"]["C1_B"]["longest_rel"],
           r["conditions"]["C2_bandratio"]["longest_rel"]) for r in rows]
    n_better = sum(c2 < c1 for _, c1, c2 in ao)
    doc["AO"] = {"rows": [{"track": t, "C1": a, "C2": b} for t, a, b in ao],
                 "n_better": n_better, "n": len(ao),
                 "rule": "C2의 최장 구간 상대 길이가 C1보다 작다 — 4트랙 전부",
                 "note": "**주석을 안 쓴다.** 위험을 지는 예측이 이것이다",
                 "verdict": ("성립" if ao and n_better == len(ao) else
                             "불성립 — **기전 진술이 틀렸다.** 구제하지 않는다")}
    print(f"\n━━ AO (본·주석무관) — C2 경계가 더 고르게 분포하는가")
    for t, a, b in ao:
        print(f"   {t[:30]:32}C1 {a:.3f} → C2 {b:.3f}  {'○' if b < a else '×'}")
    print(f"   {n_better}/{len(ao)} → **{doc['AO']['verdict']}**")

    def _vs_floor(key):
        got = [(r["track"], r["conditions"][key]["z_stat"],
                r["conditions"]["C3_random"]["z_stat_p95"]) for r in rows]
        got = [(t, a, b) for t, a, b in got if a is not None and b is not None]
        n = sum(a > b for _, a, b in got)
        return {"rows": [{"track": t, "z": a, "floor_p95": b} for t, a, b in got],
                "n_beats": n, "n": len(got),
                "verdict": ("판정 불가 — 채점 가능한 트랙이 없다 [D-19]" if not got
                            else "성립" if n == len(got) else "불성립")}

    doc["AP"] = {**_vs_floor("C2_bandratio"),
                 "rule": "C2의 Z 통계가 무작위 경계 p95 초과",
                 "caveat": "§8-e를 이미 봤으므로 완전히 위험한 예측이 아니다"}
    doc["AQ"] = {**_vs_floor("C1_B"),
                 "rule": "C1도 같은 바닥에 — §8-b 실패가 `B` 탓인지 분절 자체 탓인지",
                 "note": ("C1도 못 넘으면 §8-b의 Z 불성립은 **분절기 탓이 아니라 "
                          "이 코퍼스에서 구간 참조로 회수가 안 된다**는 뜻이다")}
    for nm in ("AP", "AQ"):
        r = doc[nm]
        print(f"━━ {nm} — {r['n_beats']}/{r['n']} → **{r['verdict']}**")
        for x in r["rows"]:
            print(f"   {x['track'][:30]:32}Z {x['z']:.4f} vs 바닥 p95 "
                  f"{x['floor_p95']:.4f}  {'○' if x['z'] > x['floor_p95'] else '×'}")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
