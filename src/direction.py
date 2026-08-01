"""§10-a — **변화 곡선에 방향.** 선언은 HANDOFF §13에 잠겨 있다.

## 무엇을 묻는가

응답자가 §9-b 로그 20번에서 제기했다 — *"소리가 **등장하는 것과 퇴장하는 경우를
구분** 가능해야 할 필요성."* §8-f의 AK가 부호를 물었다 죽으면서 *"방향을 다루려면
새 선언"*으로 남긴 자리다.

## ⚠ 축 극성 의미론을 안 쓴다 — AK가 그것 때문에 죽었다

`centroid`가 올랐다는 것이 「등장」인지 「퇴장」인지는 **축마다 다르고 우리는
모른다.** AK는 *"새 음원이 들어오면 2–8 kHz 점유가 오른다"*고 적었는데 **교체
사건이 몫을 양쪽으로 움직였다.**

그래서 축의 부호에 뜻을 붙이지 않고 **벡터의 방향만** 쓴다:

    d(m) = [중앙(뒤) − 중앙(앞)]  for a ∈ A_m       (z 단위, 절댓값 없음)
    cos(m, m′)                    공통 축 A_m ∩ A_m′ 위에서

**등장과 퇴장이 이 좌표계에서 구분 가능하다면**, 어떤 재료가 들어온 자리와 그것이
빠진 자리는 서로 반대 방향이어야 한다. 구간은 언급 사이 간격이므로 **인접 언급
쌍(lag 1)**이 「들어옴 → 빠짐」의 후보다.

## ⚠ 차분은 원래 음의 자기상관을 만든다 — 바닥이 그것을 받는다

`d`는 이동 중앙값 두 개의 **차**다. 차분 계열은 구성상 lag-1 자기상관이 음수로
간다. **그래서 「lag 1이 음수다」만으로는 아무것도 안 선다.**

바닥을 같은 곡선에서 받는다 ([M-42]) — 쌍마다 **간격 `g`와 공통 축 집합 `S`를
그대로 두고 시각만 무작위로** 옮겨 같은 계산을 돌린다. 판정은 **언급 쌍 vs 간격
매칭 무작위 쌍**의 차이로만 한다.

## 예측 (HANDOFF §13)

    BL  천장·계기   공통 축 ≥ 2인 lag-1 쌍이 트랙당 20건 이상 · |cos| 포화 < 80%
    BM  본          언급 lag-1 cos 중앙 < 간격 매칭 무작위 쌍 중앙. 단측 p < 0.05
    BN  대조·누설   lag 1이 lag 2·3보다 더 음수 — 아니면 「인접은 원래 반대」다
    BO  보고만      주석 어휘 코딩 대비. **판정에 안 쓴다** (퇴장 n이 없다)

용법:

    python src/direction.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod      # noqa: E402
import multirate as mr            # noqa: E402
import segmenter_compare as sc    # noqa: E402
import transient_intrinsic as ti  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

LAGS = (1, 2, 3)              # BN이 요구하는 대조. 선언에 잠겨 있다
MIN_COMMON = 2                # 공통 축 1개면 cos = ±1로 자명하다
MIN_PAIRS = 20                # BL ① 트랙당 하한
SATURATE_ABS = 0.95           # BL ② |cos| > 이 값이 80% 넘으면 포화
SATURATE_FRAC = 0.80
N_NULL = 2000                 # 간격 매칭 무작위 쌍 재현 횟수
N_BOOT = 2000                 # BN 부트스트랩
SEED = 20260801

# ── BO 코딩 규칙. **어휘 기반이고 기계적이다.** 결과를 보고 안 고친다 ([D-21])
#    ⚠ 주석 어휘를 읽은 뒤에 적었다 — 라벨(독립변수) 쪽이지 기계 값 쪽이 아니지만
#    **BO를 판정에 안 쓰는 이유 하나가 이것**이다 (HANDOFF §13 「알고 있는 한계」)
CODE_EXIT = ("페이드아웃", "없애는", "빠지고", "사라", "종료", "끝남", "쉬는")
CODE_ENTER = ("등장", "출현", "시작", "추가", "덧붙", "겹쳐")
CODE_SWAP = ("전환", "교체", "변주", "변형", "바꾸는", "혼합")


# ─────────────────────────────────────────────────────────── 재료

def signed_axes(fr, bar_s: float) -> tuple[np.ndarray, list[str], np.ndarray]:
    """좌표 축마다 **부호 있는** 변화를, ±1마디 창의 **최대 절댓값 자리에서** 미리.

    `gradient.attribution`이 발화를 「1마디 안에 문턱 초과 프레임이 있는가」로
    판정하므로, 값도 **그 창 안에서 |변화|가 최대인 프레임**에서 받는다. 창마다
    다시 훑으면 무작위 바닥 2000회에서 못 쓰므로 **이동 최대/최소로 미리 편다** —
    `|c|`의 최대는 이동 최대와 이동 최소 중 절댓값이 큰 쪽이다.

    반환 `D[i, j]` = 프레임 `i`를 중심으로 한 창에서 축 `j`의 부호 있는 변화.
    """
    from scipy.ndimage import maximum_filter1d, minimum_filter1d

    t = np.asarray(fr.times, dtype=float)
    fps = 1.0 / float(np.median(np.diff(t)))
    W = 2 * int(round(bar_s * fps)) + 1        # ±1마디. 반프레임 차이는 무시한다
    names = list(fr.names)
    D = np.empty((len(t), len(names)), dtype=np.float64)
    for j, nm in enumerate(names):
        z = ti._z(np.asarray(fr.X[:, j], dtype=np.float64))
        c = sc.change_curve_signed(z, fps)
        hi = maximum_filter1d(c, size=W, mode="nearest")
        lo = minimum_filter1d(c, size=W, mode="nearest")
        D[:, j] = np.where(hi >= -lo, hi, lo)
    return D, names, t


def d_at(D: np.ndarray, t: np.ndarray, x: float, cols: np.ndarray) -> np.ndarray:
    """시각 `x`의 창에서 축 `cols`의 부호 있는 변화. 조회 한 번이다."""
    return D[int(np.searchsorted(t, x).clip(0, len(t) - 1)), cols]


def cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return None
    return float(np.dot(a, b) / (na * nb))


# ─────────────────────────────────────────────────────────── 쌍

def pairs_for_lag(mentions: list[dict], D: np.ndarray, names: list[str],
                  t: np.ndarray, lag: int) -> list[dict]:
    """lag-k 언급 쌍. **공통 축 ≥ 2**인 것만 남긴다."""
    col = {nm: j for j, nm in enumerate(names)}
    out = []
    for i in range(len(mentions) - lag):
        m1, m2 = mentions[i], mentions[i + lag]
        common = sorted(set(m1["axes"]) & set(m2["axes"]) & col.keys())
        if len(common) < MIN_COMMON:
            continue
        cols = np.array([col[nm] for nm in common])
        c = cosine(d_at(D, t, m1["t"], cols), d_at(D, t, m2["t"], cols))
        if c is None:
            continue
        out.append({"i": i, "t1": m1["t"], "t2": m2["t"],
                    "gap": round(m2["t"] - m1["t"], 3),
                    "cols": cols, "n_common": len(common),
                    "cos": round(c, 4),
                    "survival": [m1["survival"], m2["survival"]]})
    return out


def null_pooled(tracks: list[dict], lag: int, rng, n: int) -> np.ndarray:
    """**간격 매칭 무작위 쌍**의 cos 중앙값 분포 — 트랙을 **풀링해서**.

    쌍마다 **간격 `g`와 공통 축 집합을 그대로 두고 시각만 옮긴다.** 이것이
    차분의 구성적 음의 자기상관을 바닥으로 받는 방식이다 ([M-42]). 관측이
    풀링 중앙값이므로 바닥도 **같은 방식으로 풀링해서** 낸다.
    """
    plan = []
    for v in tracks:
        prs = v["pairs"][lag]
        if not prs:
            continue
        t, D, bar_s = v["t"], v["D"], v["bar_s"]
        lo, hi = float(t[0]) + bar_s, float(v["span"]) - bar_s
        for p in prs:
            if hi - p["gap"] > lo:
                plan.append((D, t, lo, hi - p["gap"], p["gap"], p["cols"]))
    if not plan:
        return np.array([])
    med = np.empty(n, dtype=np.float64)
    for k in range(n):
        vals = []
        for D, t, lo, hi_u, g, cols in plan:
            u = float(rng.uniform(lo, hi_u))
            c = cosine(d_at(D, t, u, cols), d_at(D, t, u + g, cols))
            if c is not None:
                vals.append(c)
        med[k] = np.median(vals) if vals else np.nan
    return med[np.isfinite(med)]


# ─────────────────────────────────────────────────────────── 채점

def score_bl(per_track: dict) -> dict:
    """BL — **잴 수 있는가.** ① 트랙당 쌍 20건 이상 ② |cos|가 포화 안 됨."""
    rows, ok1, ok2 = {}, True, True
    for k, v in per_track.items():
        prs = v["pairs"][1]
        n = len(prs)
        if n:
            sat = float(np.mean([abs(p["cos"]) > SATURATE_ABS for p in prs]))
        else:
            sat = 1.0
        rows[k] = {"n_pairs_lag1": n, "n_mentions": v["n_mentions"],
                   "saturated_frac": round(sat, 3),
                   "median_n_common": int(np.median([p["n_common"] for p in prs]))
                   if n else 0}
        ok1 &= n >= MIN_PAIRS
        ok2 &= sat < SATURATE_FRAC
    return {"per_track": rows, "min_pairs": MIN_PAIRS,
            "saturate_rule": f"|cos| > {SATURATE_ABS} 비율 < {SATURATE_FRAC:.0%}",
            "n_ok": ok1, "saturation_ok": ok2,
            "verdict": ("성립" if ok1 and ok2 else
                        "불성립 — 부호를 실을 자리가 없다. 아래 전부 판정 불가")}


def score_bm(pooled: list[dict], null: np.ndarray) -> dict:
    """BM — **언급 lag-1 cos 중앙 < 간격 매칭 무작위 쌍 중앙.** 풀링 ([M-42])."""
    if not pooled or not len(null):
        return {"undecidable": "쌍이 없다 [D-19]"}
    obs = float(np.median([p["cos"] for p in pooled]))
    p = float((null <= obs).mean())
    return {"n_pairs": len(pooled), "obs_median_cos": round(obs, 4),
            "null_median": round(float(np.median(null)), 4),
            "null_p05": round(float(np.percentile(null, 5)), 4),
            "delta": round(obs - float(np.median(null)), 4),
            "p": round(p, 4),
            "rule": "언급 쌍 cos 중앙 < 간격 매칭 무작위 쌍, 단측 p < 0.05",
            "verdict": ("성립" if p < 0.05 else
                        "불성립 — 이 좌표계는 등장과 퇴장을 반대 방향으로 안 적는다")}


def score_bn(delta: dict, boot: dict) -> dict:
    """BN — **lag 1이 lag 2·3보다 더 음수인가.**

    같으면 「인접 언급은 원래 반대」라는 **일반 현상**이고 구간 구조가 아니다.
    """
    if 1 not in delta or not all(l in delta for l in LAGS):
        return {"undecidable": "lag 셋이 다 안 나왔다 [D-19]"}
    ok = all(delta[1] < delta[l] for l in LAGS if l != 1)
    ci_ok = all(boot[l]["ci95"][1] < 0 for l in LAGS if l != 1)
    return {"delta_by_lag": {str(l): round(delta[l], 4) for l in LAGS},
            "boot_diff_vs_lag1": {str(l): boot[l] for l in LAGS if l != 1},
            "rule": "lag1 델타 < lag2·lag3 델타, 부트스트랩 95% CI 상한 < 0",
            "point_ok": ok, "ci_ok": ci_ok,
            "verdict": ("성립" if ok and ci_ok else
                        "불성립 — 인접이 원래 반대인 것이고 구간 구조가 아니다. "
                        "BM 관측은 남기고 해석만 뺀다 [D-24]")}


def diag_overlap(tracks: list[dict], rng, n: int) -> dict:
    """⚠ **진단 — 창 겹침.** 예측이 아니다. 채점에 안 쓴다 ([D-24] 관측/해석 분리).

    언급은 최소 1마디 간격으로 솎이는데(`gradient.sweep`) 창이 **±1마디**다.
    간격 < 2마디인 쌍은 **두 창이 겹쳐 같은 프레임을 집을 수 있고**, 그러면
    `cos`가 구성상 +1로 간다. 바닥도 같은 간격을 쓰므로 통제되지만, **관측의
    부호가 그 부분집합에서 오는 것인지**는 따로 봐야 한다 — 안 보면 *"방향이
    반대다"*와 *"잴 수 없었다"*를 섞는다 ([D-19]).
    """
    out = {}
    for l in LAGS:
        sub = [dict(p) for v in tracks for p in v["pairs"][l]
               if p["gap"] >= 2 * v["bar_s"]]
        allp = [p for v in tracks for p in v["pairs"][l]]
        tr2 = [{**v, "pairs": {l: [p for p in v["pairs"][l]
                                   if p["gap"] >= 2 * v["bar_s"]]}}
               for v in tracks]
        nl = null_pooled(tr2, l, rng, n)
        out[str(l)] = {
            "n_all": len(allp), "n_nonoverlap": len(sub),
            "frac_overlapping": round(1 - len(sub) / max(len(allp), 1), 3),
            "obs_median_all": round(float(np.median([p["cos"] for p in allp])), 4)
            if allp else None,
            "obs_median_nonoverlap": round(float(np.median([p["cos"] for p in sub])), 4)
            if sub else None,
            "null_median_nonoverlap": round(float(np.median(nl)), 4) if len(nl) else None,
            "delta_nonoverlap": (round(float(np.median([p["cos"] for p in sub]))
                                       - float(np.median(nl)), 4)
                                 if sub and len(nl) else None)}
    return out


def code_event(note: str) -> str:
    """BO 코딩. **어휘 기반. 여럿 걸리면 「혼합」으로 뺀다.**

    ⚠ **`kind`를 안 쓴다** — 주석자가 §8-h/i에서 `kind`의 신뢰성을 물렸고([L-38]),
    게다가 라벨 어휘 「전환」이 교체 어휘와 글자가 같아 **모든 사건이 교체로**
    쏠린다. 코딩은 **주석자가 자유롭게 쓴 「한 줄」에서만** 받는다.
    """
    hit = [nm for nm, voc in (("퇴장", CODE_EXIT), ("등장", CODE_ENTER),
                              ("교체", CODE_SWAP))
           if any(w in note for w in voc)]
    if len(hit) == 1:
        return hit[0]
    return "혼합" if hit else "불명"


def score_bo(per_track: dict, reg: dict) -> dict:
    """BO — 주석 어휘 코딩 대비. **보고만. 판정에 안 쓴다.**"""
    counts: dict = {}
    by_code: dict = {}
    for k, v in per_track.items():
        a = reg.get(v["source_file"])
        if a is None:
            continue
        ev = [(e.t, code_event(e.note)) for e in a.events]
        for _, c in ev:
            counts[c] = counts.get(c, 0) + 1
        for p in v["pairs"][1]:
            near = [c for tt, c in ev if abs(tt - p["t1"]) < v["bar_s"]]
            if len(near) == 1:
                by_code.setdefault(near[0], []).append(p["cos"])
    return {"event_coding_counts": counts,
            "cos_by_code": {c: {"n": len(v), "median": round(float(np.median(v)), 4)}
                            for c, v in sorted(by_code.items())},
            "coding_rule": {"퇴장": list(CODE_EXIT), "등장": list(CODE_ENTER),
                            "교체": list(CODE_SWAP),
                            "note": "여럿 걸리면 혼합으로 뺀다"},
            "status": "**보고만.** 퇴장 n이 없고 코딩자가 나 하나다 (HANDOFF §13)"}


# ─────────────────────────────────────────────────────────── 실행

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§10-a 변화 곡선의 방향")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gradient", default="gradient.json")
    ap.add_argument("--json", default="direction.json")
    ap.add_argument("--n-null", type=int, default=N_NULL)
    args = ap.parse_args()

    print("§10-a — 변화 곡선에 방향. 선언은 HANDOFF §13\n")
    print("⚠ 축 극성 의미론을 **안 쓴다** — AK가 그것 때문에 죽었다. 벡터 방향만")
    print("⚠ 차분은 원래 음의 자기상관을 만든다 — 바닥은 **간격 매칭 무작위 쌍**")
    print("⚠ BL → BM → BN 순. BO는 보고만\n")

    grad = json.loads((OUT / args.gradient).read_text(encoding="utf-8"))
    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    rng = np.random.default_rng(SEED)

    per_track: dict = {}
    for p in mr.target_paths(None):
        g = grad["track"].get(p.stem)
        if not g or "mentions" not in g:
            print(f"▸ {p.stem[:30]:32}gradient.json에 언급이 없다 — 건너뛴다")
            continue
        fr = mr.build_track(p, device=args.device, scales=["frame"]).get("frame")
        if fr is None:
            continue
        bar_s, span = float(g["bar_s"]), float(g["span_s"])
        D, names, t = signed_axes(fr, bar_s)
        prs = {l: pairs_for_lag(g["mentions"], D, names, t, l) for l in LAGS}
        per_track[p.stem] = {"pairs": prs, "n_mentions": g["n_mentions"],
                             "bar_s": bar_s, "span": span,
                             "source_file": p.name, "D": D, "t": t}
        print(f"▸ {p.stem[:30]:32}언급 {g['n_mentions']}건 → "
              + "  ".join(f"lag{l} {len(prs[l])}쌍" for l in LAGS))

    if not per_track:
        print("\n재료가 없다 — 판정 불가 [D-19]")
        return

    # ── BL 먼저. 관문이다
    bl = score_bl(per_track)
    print(f"\n━━ BL (천장·계기) → **{bl['verdict']}**")
    for k, r in bl["per_track"].items():
        print(f"   {k[:30]:32}lag1 {r['n_pairs_lag1']:3}쌍 · 공통축 중앙 "
              f"{r['median_n_common']:2} · |cos|>{SATURATE_ABS} {r['saturated_frac']:.0%}")

    doc = {"declared": "HANDOFF §13", "lags": list(LAGS),
           "min_common_axes": MIN_COMMON, "n_null": args.n_null,
           "seed": SEED, "BL": bl}

    if not bl["verdict"].startswith("성립"):
        doc["BM"] = doc["BN"] = {"undecidable": "BL 불성립 [L-30]"}
        doc["BO"] = score_bo(per_track, reg)
        OUT.mkdir(exist_ok=True)
        (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                                default=float), encoding="utf-8")
        print("\nBL이 죽었다 — BM·BN 판정 불가 [L-30]")
        print(f"\n→ out/{args.json}")
        return

    # ── lag별 관측·바닥. 풀링 ([M-42] — 트랙별 요구를 안 건다, §8-z)
    tracks = list(per_track.values())
    delta, obs_all, null_all, boot_src = {}, {}, {}, {}
    for l in LAGS:
        pooled = [q for v in tracks for q in v["pairs"][l]]
        nl = null_pooled(tracks, l, rng, args.n_null)
        if not pooled or not len(nl):
            continue
        obs = float(np.median([q["cos"] for q in pooled]))
        obs_all[l], null_all[l] = pooled, nl
        delta[l] = obs - float(np.median(nl))
        boot_src[l] = np.array([q["cos"] for q in pooled])
        print(f"\n   lag {l}: 관측 중앙 {obs:+.4f} · 바닥 중앙 "
              f"{float(np.median(nl)):+.4f} · 델타 {delta[l]:+.4f}  (n={len(pooled)})")

    bm = score_bm(obs_all.get(1, []), null_all.get(1, np.array([])))
    print(f"\n━━ BM (본) → **{bm.get('verdict', bm.get('undecidable'))}**")
    if "obs_median_cos" in bm:
        print(f"   관측 {bm['obs_median_cos']:+.4f} vs 바닥 {bm['null_median']:+.4f} "
              f"(p05 {bm['null_p05']:+.4f}) · p = {bm['p']:.4f} · n = {bm['n_pairs']}")

    # ── BN 부트스트랩 — lag1 델타가 lag2·3 델타보다 더 음수인가
    boot: dict = {}
    for l in LAGS:
        if l == 1 or l not in delta:
            continue
        d1, dl = boot_src[1], boot_src[l]
        diff = np.empty(N_BOOT)
        base = np.median(null_all[1]) - np.median(null_all[l])
        for b in range(N_BOOT):
            a = np.median(rng.choice(d1, len(d1), replace=True))
            c = np.median(rng.choice(dl, len(dl), replace=True))
            diff[b] = (a - c) - base
        boot[l] = {"point": round(float(delta[1] - delta[l]), 4),
                   "ci95": [round(float(np.percentile(diff, 2.5)), 4),
                            round(float(np.percentile(diff, 97.5)), 4)]}
    bn = score_bn(delta, boot)
    print(f"━━ BN (대조·누설) → **{bn.get('verdict', bn.get('undecidable'))}**")
    for l, r in bn.get("boot_diff_vs_lag1", {}).items():
        print(f"   lag1 − lag{l} 델타차 {r['point']:+.4f} "
              f"· 95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")

    dg = diag_overlap(tracks, rng, args.n_null)
    print("\n━━ 진단 (채점 아님) — 창 겹침. 간격 ≥ 2마디만 남기면")
    for l, r in dg.items():
        print(f"   lag {l}: 겹침 쌍 {r['frac_overlapping']:.0%} 제외 → n={r['n_nonoverlap']:3}"
              f" · 관측 {r['obs_median_nonoverlap']:+.4f}"
              f" · 바닥 {r['null_median_nonoverlap']:+.4f}"
              f" · 델타 {r['delta_nonoverlap']:+.4f}"
              if r["n_nonoverlap"] else f"   lag {l}: 남는 쌍이 없다")

    bo = score_bo(per_track, reg)
    print("\n━━ BO (보고만) — 주석 어휘 코딩")
    print(f"   코딩 분포 {bo['event_coding_counts']}")
    for c, r in bo["cos_by_code"].items():
        print(f"   {c:4} n={r['n']:3}  cos 중앙 {r['median']:+.4f}")
    print("   ⚠ **판정에 안 쓴다** — 퇴장 n이 없고 코딩자가 하나다")

    doc.update({"lag_delta": {str(k): round(v, 4) for k, v in delta.items()},
                "BM": bm, "BN": bn,
                "diag_window_overlap": dg, "BO": bo})
    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
