"""§6-c MVP-A — 마스터 쌍 불변성. **선언은 커밋 `4ed9d8c`에 잠겨 있다.**

## 왜 이 쌍인가 — 이 코퍼스에서 정답이 존재하는 유일한 자리

`Swift Swing`은 같은 연주의 두 마스터가 다 있다(HANDOFF §5). **"같은 연주"라는
사실 자체가 정답**이고, 이 코퍼스에 정답이 있는 자리는 여기뿐이다.

    integrated  −8.95 → −2.71  (+6.24 dB)
    단기 최저   −66.35 → −32.52 (+33.83 dB)   ← 이 코퍼스 최대 조작
    true peak   −0.24 → +4.37   (클리핑이 새로 생겼다)
    길이        125.43 s → 123.61 s  (−1.82 s)

## 주 endpoint는 **이산**이다 — 조언에서 바꾼 자리

프레임 `B` 곡선 상관을 주로 잡으면 안 된다. 두 마스터는 **같은 연주**라 시간
구조가 동일하고, 따라서 시간 인덱스된 어떤 곡선이든 원형 시프트 null을 이긴다.
그건 *"절차가 마스터링에 불변인가"*가 아니라 *"곡선이 연주에 시간 고정돼
있는가"*를 재고 **후자는 자명하게 참이다** ([L-30]).

정보를 가진 것은 **인용 자리**다 — 단일 이산 선택이고 **실제로 어긋날 수 있다.**
§5의 hub 배율(2.64x/2.64x)이 정보였던 이유가 정확히 그것이다.

## 예측 (선언 `4ed9d8c`)

    R (계기)  포락선 교차상관이 단일 뚜렷한 봉우리 (2위의 1.5배↑, ±3 s 안)
              → 아니면 P·Q 둘 다 판정 불가. **창을 넓혀 구제하지 않는다**
    P (주)    원본의 인용 자리가 정렬 보정 후 리마스터의 자리와 반마디 안에서 일치
    Q (보조)  프레임 `B` Spearman > 원형 시프트 null p95
              → **천장을 먼저 낸다.** 구성상 참이면 판정에서 뺀다

사용:
  python src/master_pair.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import citation as cit         # noqa: E402
import features as feat_mod    # noqa: E402
import multirate as mr         # noqa: E402
import predictor as pred       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

REMASTER = ROOT / "audio" / "target" / "09.Swift Swing (2024 ReMaster).wav"
ORIGINAL = ROOT / "audio" / "control" / "2-11. Swift Swing.wav"
MAX_LAG_S = 3.0            # 선언값. 넓히지 않는다
ENV_FPS = 50               # 포락선 프레임률
SHARP_MIN = 1.5            # 예측 R — 최대 봉우리가 2위의 이 배수 이상
CEILING_PCT = 1.0          # Q 천장 — 이 백분위 미만이면 구성상 참으로 본다
N_NULL = 200               # 원형 시프트 null 개수
MIN_SHIFT_S = 30.0


# ─────────────────────────────────────────────────────────── 계기: 정렬

def envelope(path: Path) -> np.ndarray:
    """50 fps RMS 포락선 (z 표준화).

    **원파형이 아니라 포락선을 쓴다** — 두 마스터가 레벨·EQ·리미팅에서 다르므로
    파형 상관은 그 차이에 지배된다. 포락선은 연주의 시간 구조를 남긴다.
    """
    L, R = feat_mod.read_raw(path)
    x = 0.5 * (L.astype(np.float64) + R.astype(np.float64))
    hop = int(round(feat_mod.SR / ENV_FPS))
    n = len(x) // hop
    e = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-20)
    e = np.log(e)
    return (e - e.mean()) / max(e.std(), 1e-12)


def align(a: np.ndarray, b: np.ndarray) -> dict:
    """`a`를 `b`에 맞추는 지연(초)과 **봉우리 예리도**. 예측 R이 이걸 본다."""
    m = int(round(MAX_LAG_S * ENV_FPS))
    lags = np.arange(-m, m + 1)
    n = min(len(a), len(b))
    r = np.empty(len(lags))
    for i, k in enumerate(lags):
        if k >= 0:
            u, v = a[: n - k], b[k: n]
        else:
            u, v = a[-k: n], b[: n + k]
        r[i] = (np.dot(u, v) / len(u)) if len(u) > ENV_FPS else -np.inf
    # ── 창별 정렬을 **먼저** 본다. 전역 최대는 이 쌍에서 틀렸다
    #
    # 전역 교차상관의 최대는 0.00 s(0.486)인데 바로 옆 −0.30 s가 0.446으로
    # 거의 붙어 있다. **10 s 창으로 나눠 보면 12개 중 11개가 −0.30 s를 고르고
    # 창 상관이 0.81~0.93으로 전역(0.486)보다 훨씬 높다.** 전역 최대가 이웃
    # 봉우리와 구별되지 않을 만큼 가까웠고, 그래서 잘못 골랐다.
    #
    # 창별 중앙값을 쓰고, **창 간 일치도를 예리도와 함께 R의 근거로 낸다.**
    W = int(10 * ENV_FPS)
    wl = []
    for st in range(0, n - W - m, W):
        u = a[st: st + W]
        bb = (-9.0, 0)
        for k in lags:
            v = b[st + k: st + k + W]
            if len(v) != W:
                continue
            c = float(np.dot(u - u.mean(), v - v.mean())
                      / (W * u.std() * max(v.std(), 1e-9)))
            if c > bb[0]:
                bb = (c, int(k))
        wl.append(bb)
    wlags = np.array([k for _, k in wl], dtype=float)
    wcorr = np.array([c for c, _ in wl])
    win_lag = float(np.median(wlags)) / ENV_FPS if len(wlags) else float("nan")
    agree = (float(np.mean(np.abs(wlags / ENV_FPS - win_lag) <= 1.0 / ENV_FPS))
             if len(wlags) else float("nan"))

    best = int(np.argmax(r))
    # 2위 **국소 봉우리** — 최대 봉우리 주변 ±0.5 s를 뺀 나머지에서.
    #
    # ⚠ 처음에 `max(r[mask])`로 썼고 **그게 선언과 다른 계산이었다.** 선언
    # (`4ed9d8c`)은 "2위 **국소 봉우리**"라고 적었는데 구현은 "가드 밖 최대값"을
    # 잡았다. 주 로브가 가드보다 넓으면 **어깨가 잡히고**, 어깨는 경쟁하는 정렬이
    # 아니라 같은 봉우리의 일부다. 실측: 어깨 0.334 vs 진짜 2위 국소 봉우리
    # 0.243 → 예리도가 1.46배 대 2.00배로 갈렸다(문턱 1.5). **선언 문구가 옳고
    # 구현이 틀렸다.** §6-a와 같은 종류의 구현 결함이다.
    guard = int(round(0.5 * ENV_FPS))
    lo, hi = max(0, best - guard), min(len(r), best + guard + 1)
    cand = [i for i in range(1, len(r) - 1)
            if not (lo <= i < hi) and r[i] >= r[i - 1] and r[i] >= r[i + 1]]
    second = float(max(r[i] for i in cand)) if cand else float("nan")
    peak = float(r[best])
    return {"lag_s": win_lag, "global_argmax_lag_s": float(lags[best] / ENV_FPS),
            "peak": peak, "second": second,
            "sharpness": float(peak / second) if second > 0 else float("inf"),
            "at_edge": bool(best in (0, len(lags) - 1)),
            "window_lags_s": (wlags / ENV_FPS).tolist(),
            "window_corr_median": float(np.median(wcorr)) if len(wcorr) else float("nan"),
            "window_agreement": agree, "n_windows": int(len(wlags)),
            "global_disagrees": bool(abs(win_lag - lags[best] / ENV_FPS) > 1.0 / ENV_FPS)}


# ─────────────────────────────────────────────────────────── Q 천장

def ceiling(s_o, s_r, lag_s: float) -> dict:
    """**두 마스터의 표현이 얼마나 다를 수 있는가** ([D-18]).

    정렬 후 프레임별 표준화 특징 거리의 중앙값을, **같은 트랙 안 무작위 프레임
    쌍** 거리 분포의 백분위로 낸다. 백분위가 `CEILING_PCT` 미만이면 두 표현이
    사실상 같은 것이고 **Q는 구성상 참** — 채점에서 뺀다 ([L-30]).
    """
    def z(X):
        med = np.median(X, axis=0)
        mad = np.median(np.abs(X - med), axis=0) * 1.4826
        sc = np.maximum(mad, pred.SCALE_FLOOR_REL * np.abs(med)).clip(min=1e-9)
        return np.clip((X - med) / sc, -pred.Z_CLIP, pred.Z_CLIP)

    Zo, Zr = z(s_o.X), z(s_r.X)
    k = int(round(lag_s * feat_mod.SR / feat_mod.HOP))
    if k >= 0:
        A, B = Zo[k:], Zr[: len(Zo) - k]
    else:
        A, B = Zo[: len(Zo) + k], Zr[-k:]
    n = min(len(A), len(B))
    A, B = A[:n], B[:n]
    pair = np.linalg.norm(A - B, axis=1)
    rng = np.random.default_rng(20260731)
    i, j = rng.integers(0, n, 20000), rng.integers(0, n, 20000)
    within = np.linalg.norm(B[i] - B[j], axis=1)
    med = float(np.median(pair))
    pct = float((within < med).mean() * 100.0)
    return {"n_frames": int(n), "pair_distance_median": med,
            "within_distance_median": float(np.median(within)),
            "percentile_in_within": pct,
            "vacuous": bool(pct < CEILING_PCT),
            "rule": (f"쌍 거리 중앙값이 트랙 내 무작위 쌍 분포의 {CEILING_PCT}% "
                     "미만이면 두 표현이 사실상 같다 → Q는 구성상 참 [L-30]")}


# ─────────────────────────────────────────────────────────── Q

def curve_match(cv_o: dict, cv_r: dict, lag_s: float, unit_s: float) -> dict:
    """정렬 후 프레임 `B` Spearman + 원형 시프트 null."""
    from scipy.stats import spearmanr

    to, Bo = np.asarray(cv_o["times"]), np.asarray(cv_o["B"])
    tr, Br = np.asarray(cv_r["times"]), np.asarray(cv_r["B"])
    # 원본 시각을 리마스터 시계로 옮긴 뒤 리마스터 격자에 최근접 대응
    tt = to - lag_s
    idx = np.searchsorted(tr, tt).clip(0, len(tr) - 1)
    ok = np.isfinite(Bo) & np.isfinite(Br[idx]) & (np.abs(tr[idx] - tt) < unit_s)
    if ok.sum() < 50:
        return {"verdict": "판정 불가 — 대응 프레임이 모자란다 [D-19]", "n": int(ok.sum())}
    x, y = Bo[ok], Br[idx][ok]
    obs = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(20260731)
    lo = int(MIN_SHIFT_S / max(np.median(np.diff(tr)), 1e-9))
    null = []
    for _ in range(N_NULL):
        k = int(rng.integers(lo, max(lo + 1, len(y) - lo)))
        null.append(float(spearmanr(x, np.roll(y, k)).statistic))
    null = np.asarray(null)
    p95 = float(np.percentile(null, 95))
    return {"n": int(ok.sum()), "spearman": obs, "null_p95": p95,
            "null_median": float(np.median(null)),
            "p": float((null >= obs).mean()),
            "verdict": "성립" if obs > p95 else "불성립"}


# ─────────────────────────────────────────────────────────── main

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§6-c 마스터 쌍 불변성")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="master_pair.json")
    args = ap.parse_args()

    print("§6-c MVP-A — 마스터 쌍 불변성. 선언은 커밋 4ed9d8c에 잠겨 있다\n")
    print("⚠ causal:false — 격자를 탄다. 산출물에 전파된다 ([M-27] [R-09])")
    print("⚠ **n = 1 쌍이다.** 통과를 강한 결과로 읽으면 안 되고, 이 한계는")
    print("   못 고친다 — 이 코퍼스에 같은 연주의 두 마스터는 이것뿐이다\n")

    doc: dict = {"declared_commit": "4ed9d8c", "causal": False,
                 "original": ORIGINAL.name, "remaster": REMASTER.name}

    # ── 계기 R — 정렬
    al = align(envelope(ORIGINAL), envelope(REMASTER))
    al["verdict"] = ("성립" if al["sharpness"] >= SHARP_MIN and not al["at_edge"]
                     and al["window_agreement"] >= 0.75 else "불성립")
    al["rule"] = (f"최대 봉우리가 2위 국소 봉우리의 {SHARP_MIN}배 이상이고 "
                  f"±{MAX_LAG_S} s 안 + **창 간 지연 일치 75% 이상**. "
                  f"아니면 P·Q 판정 불가 [D-19]")
    doc["R_alignment"] = al
    print(f"━━ 예측 R (계기) — 정렬")
    print(f"   지연 {al['lag_s']:+.3f} s · 상관 {al['peak']:.3f} vs 2위 "
          f"{al['second']:.3f} · 예리도 {al['sharpness']:.2f}배 "
          f"{'· 격자끝' if al['at_edge'] else ''} → **{al['verdict']}**\n")
    if al["verdict"] != "성립":
        doc["P"] = doc["Q"] = {"verdict": "판정 불가 — 정렬 실패 [D-19]"}
        OUT.mkdir(exist_ok=True)
        (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                                default=float), encoding="utf-8")
        print(f"→ out/{args.json}")
        return

    # ── 격자 대조 — 크게 갈리면 P를 판정 불가로
    so_bar = mr.build_track(ORIGINAL, device=args.device, scales=["bar"]).get("bar")
    sr_bar = mr.build_track(REMASTER, device=args.device, scales=["bar"]).get("bar")
    uo, ur = float(so_bar.unit_s), float(sr_bar.unit_s)
    ratio = max(uo, ur) / max(min(uo, ur), 1e-9)
    doc["grid"] = {"unit_s_original": uo, "unit_s_remaster": ur, "ratio": ratio,
                   "n_units_original": int(so_bar.n), "n_units_remaster": int(sr_bar.n),
                   "diverged": bool(ratio >= 1.5),
                   "rule": "마디 중앙값이 1.5배 이상 갈리면 P는 판정 불가 [D-19]"}
    print(f"━━ 격자 대조 — 마디 {uo:.2f} s (원본, {so_bar.n}개) vs "
          f"{ur:.2f} s (리마스터, {sr_bar.n}개) · 비 {ratio:.2f}"
          f"{'  ← **갈렸다**' if ratio >= 1.5 else ''}\n")

    # ── P — 인용 자리
    ro = cit.run_track(ORIGINAL, "bar", args.device)
    rr = cit.run_track(REMASTER, "bar", args.device)
    co, cr = ro.get("citation_s"), rr.get("citation_s")
    tol = float(rr.get("tolerance_s", 0.0))
    span = float(rr.get("span_s", 0.0))
    base = cit.chance_rate(np.asarray(ro.get("peaks_qualified_s", []), float),
                           tol, span)
    if co is None or cr is None:
        P = {"verdict": "판정 불가 — 자격 통과 자리가 없다 [D-19]"}
    elif doc["grid"]["diverged"]:
        P = {"verdict": "판정 불가 — 격자가 갈렸다 [D-19]"}
    else:
        d = abs((co - al["lag_s"]) - cr)
        P = {"citation_original_s": co, "citation_remaster_s": cr,
             "aligned_original_s": co - al["lag_s"], "gap_s": d,
             "tolerance_s": tol, "chance_rate": base, "match": bool(d <= tol),
             "rule": "정렬 보정 후 반마디 안에서 일치하면 성립. n=1 비트다",
             "verdict": "성립" if d <= tol else "불성립"}
    doc["P"] = P
    doc["track_original"], doc["track_remaster"] = ro, rr
    print("━━ 예측 P (주) — 인용 자리가 마스터링에 불변인가")
    if "gap_s" in P:
        print(f"   원본 {co:.2f} s → 정렬 보정 {co - al['lag_s']:.2f} s · "
              f"리마스터 {cr:.2f} s · 차이 **{P['gap_s']:.2f} s** "
              f"(허용 {tol:.2f} s) · 기저율 {base:.1%}")
    print(f"   → **{P['verdict']}**\n")

    # ── Q — 곡선. 천장 먼저
    so = mr.build_track(ORIGINAL, device=args.device, scales=["frame"]).get("frame")
    sr = mr.build_track(REMASTER, device=args.device, scales=["frame"]).get("frame")
    ce = ceiling(so, sr, al["lag_s"])
    doc["Q_ceiling"] = ce
    print("━━ 예측 Q (보조) — 프레임 `B` 곡선. **천장을 먼저 낸다**")
    print(f"   쌍 거리 중앙 {ce['pair_distance_median']:.3f} vs 트랙 내 무작위 쌍 "
          f"{ce['within_distance_median']:.3f} · 백분위 **{ce['percentile_in_within']:.1f}%**")
    if ce["vacuous"]:
        doc["Q"] = {"verdict": "판정 불가 — **구성상 참이다** [L-30]",
                    "why": ce["rule"]}
        print(f"   → **판정 불가 — 두 표현이 사실상 같다. 구성상 참이다** [L-30]\n")
    else:
        cvo = cit.curves(so)
        cvr = cit.curves(sr)
        q = curve_match(cvo, cvr, al["lag_s"], float(sr.unit_s))
        doc["Q"] = q
        if "spearman" in q:
            print(f"   n={q['n']} · Spearman {q['spearman']:+.3f} vs null p95 "
                  f"{q['null_p95']:+.3f} (중앙 {q['null_median']:+.3f}) · "
                  f"p={q['p']:.4f}")
        print(f"   → **{q['verdict']}**\n")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"→ out/{args.json}")


if __name__ == "__main__":
    main()
