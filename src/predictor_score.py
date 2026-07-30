"""§4 점검 3종 — 예측기 산출물을 **읽기만 한다.** 다시 계산하지 않는다.

`src/predictor.py`가 낸 `out/predictor/*.npz`를 소비한다. 셋 다 HANDOFF의
「§4 착수 사양」이 요구사항으로 못 박은 것이다.

| # | 점검 | 근거 | 무엇을 판정하나 |
|---|---|---|---|
| 1 | 사전 등록 `(t, τ)` 쌍 5개로 스케일 채점 | [M-24] | **사다리에 8마디 칸을 더할 것인가** |
| 2 | 스케일 간 `B` 봉우리 중첩 | [M-25] | 다중 레이트 구현이 어딘가 틀렸는가 |
| 3 | 신디 레이어 서술 가능성 | HANDOFF §"약속한 점검" | 하드코어 곡에 대해 할 말이 있는가 |

## 셋 다 [D-18]을 지킨다 — 관측 전에 천장과 바닥

D3에서 이걸 안 해서 지표 하나를 통째로 버렸다([L-17]). 여기서는 각 점검마다
**우연 수준(바닥)**과 **도달 가능한 최댓값(천장)**을 먼저 내고, 관측을 그
사이 어디에 있는지로만 읽는다. 천장이 바닥보다 낮으면 **판정 불가**라고 쓰지
"없다"라고 쓰지 않는다([D-19]).

## ⚠ `(t, τ)` 쌍의 모호한 τ를 여기서 확정한다 — 그 해석도 사전 등록이다

주석 넷 중 셋이 τ를 산문으로 가리킨다("맨 처음 구간", "3:16 시점의 앞 부분").
숫자로 바꾸려면 해석이 필요하고, **결과를 보고 해석을 고치면 채점이 무의미해
진다.** 그래서 아래 `PAIRS`에 원문과 확정값을 나란히 적고, 확정 근거를 각
행에 남긴다. 값을 바꿔야 할 이유가 생기면 **바꾸기 전에 왜 바꾸는지를 여기
적는다.**

주석 자체는 읽기 전용이다([D-01]) — 여기서 하는 것은 주석을 고치는 것이 아니라
이미 커밋된 산문을 초 단위로 옮기는 것이다.

사용:
  python src/predictor_score.py
  python src/predictor_score.py --json predictor_score.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod   # noqa: E402
import predictor as pred       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CURVES = OUT / "predictor"
ANN_DIR = ROOT / "Docs" / "annotations"

NULL_REPS = 4000
RNG_SEED = 20260730

# ── [M-24] 사전 등록된 `(t, τ)` 쌍. 커밋 `b76938d`(+`dad445d` 표기 수정).
#
#    `t_span`  = 지금 듣고 있는 구간
#    `tau_span`= 주석자가 "이것의 반복"이라고 지목한 과거
#    `raw`     = 주석 원문 그대로. 아래 확정값이 이 문장에서 나왔다
#    `note`    = 산문을 초로 옮긴 근거. **결과를 보고 고치지 않는다**
PAIRS = [
    {
        "t_span": (249.0, 266.0), "tau_span": (62.0, 79.0),
        "raw": "4:09-4:26 · 1:02-1:19 구간과 유사한 반복. 대사는 다른 대사",
        "note": "τ가 주석에 숫자로 적혀 있다. 해석 없음",
    },
    {
        "t_span": (205.0, 222.0), "tau_span": (188.0, 196.0),
        "raw": "3:25-3:42 · 3:16 시점의 앞 부분에 등장한 파트의 개버 비트가 추가된 2회 반복",
        "note": "'3:16 시점의 앞 부분' = 3:16 바로 앞 행인 `자신 없는 곳` 3:08-3:16",
    },
    {
        "t_span": (266.0, 275.0), "tau_span": (0.0, 19.0),
        "raw": "4:26-4:35 · 맨 처음 구간과 유사한 멜로디의 강렬한 스타일 변형",
        "note": "'맨 처음 구간' = 곡 시작(사건 0:01 킥)부터 다음 사건 0:19 직전까지",
    },
    {
        "t_span": (275.0, 283.0), "tau_span": (0.0, 19.0),
        "raw": "4:35-4:43 · 맨 처음 구간과 유사한 멜로디의 페이드아웃 스타일 변형",
        "note": "위와 같은 '맨 처음 구간'. 두 행이 같은 τ를 가리킨다",
    },
    {
        "t_span": (240.0, 249.0), "tau_span": (55.0, 62.0),
        "raw": "사건 4:00 · 0:55와 동일 [해소-드럼 비트-…] 브릿지 시퀀스 파트",
        "note": ("t는 `읽을 것 없는 구간` 4:00-4:09이 같은 구간을 덮으므로 그 길이를 "
                 "쓴다. τ는 사건 0:55부터 다음 사건 1:02 직전까지"),
    },
]
PAIRS_TRACK = "07.Viyella’s Nightmare"      # 다섯 쌍 전부 이 트랙에 있다

# ── 점검 3. 신디/음색 사건을 고르는 어휘. **결과를 보기 전에 고정한다.**
#    HANDOFF §9의 예비 확인이 쓴 것과 같은 성격의 선별이고, 여기서는 규칙을
#    코드에 적어 재현 가능하게 만든다. 어휘를 늘리면 선별이 바뀌므로 늘리지 말 것.
SYNTH_WORDS = ["신디", "전자음", "일렉트로닉", "덥스텝", "오르간", "실로폰",
               "마림바", "브라스", "피아노", "바이올린", "스트링"]


# ─────────────────────────────────────────────────────────── 적재

_NAME = re.compile(r"^(?P<track>.+)__(?P<scale>[^_]+)__(?P<lens>L_[a-z]+)\.npz$")


def load_curves() -> dict:
    """`{track: {scale: {lens: npz}}}`. 없으면 빈 dict."""
    out: dict = {}
    for p in sorted(CURVES.glob("*.npz")):
        m = _NAME.match(p.name)
        if not m:
            continue
        z = np.load(p, allow_pickle=False)
        out.setdefault(m["track"], {}).setdefault(m["scale"], {})[m["lens"]] = z
    return out


def topk_times(z) -> tuple[np.ndarray, np.ndarray]:
    """상위 k 후보의 **시각**과 가중치. `(n_q, k)`.

    `topk_idx`는 단위 인덱스이므로 `unit_edges`로 시각을 되찾는다. 패딩(−1)은
    가중치 0으로 지운다.
    """
    idx, w = z["topk_idx"], z["topk_w"].astype(np.float32)
    edges = z["unit_edges"]
    t = np.where(idx >= 0, edges[np.clip(idx, 0, len(edges) - 2)], -1.0)
    return t, np.where(idx >= 0, w, 0.0)


# ─────────────────────────────────────────────────────────── 점검 1 · [M-24]

def score_pair(z, t_span, tau_span, rng) -> dict | None:
    """한 쌍에서 `w_τ`가 사람이 지목한 과거에 얼마나 질량을 두는가.

    **재는 것은 상위 k 안에서의 질량 몫이다.** 처음엔 절대 질량으로 쟀는데
    그러면 지표가 "상위 50이 전체 질량의 몇 %를 담았나"에 지배당한다 —
    프레임 스케일은 후보가 5만 개라 상위 50이 2~65%만 담고, 마디 스케일은
    후보가 150개라 훨씬 많이 담는다. 스케일 간 비교가 그 차이로 결정돼 버린다.

    몫으로 보면 질문이 제대로 선다: **내가 실제로 들고 있던 가설 중 몇 %가
    사람이 지목한 과거를 가리켰나.**

    [D-18] 순서를 지킨다 — **천장과 바닥을 먼저 낸다.**

    | | 무엇 | 왜 이 값인가 |
    |---|---|---|
    | 천장 | 1.0 (상위 k 전부가 τ 구간) | 몫으로 재므로 정의상 1.0이다 |
    | 바닥 | 같은 길이의 **다른** 과거 구간을 무작위로 잡았을 때 | 구간이 길수록 우연 질량도 크다 |

    바닥을 "균일 가중"이 아니라 **같은 길이의 무작위 구간**으로 잡은 이유:
    `w_τ`는 균일하지 않고 최근 쪽에 쏠려 있다. 균일 가정으로 기대값을 내면
    바닥이 과소평가되고 아무 구간이나 유의해 보인다.
    """
    times, w = topk_times(z)
    q_t = z["times"]
    edges = z["unit_edges"]
    unit_s = float(z["unit_s"])
    m_s = float(z["m_units"]) * unit_s
    K = int(z["K"])

    sel = (q_t >= t_span[0]) & (q_t < t_span[1])
    if sel.sum() < 1:
        return None
    tt, ww = times[sel], w[sel]

    # ── [D-18] 천장을 **먼저** 낸다. 여기서 실제로 하나가 걸렸다.
    #
    # τ 구간 안에 후보 자격이 있는 단위가 하나도 없으면 관측은 반드시 0이고,
    # 그 0은 "가리키지 않았다"가 아니라 **"가리킬 수가 없었다"**다([D-19]).
    # 8마디 스케일에서 정확히 이 일이 났다 — 단위가 17.4 s인데 컨텍스트 K=4가
    # 앞 3단위를 후보에서 빼므로 τ = "맨 처음 구간"(0~19 s)이 통째로 자격 밖이다.
    u_start = edges[:-1]
    eligible = ((np.arange(len(u_start)) >= K - 1)
                & (u_start <= float(q_t[sel].min()) - m_s))
    n_tau_elig = int(((u_start >= tau_span[0]) & (u_start < tau_span[1])
                      & eligible).sum())
    tot = ww.sum(axis=1, keepdims=True)
    ww = ww / np.maximum(tot, 1e-12)               # 상위 k 안에서의 몫
    topk_share = float(np.mean(tot))               # 상위 k가 담은 전체 질량 (참고)
    if n_tau_elig == 0:
        return {"n_query_units": int(sel.sum()), "topk_share": topk_share,
                "n_tau_eligible_units": 0, "ceiling": 0.0,
                "undecidable": ("τ 구간에 후보 자격이 있는 단위가 하나도 없다 — "
                                "천장이 0이다. 관측 0을 '안 가리켰다'로 읽으면 안 된다")}

    dur = tau_span[1] - tau_span[0]
    obs = float(np.mean((((tt >= tau_span[0]) & (tt < tau_span[1])) * ww).sum(axis=1)))

    # 상위 k가 과거 **몇 군데**에서 왔는가 — D1의 [M-09]와 같은 것.
    # 프레임 스케일은 이웃 프레임이 거의 중복이라, 이게 작으면 "가설 50개"가
    # 실은 한두 군데다. 프레임 스케일 우세를 읽을 때 반드시 같이 봐야 한다
    gap = m_s
    blobs = []
    for row_t, row_w in zip(tt, ww):
        s = np.sort(row_t[row_w > 0])
        blobs.append(1 + int((np.diff(s) > gap).sum()) if len(s) else 0)

    # 바닥: 같은 길이의 다른 과거 구간. 모든 질의 단위에서 자격이 있어야 한다
    hi = float(q_t[sel].min()) - m_s - dur
    if hi <= 0:
        return {"n_query_units": int(sel.sum()), "observed": obs,
                "topk_share": topk_share,
                "undecidable": "τ 구간을 옮길 자리가 없다 — 우연 수준을 못 낸다"}
    starts = rng.uniform(0.0, hi, size=NULL_REPS)
    null = np.array([float(np.mean((((tt >= a) & (tt < a + dur)) * ww).sum(axis=1)))
                     for a in starts])
    nmean = float(null.mean())

    return {
        "n_query_units": int(sel.sum()),
        "n_tau_eligible_units": n_tau_elig,
        "topk_blobs_median": float(np.median(blobs)) if blobs else None,
        "observed": obs, "topk_share": topk_share, "ceiling": 1.0,
        "null_mean": nmean, "null_p95": float(np.percentile(null, 95)),
        # 배율은 우연 **평균** 대비다. 중앙값은 0이 되는 일이 잦아 배율이 폭발한다
        "lift": (obs / nmean) if nmean > 1e-9 else None,
        "p": float((null >= obs).mean()),
        "beats_null_p95": bool(obs > np.percentile(null, 95)),
    }


def check_m24(curves: dict, rng) -> dict:
    """스케일 선택. **사다리에 8마디 칸을 더할 것인가가 이걸로 판정된다.**"""
    per = curves.get(PAIRS_TRACK, {})
    out: dict = {"track": PAIRS_TRACK, "n_pairs": len(PAIRS),
                 "pairs": [dict(p) for p in PAIRS], "scale": {}}
    for sc, lenses in per.items():
        out["scale"][sc] = {}
        for ln, z in lenses.items():
            rows = [score_pair(z, p["t_span"], p["tau_span"], rng) for p in PAIRS]
            ok = [r for r in rows if r and r.get("lift") is not None]
            out["scale"][sc][ln] = {
                "per_pair": rows,
                "n_scored": len(ok),
                "mean_lift": float(np.mean([r["lift"] for r in ok])) if ok else None,
                "n_beat_p95": int(sum(r["beats_null_p95"] for r in ok)),
                "mean_observed": float(np.mean([r["observed"] for r in ok])) if ok else None,
                "mean_null": float(np.mean([r["null_mean"] for r in ok])) if ok else None,
                "mean_topk_share": (float(np.mean([r["topk_share"] for r in ok]))
                                    if ok else None),
                "mean_topk_blobs": (float(np.mean([r["topk_blobs_median"] for r in ok]))
                                    if ok else None),
                "n_undecidable": int(sum(1 for r in rows
                                         if r and "undecidable" in r)),
                "n_no_query_units": int(sum(1 for r in rows if r is None)),
            }
    return out


# ─────────────────────────────────────────────────────────── 점검 2 · [M-25]

def check_m25(curves: dict, rng, lens: str = pred.DESIGNATED_LENS) -> dict:
    """거친 스케일의 `B` 봉우리가 고운 스케일 봉우리의 **부분집합인가**.

    출처가 이론이지 구현이 아니다 — Zacks의 사건 분할 이론이 "분할은 위계적으로
    중첩된다"고 말한다. **그 이론을 구현하지 않는다**([L-03]). 이론이 "곡선들이
    이런 관계를 보여야 한다"를 말하게 하고 검사는 우리 곡선으로 한다.

    ⚠ **재는 것은 봉우리 *위치*의 중첩뿐이다.** 확정 *시점*의 불일치("4마디에서는
    이미 확정했는데 마디에서는 아직 갈린다")는 §3이 노리는 산출물 자체이고 여기서
    재는 것과 다른 것이다. 섞으면 [D-19] 위반이다.
    """
    order = [s for s in ("frame", "beat", "bar", "4bar", "8bar")]
    res: dict = {"lens": lens, "note": "봉우리 위치의 중첩만 잰다. 확정 시점 불일치가 아니다",
                 "track": {}}
    for track, per in curves.items():
        pk, dur = {}, 0.0
        for sc in order:
            z = per.get(sc, {}).get(lens)
            if z is None:
                continue
            pk[sc] = pred.peaks(z["B"], z["times"],
                                min_gap_s=max(2.0, 2 * float(z["unit_s"])))
            dur = max(dur, float(z["unit_edges"][-1]))
        rows = []
        got = [s for s in order if s in pk]
        for i, coarse in enumerate(got):
            for fine in got[:i]:
                a, b = pk[coarse], pk[fine]
                if len(a) == 0 or len(b) == 0:
                    continue
                tol = max(1.0, 0.5 * float(per[coarse][lens]["unit_s"]))
                hit = np.mean([np.min(np.abs(b - x)) <= tol for x in a])
                # 바닥: 같은 개수의 봉우리를 곡 위에 무작위로 뿌렸을 때
                null = [np.mean([np.min(np.abs(b - x)) <= tol
                                 for x in rng.uniform(0, dur, len(a))])
                        for _ in range(400)]
                p95 = float(np.percentile(null, 95))
                # 천장은 1.0인데 우연도 1.0이면 **판정 불가**다. "우연 수준"이라고
                # 쓰면 "중첩이 없다"로 읽히는데 그건 다른 말이다 ([D-19]).
                # D3의 ±허용오차가 정확히 이렇게 죽었다 ([M-17])
                undecidable = p95 >= 0.999
                rows.append({
                    "coarse": coarse, "fine": fine,
                    "n_coarse": int(len(a)), "n_fine": int(len(b)),
                    "tol_s": tol, "overlap": float(hit),
                    "null_median": float(np.median(null)), "null_p95": p95,
                    "chance_hit_rate": p95,
                    "undecidable": bool(undecidable),
                    "above_null_p95": bool(hit > p95) and not undecidable,
                })
        res["track"][track] = rows
    return res


# ─────────────────────────────────────────────────────────── 점검 3 · 신디

def synth_events(reg: dict) -> dict:
    """사전 등록 주석에서 신디/음색 어휘가 걸린 사건. 선별 규칙은 `SYNTH_WORDS`."""
    out: dict = {}
    for fname, a in reg.items():
        hits = [(e.t, e.note) for e in a.events
                if any(w in e.note for w in SYNTH_WORDS)]
        if hits:
            out[Path(fname).stem] = hits
    return out


def check_synth(curves: dict, reg: dict, rng) -> dict:
    """사용자 문제 제기에 답한다 — *"'신디를 들었다'고 할 수 없으면 하드코어
    곡에 대해 할 말이 없어지는 게 아닌가."*

    두 가지를 잰다. 둘 다 지정 스케일이 아니라 **전 스케일에서** 본다.

    1. **렌즈가 갈리는가** — 신디 사건에서 `L_timbre`와 `L_spectral`의 `B`가
       서로 다른 말을 하는가. 500–2000 Hz 대역 특징이 두 렌즈에 걸쳐 있으므로
       여기서 갈리면 발산 지도가 그 사건을 실제로 짚는다는 뜻이다
    2. **`B`가 사건에 반응하는가** — 신디 사건 시각의 `B`가 무작위 시각보다
       높은가. 낮으면 서술할 재료가 없다

    [D-18] — 둘 다 무작위 시각 null을 먼저 낸다. 그리고 **`n`이 작다**는 것을
    출력에 같이 싣는다. 예비 확인이 n=10 경계선이었다(HANDOFF §9).
    """
    ev = synth_events(reg)
    res: dict = {"keywords": SYNTH_WORDS, "events": {k: len(v) for k, v in ev.items()},
                 "n_total": sum(len(v) for v in ev.values()), "scale": {}}

    for track, per in curves.items():
        hits = ev.get(track)
        if not hits:
            continue
        for sc, lenses in per.items():
            za, zb = lenses.get("L_timbre"), lenses.get("L_spectral")
            if za is None or zb is None:
                continue
            t = za["times"]
            fin = np.isfinite(za["B"]) & np.isfinite(zb["B"])
            if fin.sum() < 10:
                continue

            def z_of(x):
                """트랙 안 **순위 백분위**로 옮긴다. MAD z-score가 아니다.

                MAD로 갔다가 깨졌다 — 비트 스케일에서 `B`의 MAD가 0에 가까워
                z가 132까지 튀었다. 순위는 [0, 1]에 갇히고 척도에 안 흔들린다.
                """
                v = np.asarray(x, dtype=float)[fin]
                return np.argsort(np.argsort(v)) / max(len(v) - 1, 1)

            za_z, zb_z = z_of(za["B"]), z_of(zb["B"])
            tt = t[fin]
            div = np.abs(za_z - zb_z)
            near = np.array([int(np.argmin(np.abs(tt - e))) for e, _ in hits])
            near = near[np.abs(tt[near] - np.array([e for e, _ in hits])) <= 3.0]
            if len(near) < 3:
                continue
            draws = rng.integers(0, len(tt), size=(NULL_REPS, len(near)))
            dn = div[draws].mean(axis=1)

            # ── 수준을 맞춘 null. 안 맞추면 발산 검정이 수준과 얽힌다.
            #
            # `발산 = |순위_timbre − 순위_spectral|`인데 두 렌즈가 **둘 다** 높게
            # 튀는 자리에서는 두 순위가 천장 근처에 몰려 차이가 작아진다. 즉
            # "사건에서 발산이 낮다"가 "렌즈가 안 갈린다"가 아니라 "둘 다
            # 반응했다"일 수 있다 — 정반대 방향의 읽기다.
            #
            # 그래서 관측과 **같은 B 수준**을 가진 무작위 집합만 골라 null을
            # 만든다. 그러면 남는 차이가 수준이 아니라 발산 자체다.
            level = (za_z + zb_z) / 2.0
            lo = float(level[near].mean())
            band = None
            for tol in (0.05, 0.10, 0.20, 0.40):
                keep = np.abs(level[draws].mean(axis=1) - lo) <= tol
                if keep.sum() >= 200:
                    band = tol
                    break
            dm = dn[keep] if band is not None else dn
            key = f"{track}|{sc}"
            res["scale"][key] = {
                "n_events_matched": int(len(near)),
                "n_units": int(len(tt)),
                "level_observed": lo,
                "divergence": {
                    "observed": float(div[near].mean()),
                    "null_median": float(np.median(dn)),
                    "null_p95": float(np.percentile(dn, 95)),
                    "above_null_p95": bool(div[near].mean() > np.percentile(dn, 95)),
                    "matched_null_band": band,
                    "matched_null_n": int(len(dm)),
                    "matched_null_median": float(np.median(dm)),
                    "matched_null_p95": float(np.percentile(dm, 95)),
                    "above_matched_p95": bool(band is not None
                                              and div[near].mean() > np.percentile(dm, 95)),
                },
                "B_timbre_rank": {
                    "observed": float(za_z[near].mean()),
                    "null_p95": float(np.percentile(za_z[draws].mean(axis=1), 95)),
                    "above_null_p95": bool(za_z[near].mean()
                                           > np.percentile(za_z[draws].mean(axis=1), 95)),
                },
                "B_spectral_rank": {
                    "observed": float(zb_z[near].mean()),
                    "null_p95": float(np.percentile(zb_z[draws].mean(axis=1), 95)),
                    "above_null_p95": bool(zb_z[near].mean()
                                           > np.percentile(zb_z[draws].mean(axis=1), 95)),
                },
            }
    return res


# ─────────────────────────────────────────────────────────── 발산 지도

def divergence_map(curves: dict, dest: Path) -> None:
    """`Slice01.md` §5-2 산출물. 렌즈 4종의 `B` 봉우리 위치를 나란히 놓는다.

    **일치 구간 = 렌즈와 무관하게 서는 구조. 발산 구간 = 실제로 해석에 열린
    자리.** 기존 분야는 뷰를 융합해 하나의 정답을 내는데, 여기서는 불일치가
    산출물이다.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for cand in ("Malgun Gothic", "Yu Gothic", "MS Gothic", "DejaVu Sans"):
        if any(f.name == cand for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    tracks = sorted(curves)
    fig, axes = plt.subplots(len(tracks), 1, figsize=(13, 2.4 * len(tracks)),
                             squeeze=False)
    colors = {"L_rhythm": "#8e44ad", "L_timbre": "#16a085",
              "L_spectral": "#c0392b", "L_space": "#2980b9"}
    for ax, track in zip(axes[:, 0], tracks):
        per = curves[track]
        rows = [(sc, ln) for sc in ("beat", "bar", "4bar", "8bar")
                if sc in per for ln in pred.LENS_ORDER if ln in per[sc]]
        for y, (sc, ln) in enumerate(rows):
            z = per[sc][ln]
            pk = pred.peaks(z["B"], z["times"],
                            min_gap_s=max(2.0, 2 * float(z["unit_s"])))
            ax.scatter(pk, np.full(len(pk), y), s=14, color=colors[ln], marker="|",
                       linewidths=2)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{sc}·{ln.replace('L_', '')}" for sc, ln in rows],
                           fontsize=7)
        ax.set_title(f"{track} — 렌즈 발산 지도 (B 봉우리). "
                     f"세로로 줄 맞으면 렌즈 무관 구조, 어긋나면 해석에 열린 자리",
                     fontsize=9)
        ax.grid(alpha=0.2, axis="x")
    axes[-1, 0].set_xlabel("초")
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)


# ─────────────────────────────────────────────────────────── main

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="§4 점검 3종")
    ap.add_argument("--json", default="predictor_score.json")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    curves = load_curves()
    if not curves:
        print("out/predictor/*.npz 가 없다. 먼저 src/predictor.py를 돌린다")
        return
    reg, _ = ann_mod.registered(ANN_DIR)
    rng = np.random.default_rng(RNG_SEED)

    print("⚠ 이 점검은 예측기 산출물을 읽기만 한다. causal:false가 그대로 따라온다")

    m24 = check_m24(curves, rng)
    m25 = check_m25(curves, rng)
    syn = check_synth(curves, reg, rng)

    # ── 1
    print(f"\n━━ 점검 1 · [M-24] 스케일 선택 — 사전 등록 (t, τ) 쌍 {len(PAIRS)}개 "
          f"({PAIRS_TRACK})")
    print("   판정 대상: 사다리에 8마디 칸을 더할 것인가")
    print(f"   {'스케일':7} {'렌즈':11} {'채점':>4} {'불가':>4} {'관측몫':>8} {'우연몫':>8} "
          f"{'배율':>7} {'topk몫':>7} {'덩어리':>6} {'p95넘김':>8}")
    for sc in ("frame", "beat", "bar", "4bar", "8bar"):
        for ln in pred.LENS_ORDER + [pred.REFERENCE_LENS]:
            v = m24["scale"].get(sc, {}).get(ln)
            if not v:
                continue
            if v["mean_lift"] is None:
                print(f"   {sc:7} {ln:11} {v['n_scored']:4d} {v['n_undecidable']:4d} "
                      f"   — 채점 가능한 쌍이 없다 (판정 불가)")
                continue
            print(f"   {sc:7} {ln:11} {v['n_scored']:4d} {v['n_undecidable']:4d} "
                  f"{v['mean_observed']:8.4f} {v['mean_null']:8.4f} "
                  f"{v['mean_lift']:7.2f} {v['mean_topk_share']:7.3f} "
                  f"{v['mean_topk_blobs']:6.1f} {v['n_beat_p95']:4d}/{v['n_scored']:<3d}")
    print("   '불가' = τ 구간에 후보 자격 단위가 0개라 천장이 0인 쌍. "
          "관측 0을 '안 가리켰다'로 읽으면 안 된다 ([D-19])")
    print("   '덩어리' = 상위 k가 과거 몇 군데에서 왔나 ([M-09]). "
          "작으면 '가설 50개'가 실은 한두 군데다")

    # ── 2
    print(f"\n━━ 점검 2 · [M-25] 스케일 간 B 봉우리 중첩 (렌즈 {m25['lens']})")
    print("   재는 것은 봉우리 **위치**의 중첩뿐. 확정 시점 불일치가 아니다")
    for track, rows in m25["track"].items():
        if not rows:
            continue
        print(f"   ▸ {track}")
        for r in rows:
            flag = ("   ← 판정 불가 (우연도 1.00)" if r["undecidable"]
                    else "" if r["above_null_p95"] else "   ← 우연 수준")
            print(f"     {r['coarse']:5} ⊂ {r['fine']:5} "
                  f"({r['n_coarse']:3d}→{r['n_fine']:3d}, ±{r['tol_s']:.1f}s)  "
                  f"중첩 {r['overlap']:.2f}  우연 {r['null_median']:.2f}"
                  f"/p95 {r['null_p95']:.2f}{flag}")

    # ── 3
    print(f"\n━━ 점검 3 · 신디 레이어 서술 가능성 (사건 {syn['n_total']}건)")
    for k, v in syn["events"].items():
        print(f"   {k}: {v}건")
    print("   묻는 것 둘 — ① 두 렌즈가 신디 사건에서 갈리는가 "
          "② B가 신디 사건에 반응하는가. 값은 트랙 안 순위 백분위다")
    print(f"   {'트랙|스케일':42} {'n':>3} {'발산':>6} {'우연':>6} {'수준맞춤':>7}  "
          f"{'timbre':>7} {'우연':>6}  {'spectral':>8} {'우연':>6}")
    for key, v in syn["scale"].items():
        d, a, b = v["divergence"], v["B_timbre_rank"], v["B_spectral_rank"]
        f = lambda x, k="above_null_p95": "✔" if x[k] else " "   # noqa: E731
        print(f"   {key:42} {v['n_events_matched']:3d} "
              f"{d['observed']:6.3f} {d['null_p95']:6.3f}{f(d)} "
              f"{d['matched_null_p95']:7.3f}{f(d, 'above_matched_p95')} "
              f"{a['observed']:7.3f} {a['null_p95']:6.3f}{f(a)} "
              f"{b['observed']:8.3f} {b['null_p95']:6.3f}{f(b)}")
    print("   '수준맞춤' = 같은 B 수준을 가진 무작위 집합만 골라 만든 null. "
          "안 맞추면 발산이 수준과 얽혀 부호를 거꾸로 읽는다")

    if not args.no_plot:
        divergence_map(curves, OUT / "predictor_divergence.png")

    doc = {"note": "예측기 산출물을 읽기만 한다. causal:false는 상류에서 그대로 따라온다",
           "null_reps": NULL_REPS, "seed": RNG_SEED,
           "m24_scale_selection": m24, "m25_peak_overlap": m25, "synth_check": syn}
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}  ·  out/predictor_divergence.png")


if __name__ == "__main__":
    main()
