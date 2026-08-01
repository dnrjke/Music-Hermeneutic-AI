"""§8-a — 좌표 범례 + 구간별 활성도 + **예측 AA**. 선언은 `d32a34f` + `34c9871`.

## 범례가 푸는 문제

§6-g에서 매칭자는 **숫자를 정확히 읽고도** 곡을 못 맞혔다. 남은 진술이
*"값이 음악의 무슨 특징인지 몰라 답할 수가 없다"*였다 — **값에 지시대상이 없다.**

인증([M-38])이 그 자리를 채운다. 축을 이름으로 부르지 않고 **증명된 불변량 +
실측 반응 + Hz**로 정의한다:

    A2 (모노 합으로 접기에 반응, 잡음 바닥의 ×N)

이것은 이름이 아니라 **압축된 연산 정의**다 — [L-01]이 (c) 층 어휘에 건
*"범주로 이름 짓지 말고 연산으로 정의하라"*의 축 판본이다.

## 태그 표기 규칙 — 여기가 이름이 새어드는 자리다

| | 규칙 |
|---|---|
| 가리키는 대상 | **조작**을 가리킨다. `A1 (고역)`처럼 **대상 속성을 가리키면 [D-23] 위반** |
| 무엇을 뽑는가 | 자기 겨냥 **최대 반응 조작 하나.** 차순위가 **2배 이내면 둘 다** |
| 어떻게 만드는가 | 범례 행에서 **기계 생성.** 손으로 쓰지 않는다 |
| 매직 넘버 금지 | 반응의 **상대 크기**(잡음 바닥 대비 배수)를 함께 적는다 |
| 미인증 축 | 태그에 **판정을 함께** 단다 |

마지막 화살표(Hz → 청각 범주)는 **끝까지 사람의 행위로 남긴다.** 우리가 쓰면
[D-23] 위반이고, 근거 로그가 그 번역의 성패를 관측한다.

## `L_rhythm`을 안 싣는다

탐침 실패로 **판정 불가**다([M-38]: 겨냥 반응이 −40 dBFS 잡음보다 작다).
판정 불가 축을 사람에게 지시대상인 양 줄 수 없다 ([D-19]). 주석의 「킥 사운드의
시작」을 실제로 대변하지 못하는 상태라는 것이 사용자 확인이다.

용법:

    python src/legend.py
    python src/legend.py --track 07
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod      # noqa: E402
import lens_validation as lv      # noqa: E402
import multirate as mr            # noqa: E402
import predictor as pred          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

# 범례 후보 — `L_rhythm`은 위 docstring 대로 뺀다
CANDIDATES = ["L_spectral", "L_space", "L_timbre"]
NOISE_MULT = 3.0        # 보고 축 자격 ① · 구간 활성도 바닥. 선언에 잠긴 값
MIN_SEG_FRAMES = 500    # 구간 활성도 판정 불가 문턱. 선언에 잠긴 값

# 조작 → **연산 구절**. 대상의 속성이 아니라 **무엇을 했는가**를 적는다 ([D-23]).
# `features.py`·`lens_validation.transforms`의 실제 파라미터에서 왔다
OPERATION = {
    "bandstop_low":  "30–120 Hz 제거",
    "bandstop_mid":  "120–2000 Hz 제거",
    "bandstop_2k":   "2–8 kHz 제거",
    "bandstop_high": "8–20 kHz 제거",
    "mono_fold":     "모노 합 0.5(L+R)로 접기",
    "widen":         "스테레오 폭 2배",
    "compress":      "압축 (−24 dBFS, 4:1)",
    "lowband_shift": "30–120 Hz를 반박 이동",
    "gain":          "이득 절반",
    "noise":         "−40 dBFS 잡음 추가",
    "phase_rand":    "위상 무작위화",
}

INVARIANT = {
    "mono_fold": "모노 합 `0.5(L+R)`을 **정확히** 보존",
    "widen": "모노 합 `0.5(L+R)`을 **정확히** 보존",
    "bandstop_low": "시간축을 **정확히** 보존 (8193-tap 선형위상 FIR)",
    "bandstop_mid": "시간축을 **정확히** 보존 (8193-tap 선형위상 FIR)",
    "bandstop_2k": "시간축을 **정확히** 보존 (8193-tap 선형위상 FIR)",
    "bandstop_high": "시간축을 **정확히** 보존 (8193-tap 선형위상 FIR)",
    "compress": "시간축 · 대역 비율(근사)",
    "lowband_shift": "재료 · 길이",
    "gain": "LUFS 정규화 뒤 완전 동일",
    "noise": "거의 전부",
}


# ─────────────────────────────────────────────────────────── 범례

def axis_row(ln: str, rows: dict) -> dict:
    """한 축의 범례 행. **전부 실측에서 기계 생성한다.**"""
    self_t = lv.TARGETS[ln]
    others = [t for t in rows if t not in self_t
              and t not in lv.FLOORS and t != lv.CEILING]
    sr = {t: float(rows[t][ln]) for t in self_t if t in rows}
    best_self = max(sr, key=sr.get) if sr else None
    other = {t: float(rows[t][ln]) for t in others if t in rows}
    best_other = max(other, key=other.get) if other else None
    floor = float(rows["noise"][ln]) if "noise" in rows else float("nan")

    sv = sr.get(best_self, float("nan"))
    ov = other.get(best_other, float("nan"))
    sel = (sv / ov) if ov and np.isfinite(ov) and ov > 1e-12 else None
    over_noise = (sv / floor) if floor > 1e-12 else None

    # ── 판정. [M-38] 그대로 — **겨냥 반응이 잡음보다 작으면 탐침 판정이다**
    if not np.isfinite(sv) or over_noise is None or over_noise <= 1.0:
        verdict = "탐침 실패 — 판정 불가"
    elif sel is not None and sel > 1.0:
        verdict = "인증"
    else:
        verdict = "미인증"

    # ── 인라인 연산 태그. **차순위가 2배 이내면 둘 다 적는다**
    ordered = sorted(sr.items(), key=lambda kv: -kv[1])
    tag_ops = [ordered[0][0]] if ordered else []
    if len(ordered) > 1 and ordered[1][1] > 0 and ordered[0][1] / ordered[1][1] <= 2.0:
        tag_ops.append(ordered[1][0])
    ops = " · ".join(OPERATION.get(t, t) for t in tag_ops)
    mult = "" if over_noise is None else f", 잡음 바닥의 ×{over_noise:.0f}"
    mark = "" if verdict == "인증" else f", **{verdict}**"
    tag = f"{ops}에 반응{mult}{mark}" if ops else f"**{verdict}**"

    return {"lens": ln, "self_targets": self_t,
            "best_self": best_self, "self_response": round(sv, 4),
            "best_other": best_other,
            "other_response": (None if ov is None or not np.isfinite(ov)
                               else round(ov, 4)),
            "noise_floor": round(floor, 6),
            "selectivity": (None if sel is None else round(sel, 2)),
            "over_noise": (None if over_noise is None else round(over_noise, 1)),
            "verdict": verdict,
            "invariant": INVARIANT.get(best_self, "—"),
            "inline_tag": tag,
            "tag_operations": tag_ops}


def qualify(rowset: list[dict]) -> tuple[list[dict], dict]:
    """보고 축 자격 둘. **[L-30] — 무엇을 걸러냈는지 숫자로 박는다.**

        ① 자기 겨냥 반응 > 잡음 바닥 ×3
        ② 다른 등재 축과 **자기 겨냥 최대 조작이 겹치지 않을 것**

    ②를 임계가 아니라 **이산 규칙**으로 둔 이유: 상관 임계를 걸면 그 값이
    출력을 보고 고른 값이 된다 ([D-21]). 그리고 두 축이 같은 탐침에 최대로
    반응하면 독자에게 **구별되지 않는다** — 그게 규격이 막으려는 것이다.
    """
    kept, log = [], {"n_input": len(rowset), "filtered_1_noise": [],
                     "filtered_2_indistinct": []}
    for r in rowset:
        if r["over_noise"] is None or r["over_noise"] <= NOISE_MULT:
            log["filtered_1_noise"].append(r["lens"])
        else:
            kept.append(r)
    seen: dict[str, str] = {}
    kept2 = []
    for r in sorted(kept, key=lambda x: -(x["over_noise"] or 0)):
        b = r["best_self"]
        if b in seen:
            log["filtered_2_indistinct"].append(
                {"lens": r["lens"], "clashes_with": seen[b], "on": b})
            continue
        seen[b] = r["lens"]
        kept2.append(r)
    kept2.sort(key=lambda r: CANDIDATES.index(r["lens"]))
    log["n_kept"] = len(kept2)
    log["vacuous_1"] = not log["filtered_1_noise"]
    log["vacuous_2"] = not log["filtered_2_indistinct"]
    log["note"] = ("자격이 0개를 걸러냈으면 **공허하다** — 그 자격을 증거로 "
                   "세면 안 된다 [L-30]")
    # 토큰은 **등재 순서로** 붙는다. 이름이 아니라 자리표다 ([D-23])
    for i, r in enumerate(kept2):
        r["token"] = f"A{i + 1}"
    return kept2, log


# ─────────────────────────────────────────────────────────── 예측 AA

def score_aa(per_track: dict) -> dict:
    """**활성도가 시간적으로 국소화되는가.** 안 되면 범례 접근의 전제가 무너진다.

    바닥은 **같은 구간 프레임의 `noise` 반응 ×3**이다 — 프레임이 같으므로
    크기 매칭이 내장돼 있다(§7-a가 크기 교락으로 물린 자리, [L-33]).

    천장 `phase_rand`는 스펙트럼 유도 특징에 거의 항등원이라([L-19]) **참고로만
    싣고 판정에 안 쓴다.**
    """
    rows, ok = [], 0
    for tr, d in per_track.items():
        best = None
        for a in d["legend"]:
            act = d["activity"].get(a["lens"], [])
            scored = [x for x in act if x["n_frames"] >= MIN_SEG_FRAMES]
            hit = sum(bool(x["above_floor"]) for x in scored)
            need = len(scored) // 2 + 1
            r = {"lens": a["lens"], "token": a["token"], "n_scored": len(scored),
                 "n_excluded_small": len(act) - len(scored),
                 "n_above_floor": hit, "need": need, "pass": bool(hit >= need)}
            if best is None or (r["n_above_floor"], r["pass"]) > (best["n_above_floor"],
                                                                 best["pass"]):
                best = r
        rows.append({"track": tr, "best": best,
                     "pass": bool(best and best["pass"])})
        ok += bool(best and best["pass"])
    return {"rows": rows, "n_pass": ok, "n": len(rows),
            "rule": ("4트랙 각각에서 범례 축 중 최소 1종이 구간 과반에서 "
                     f"활성도 바닥(같은 구간 noise ×{NOISE_MULT:g}) 초과"),
            "floor": f"같은 구간 프레임의 noise 반응 ×{NOISE_MULT:g} — 크기 매칭 내장",
            "ceiling_note": ("phase_rand는 스펙트럼 유도 특징에 거의 항등원이라 "
                             "참고로만 싣고 판정에 안 쓴다 [L-19]"),
            "verdict": ("성립" if ok == len(rows) and rows else "불성립"),
            "gate": ("불성립이면 **보고문 재료가 없다 — AC(사람)를 안 건다**")}


# ─────────────────────────────────────────────────────────── 실행

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-a 좌표 범례 + 구간 활성도 + AA")
    ap.add_argument("--track")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--json", default="legend.json")
    args = ap.parse_args()

    print("§8-a 좌표 범례 — 선언은 커밋 d32a34f + 34c9871에 잠겨 있다\n")
    print("⚠ 인증은 **민감도**이지 동일성이 아니다 — '이 조작이 바꾼 무언가를")
    print("   읽는다'까지다. Hz → 소리 범주 매핑은 **사람의 행위로 남긴다** ([D-23])")
    print("⚠ 구간별로는 **활성도만** 낸다. 조작이 전곡에 걸리므로 '그 구간에서")
    print("   그 렌즈인가'는 정의되지 않는다\n")

    seg_doc = json.loads((OUT / "segments.json").read_text(encoding="utf-8"))
    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    order = ["identity", "gain", "noise", "mono_fold", "widen", "bandstop_low",
             "bandstop_mid", "bandstop_2k", "bandstop_high", "compress",
             "lowband_shift"]

    doc: dict = {"declared_commit": ["d32a34f", "34c9871"],
                 "candidates": CANDIDATES,
                 "excluded": {"L_rhythm": ("탐침 실패로 판정 불가 [D-19] [M-38]. "
                                           "주석의 「킥 사운드의 시작」을 대변하지 못한다")},
                 "noise_mult": NOISE_MULT, "min_seg_frames": MIN_SEG_FRAMES,
                 "track": {}}
    per_track: dict = {}

    for p in mr.target_paths(args.track):
        if p.name not in reg:
            print(f"▸ {p.name}  [잠금] 사전 등록 주석 없음 (§9)")
            continue
        sd = seg_doc["track"].get(p.stem, {})
        segs = [tuple(x) for x in sd.get("segments_s", [])]
        if not segs:
            print(f"▸ {p.stem}  구간이 없다 — segments.py를 먼저 돌린다")
            continue

        beat_s = lv.beat_seconds(p)
        tf = lv.transforms(beat_s)
        F0, _ = lv.features_for(p, "identity", tf["identity"], args.refresh)
        rows: dict = {}
        for tname in order:
            F1, dl = lv.features_for(p, tname, tf[tname], args.refresh)
            rows[tname] = lv.response(F0, F1, F0.names, segments=segs)

        legend, log = qualify([axis_row(ln, rows) for ln in CANDIDATES])

        # ── 구간별 활성도 (자기 겨냥 최대 조작) vs 같은 구간 noise ×3
        activity: dict = {}
        for a in legend:
            bs, act = a["best_self"], []
            for sg_self, sg_noise in zip(rows[bs]["segments"], rows["noise"]["segments"]):
                v = sg_self.get(a["lens"])
                f = sg_noise.get(a["lens"])
                act.append({
                    "seg": sg_self["seg"], "n_frames": sg_self["n_frames"],
                    "response": (None if v is None else round(v, 5)),
                    "floor": (None if f is None else round(NOISE_MULT * f, 6)),
                    "above_floor": bool(v is not None and f is not None
                                        and v > NOISE_MULT * f),
                    "silent": bool(v is not None and f is not None
                                   and v <= NOISE_MULT * f)})
            activity[a["lens"]] = act

        per_track[p.stem] = {"legend": legend, "activity": activity}
        doc["track"][p.stem] = {"beat_s": beat_s, "legend": legend,
                                "qualification_log": log, "activity": activity,
                                "response_track_level": {
                                    t: {ln: rows[t][ln] for ln in
                                        pred.LENS_ORDER + [pred.REFERENCE_LENS]}
                                    for t in order}}

        print(f"▸ {p.name}")
        for a in legend:
            print(f"   {a['token']}  ({a['inline_tag']})")
            sel = "—" if a["selectivity"] is None else f"{a['selectivity']:.2f}"
            print(f"        구성 {len(pred.lens_index(F0.names, a['lens']))}차원 · "
                  f"불변량: {a['invariant']} · 선택도 {sel}")
        if log["filtered_1_noise"] or log["filtered_2_indistinct"]:
            print(f"   [자격] 잡음 미달 {log['filtered_1_noise']} · "
                  f"구별 실패 {log['filtered_2_indistinct']}")
        else:
            print("   [자격] **0개를 걸러냈다 — 공허하다** [L-30]")
        for a in legend:
            act = activity[a["lens"]]
            mark = "".join("●" if x["above_floor"] else "·" for x in act)
            print(f"   활성 {a['token']} {mark}  "
                  f"({sum(x['above_floor'] for x in act)}/{len(act)} 구간)")
        print()

    AA = score_aa(per_track)
    doc["AA"] = AA
    print(f"━━ 예측 AA — 활성도가 시간적으로 국소화되는가")
    for r in AA["rows"]:
        b = r["best"]
        tok = "—" if not b else b["token"]
        cnt = "" if not b else f"{b['n_above_floor']}/{b['n_scored']}"
        print(f"   {r['track'][:30]:32}{tok} {cnt}  "
              f"→ {'통과' if r['pass'] else '미달'}")
    print(f"   {AA['n_pass']}/{AA['n']} → **{AA['verdict']}**")
    if AA["verdict"] != "성립":
        print(f"   {AA['gate']}")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
