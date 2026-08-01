"""§8-c 1단계 — 트랜지언트 축의 **내재 서술력**. 조작 0건. **조사이지 채점이 아니다.**

## 왜 조작을 안 쓰는가

`compress`(ΔLUFS −13 dB, 세트 최대 조작)에 대한 반응이 0.006~0.045로 세트
최소다. 그런데 **그 사실로는 "특징 공간이 트랜지언트를 서술할 수 없다"를 못
말한다** — 조작 반응이 0이라는 것은 *"이 탐침이 그 축을 못 움직인다"*까지다.

`crest:30`이 날카로운 킥에서 높고 패드에서 낮다면 **그 절대값이 이미 트랜지언트
성격을 나른다.** 특정 압축에 둔감한 것과는 별개 사실이다.

이 프로젝트에 두 계열이 이미 나뉘어 있다 — [M-37] 렌즈 유효성(조작 없이 잰다)
vs [M-38] 인증(조작 반응). **트랜지언트 질문은 [M-37] 계열이다.** [M-38]은
지시대상을 주는 절차이지 서술력의 검사가 아니다.

## 무엇을 재는가 — 셋. 전부 바닥을 같이 낸다 ([D-18])

    (a) 변동     원 단위 분포 (중앙·IQR·MAD/|중앙|) + **고정 비율**
                 값이 붙박이면 서술할 것이 없다
    (b) 구조     블록 평균 분산비. **바닥은 i.i.d. 기대값 1/L이다** —
                 배율 = 비율 × L. 1이면 프레임 잡음, L이면 완전히 매끄럽다
    (c) 사람     주석 사건 시각의 계단 크기 vs 무작위 시각 null (대상만)

## 이건 채점이 아니다 ([D-25])

사전 등록 예측이 없다. **탐색이고, 여기서 나온 수치로 예측을 구제하지 않는다.**
축을 넣을지는 이 조사 뒤에 **따로 선언**한다 ([D-13] [D-21]).

용법:

    python src/transient_intrinsic.py
    python src/transient_intrinsic.py --control-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod    # noqa: E402
import multirate as mr          # noqa: E402
import predictor as pred        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

# 트랜지언트 계열 — 타격·과도 특성을 나를 수 있는 좌표
TRANSIENT = ["crest:30", "crest:120", "crest:500", "crest:2000", "crest:8000",
             "hpss:perc", "superflux", "superflux:low", "superflux:mid",
             "superflux:high"]
# 대조 계열 — **같은 트랙에서** 스펙트럼 좌표가 살아 있으면 트랜지언트 쪽의
# 죽음이 트랙 탓이 아니라 좌표 탓이라는 뜻이다
CONTRAST = ["bandratio:120", "bandratio:500", "bandratio:2000",
            "lowratio", "highratio", "centroid", "flatness"]

BLOCKS_S = (1.0, 4.0)      # 구조 블록 길이
NULL_REPS = 400
STEP_S = 1.5               # 주석 사건 앞뒤 계단 폭
SEED = 20260801

# 대조군 — **동적 소재**. 천장 점유율 13.8~35.8% (대상은 61.9~91.8%)
CONTROLS = [
    "Mozart KV550 - III. Menuetto.flac",
    "Mozart KV550 - I. Molto allegro.flac",
    "04 String Quartet No 7 in F Major, Op 59-1 - IV Allegro. Theme Russe.flac",
    "Percussion Ensemble - Antheil Chavez LoPresti (LP side1).flac",
    "Bach WTC - Martins (LP side1).flac",
]


def _z(x: np.ndarray) -> np.ndarray:
    """예측기와 같은 표준화 — 좌표계를 딴 데로 옮기지 않는다."""
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    s = max(mad, pred.SCALE_FLOOR_REL * abs(med), 1e-9)
    return np.clip((x - med) / s, -pred.Z_CLIP, pred.Z_CLIP)


def spread(x: np.ndarray) -> dict:
    """(a) 변동 — **원 단위**로 잰다. 표준화하면 MAD가 1로 고정돼 공허하다."""
    med = float(np.median(x))
    q1, q3 = np.percentile(x, [25, 75])
    mad = float(np.median(np.abs(x - med)) * 1.4826)
    lo, hi = float(np.min(x)), float(np.max(x))
    rng = hi - lo
    # **고정 비율** — 값이 양 끝 1%에 몰려 있으면 서술 여지가 없다
    pinned = float(np.mean((x <= lo + 0.01 * rng) | (x >= hi - 0.01 * rng))) if rng > 0 else 1.0
    return {"median": med, "iqr": float(q3 - q1), "mad": mad,
            "robust_cv": (mad / abs(med)) if abs(med) > 1e-12 else None,
            "pinned_frac": pinned}


def structure(x: np.ndarray, fps: float) -> dict:
    """(b) 구조 — 블록 평균 분산비. **바닥은 i.i.d. 기대값 `1/L`이다** ([D-18]).

    배율 = 비율 × `L`. **1이면 프레임 잡음과 구별 안 되고**, `L`이면 블록 안이
    완전히 매끄럽다. 배율을 안 내면 "분산비 0.02"가 큰지 작은지 알 수 없다.
    """
    z = _z(x)
    out = {}
    for bs in BLOCKS_S:
        L = max(2, int(round(bs * fps)))
        n = (len(z) // L) * L
        if n < 4 * L:
            out[f"{bs:g}s"] = None
            continue
        bm = z[:n].reshape(-1, L).mean(axis=1)
        ratio = float(np.var(bm) / max(np.var(z[:n]), 1e-30))
        out[f"{bs:g}s"] = {"L_frames": L, "var_ratio": round(ratio, 5),
                           "iid_floor": round(1.0 / L, 5),
                           "lift": round(ratio * L, 2)}
    z0 = z - z.mean()
    out["lag1_autocorr"] = round(
        float(np.dot(z0[:-1], z0[1:]) / max(np.dot(z0, z0), 1e-30)), 4)
    return out


def annotation_step(x: np.ndarray, times: np.ndarray, ev: list[float],
                    rng) -> dict | None:
    """(c) 사람 — 주석 사건에서 **계단 크기**가 무작위 시각 null을 넘는가.

    `|중앙(사건 뒤 1.5 s) − 중앙(사건 앞 1.5 s)|`. HANDOFF §9의 신디 대역 예비
    확인과 같은 형태이고, **null 상위 20% 문턱을 넘는 비율**을 우연 20%와 견준다.
    """
    if not ev:
        return None
    z = _z(x)

    def step(t: float) -> float | None:
        a = (times >= t - STEP_S) & (times < t)
        b = (times >= t) & (times < t + STEP_S)
        if a.sum() < 5 or b.sum() < 5:
            return None
        return abs(float(np.median(z[b]) - np.median(z[a])))

    obs = [s for s in (step(t) for t in ev) if s is not None]
    if len(obs) < 3:
        return None
    lo, hi = float(times[0]) + STEP_S, float(times[-1]) - STEP_S
    null = [s for s in (step(float(t)) for t in rng.uniform(lo, hi, NULL_REPS))
            if s is not None]
    if len(null) < 50:
        return None
    thr = float(np.percentile(null, 80))
    return {"n_events": len(obs), "median_step": round(float(np.median(obs)), 4),
            "null_median": round(float(np.median(null)), 4),
            "null_p80": round(thr, 4),
            "frac_above_p80": round(float(np.mean(np.asarray(obs) > thr)), 3),
            "chance": 0.20,
            "note": "우연 0.20. n이 작아 경계선이고 **특징 검증이 아니다** [D-25]"}


# 각 특징이 **자기 대역**으로 삼는 조작 — 그 조작은 특징의 입력을 지운다.
# 지워진 대역에서 잰 crest는 반응이 아니라 **정의 붕괴**이고, `Z_CLIP`=6에
# 걸려 `d²` = 36.0으로 포화한다. 분모에 넣으면 선택도가 자동으로 0이 된다.
OWN_BAND = {
    "crest:30": ["bandstop_low", "lowband_shift"],
    "crest:120": ["bandstop_mid"],
    "crest:500": ["bandstop_mid"],
    # §8-f 이전에는 비어 있었다 — 2–8 kHz를 겨냥하는 조작이 없었기 때문이고,
    # 그래서 `crest:2000`이 **무조건** 인증됐다. `bandstop_2k`가 들어오면서
    # 자기 대역이 생겼고 **조건부로 강등될 것**이다 (§8-f 예측 AJ).
    "crest:2000": ["bandstop_2k"],
    "crest:8000": ["bandstop_high"],
    "hpss:perc": [],
    "superflux:low": ["bandstop_low", "lowband_shift"],
    "superflux:mid": ["bandstop_mid"],
    # ⚠ **`ONSET_BANDS`의 high는 2000–20000이다** (`features.py`) — `CREST_BANDS`의
    # 8000–20000이 아니다. 그래서 `bandstop_2k`도 자기 대역을 지운다.
    # §8-f 자기점검에서 드러났다 — 이 항목이 `bandstop_high`만 갖고 있었다.
    "superflux:high": ["bandstop_2k", "bandstop_high"],
}
SELF_PROBE = "compress"       # 트랜지언트를 바꾸는 유일한 조작


BAND_OPS = ["bandstop_low", "bandstop_mid", "bandstop_2k", "bandstop_high"]
LOCAL_GLOBAL = [("crest:30", "lowratio", "bandstop_low"),
                ("crest:2000", "bandratio:2000", "bandstop_2k"),
                ("crest:8000", "highratio", "bandstop_high")]


AH_DIMS = ["crest:30", "superflux:low", "crest:8000"]   # 선언에 잠긴 셋


def score_ah(lv_doc: dict, mult: float = 3.0) -> dict:
    """§8-f 예측 AH — **계측기 자기점검.**

    `bandstop_2k`는 8193-tap 선형위상 FIR라 **시간축을 정확히 보존**한다. 따라서
    2–8 kHz 밖에서 **대역 내부에 닫힌** 좌표는 안 움직여야 한다. 움직이면 렌즈가
    아니라 **계측기가 고장 난 것**이다 — `mono_fold`의 0-예측과 같은 형태다.

    ⚠ **몫 좌표(`lowratio`·`highratio`)는 대상이 아니다** — 분모가 바뀌므로
    움직이는 것이 정상이다.
    """
    out: dict = {"dims": AH_DIMS, "noise_mult": mult, "track": {}}
    for tr, v in lv_doc.get("track", {}).items():
        R = v["response"]
        if "bandstop_2k" not in R:
            continue
        rows = {}
        for d in AH_DIMS:
            r = float(R["bandstop_2k"]["per_feature"][d])
            f = float(R["noise"]["per_feature"][d])
            rows[d] = {"response": r, "noise_floor": f,
                       "over_noise": round(r / max(f, 1e-12), 3),
                       "ok": bool(r <= mult * f)}
        out["track"][tr] = {"dlufs": R["bandstop_2k"].get("dlufs"), "dims": rows}
    n = len(out["track"])
    ok = sum(all(x["ok"] for x in v["dims"].values()) for v in out["track"].values())
    out["n_pass"], out["n"] = ok, n
    out["verdict"] = ("성립" if n and ok == n else
                      "**계측기 고장** — FIR가 대역을 안 지켰거나 정규화가 개입했다. "
                      "아래 전부 판정 불가")
    return out


def score_ai(lv_doc: dict, mult: float = 3.0) -> dict:
    """§8-f 예측 AI — **국소 vs 전역.**

        `crest:X`   (대역 **내부**의 max/mean)  → 자기 대역 조작에만 반응
        비율 좌표    (전대역 분모를 쓴다)        → **모든** 대역 조작에 반응

    ⚠ **발견이 아니라 재현 검사다** — 30–120과 8–20 k 쌍에서는 `bandstop_2k`
    이전에 이미 보였다. 2–8 kHz 쌍이 세 번째다. 안 되는 쪽이 정보가 크다.
    """
    out: dict = {"pairs": LOCAL_GLOBAL, "band_ops": BAND_OPS,
                 "noise_mult": mult, "track": {}}
    for tr, v in lv_doc.get("track", {}).items():
        R = v["response"]
        if any(o not in R for o in BAND_OPS):
            continue
        rows = {}
        for local, glob, own in LOCAL_GLOBAL:
            def above(dim):
                f = float(R["noise"]["per_feature"][dim])
                return {o: bool(float(R[o]["per_feature"][dim]) > mult * f)
                        for o in BAND_OPS}
            al, ag = above(local), above(glob)
            rows[f"{local} vs {glob}"] = {
                "local_dim": local, "global_dim": glob, "own_op": own,
                "local_above": al, "global_above": ag,
                "local_only_own": bool(al[own] and not any(
                    al[o] for o in BAND_OPS if o != own)),
                "global_all": bool(all(ag.values()))}
        out["track"][tr] = rows
    keys = [f"{a} vs {b}" for a, b, _ in LOCAL_GLOBAL]
    out["summary"] = {
        k: {"local_only_own": sum(r[k]["local_only_own"] for r in out["track"].values()),
            "global_all": sum(r[k]["global_all"] for r in out["track"].values()),
            "n": len(out["track"])} for k in keys}
    tgt = keys[1]     # 2–8 kHz 쌍이 이 판의 대상이다
    s = out["summary"][tgt]
    out["verdict"] = ("성립" if s["local_only_own"] == s["n"] and s["global_all"] == s["n"]
                      else "불성립 — 2–8 kHz에 특수 사정이 있다")
    out["target_pair"] = tgt
    return out


def certify_dims(lv_doc: dict) -> dict:
    """**차원 단위 인증** — `compress`가 어느 좌표를 선택적으로 움직이는가.

    [M-38]은 인증을 **렌즈 단위**로 돌린다. 그런데 `L_timbre`는 8차원 평균이라
    한 좌표의 반응이 나머지 일곱에 희석된다 — 실측에서 렌즈 수준 `compress`
    반응이 0.006~0.015인데 `crest:30`은 잡음의 ×151, `crest:120`은 ×163이었다.
    **묶음이 검정력을 정했다** (§6-b·[L-33]과 같은 기전, 방향만 반대다).

    **자기 대역을 지우는 조작은 분모에서 뺀다** ([D-19]). 그 조작에서 나오는
    `d²` = 36.0은 `Z_CLIP` 포화이지 "다른 렌즈가 더 민감하다"가 아니다 —
    특징의 입력이 사라진 것이다. [M-38]이 이미 같은 형태의 비대칭을 적어 뒀다.
    """
    out: dict = {"self_probe": SELF_PROBE, "own_band_excluded": OWN_BAND,
                 "rule": ("차원 단위 선택도 = compress 반응 / 최강 타 조작 반응. "
                          "자기 대역 삭제 조작은 분모에서 뺀다 [D-19]"),
                 "track": {}}
    for tr, v in lv_doc.get("track", {}).items():
        R = v["response"]
        ops = [o for o in R if o not in ("identity", "gain", "phase_rand", "noise")]
        rows = {}
        for d in TRANSIENT:
            if d not in R[SELF_PROBE].get("per_feature", {}):
                continue
            self_v = float(R[SELF_PROBE]["per_feature"][d])
            floor = float(R["noise"]["per_feature"][d])
            excl = set(OWN_BAND.get(d, [])) | {SELF_PROBE}
            oth = {o: float(R[o]["per_feature"][d]) for o in ops if o not in excl}
            bo = max(oth, key=oth.get) if oth else None
            ov = oth.get(bo, 0.0)
            over_noise = self_v / floor if floor > 1e-12 else None
            sel = self_v / ov if ov > 1e-12 else None
            # **분모가 잡음 바닥 아래면 선택도는 비율이 아니라 0으로 나누기다.**
            # 그 경우 읽을 수 있는 것은 비율이 아니라 **"자기 겨냥에만 바닥 위로
            # 반응한다"**는 더 강한 진술이다. 비율을 그대로 인쇄하면 20만·880만
            # 같은 값이 나오고 그건 관측이 아니라 분모의 공허다 ([L-30]).
            other_alive = ov > floor
            unconditional = not (excl - {SELF_PROBE})   # 자기 대역 제외가 필요 없었나
            if over_noise is None or over_noise <= 3.0:
                verdict = "탐침 실패 — 겨냥 반응이 잡음 바닥 ×3 아래다 [D-19]"
            elif not other_alive:
                verdict = ("단독 반응 · 무조건" if unconditional else
                           "단독 반응 · **자기 대역 조작 제외 조건부**")
            elif sel is not None and sel > 1.0:
                verdict = "인증" if unconditional else "인증 · 조건부"
            else:
                verdict = "미인증"
            rows[d] = {
                "compress": round(self_v, 6), "noise_floor": round(floor, 6),
                "over_noise": (None if over_noise is None else round(over_noise, 1)),
                "best_other": bo, "best_other_response": round(ov, 6),
                "best_other_above_noise": bool(other_alive),
                "selectivity": (round(sel, 2) if (sel is not None and other_alive)
                                else None),
                "selectivity_note": (None if other_alive else
                                     "분모가 잡음 바닥 아래 — 비율을 안 읽는다 [L-30]"),
                "excluded_own_band": sorted(excl - {SELF_PROBE}),
                "unconditional": unconditional,
                "verdict": verdict}
        out["track"][tr] = rows
    # 4곡 전부 인증된 좌표만 추린다 — 한 곡짜리는 [D-09]로 안 읽는다
    per = out["track"]
    if per:
        def ok(r, uncond_only):
            v = r["verdict"]
            if not (v.startswith("단독 반응") or v.startswith("인증")):
                return False
            return r["unconditional"] if uncond_only else True
        out["certified_all_tracks_unconditional"] = sorted(set.intersection(
            *[{d for d, r in rows.items() if ok(r, True)} for rows in per.values()]))
        out["certified_all_tracks_conditional"] = sorted(set.intersection(
            *[{d for d, r in rows.items() if ok(r, False)} for rows in per.values()]))
    return out


def run_track(p: Path, ev: list[float] | None, rng) -> dict:
    F = mr.load_features(p)
    fps = float(F.sr) / float(F.hop)
    names = list(F.names)
    rec: dict = {"track": p.stem, "n_frames": int(len(F.X)),
                 "duration_s": round(len(F.X) / fps, 1), "fps": round(fps, 2),
                 "dims": {}}
    for group, dims in (("transient", TRANSIENT), ("contrast", CONTRAST)):
        for d in dims:
            if d not in names:
                continue
            x = np.asarray(F.X[:, names.index(d)], dtype=np.float64)
            r = {"group": group, "spread": spread(x),
                 "structure": structure(x, fps)}
            if ev:
                r["annotation_step"] = annotation_step(x, F.times, ev, rng)
            rec["dims"][d] = r
    return rec


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-c 트랜지언트 내재 서술력 조사")
    ap.add_argument("--control-only", action="store_true")
    ap.add_argument("--target-only", action="store_true")
    ap.add_argument("--json", default="transient_intrinsic.json")
    args = ap.parse_args()

    print("§8-c 1단계 — 트랜지언트 축의 **내재 서술력**. 조작 0건\n")
    print("⚠ **조사이지 채점이 아니다** — 사전 등록 예측이 없다. 여기서 나온")
    print("   수치로 예측을 구제하지 않고, 축을 넣을지는 따로 선언한다 ([D-25] [D-13])")
    print("⚠ 구조 지표의 바닥은 i.i.d. 기대값 1/L이다. **배율로 읽는다** ([D-18])")
    print("⚠ 대조군은 대상보다 길다(3.7~23 min vs 2.1~4.9 min). 분포 통계는")
    print("   길이에 강건하지만 **구조 배율은 블록 수가 달라 정밀도가 다르다**\n")

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    rng = np.random.default_rng(SEED)
    doc: dict = {"transient_dims": TRANSIENT, "contrast_dims": CONTRAST,
                 "blocks_s": list(BLOCKS_S), "step_s": STEP_S,
                 "note": "조사. 사전 등록 예측 없음 [D-25]", "track": {}}

    todo: list[tuple[Path, list[float] | None]] = []
    if not args.control_only:
        for p in mr.target_paths(None):
            a = reg.get(p.name)
            todo.append((p, [e.t for e in a.events] if a else None))
    if not args.target_only:
        for name in CONTROLS:
            q = ROOT / "audio" / "control" / name
            if q.exists():
                todo.append((q, None))

    for p, ev in todo:
        r = run_track(p, ev, rng)
        doc["track"][p.stem] = r
        kind = "대상" if ev is not None else "대조"
        print(f"▸ [{kind}] {p.stem[:40]:42}{r['duration_s']/60:5.1f} min")
        print(f"   {'차원':16}{'중앙':>10}{'IQR':>10}{'고정':>7}"
              f"{'구조배율 1s':>12}{'4s':>9}{'lag1':>8}"
              + ("      사건>p80" if ev else ""))
        for d, v in r["dims"].items():
            s, st = v["spread"], v["structure"]
            b1, b4 = st.get("1s"), st.get("4s")
            mark = "T" if v["group"] == "transient" else " "
            asr = v.get("annotation_step")
            extra = ""
            if ev:
                extra = "          —" if not asr else f"{asr['frac_above_p80']:11.2f}"
            l1 = "         —" if not b1 else f"{b1['lift']:12.1f}"
            l4 = "        —" if not b4 else f"{b4['lift']:9.1f}"
            print(f" {mark} {d:15}{s['median']:10.4f}{s['iqr']:10.4f}"
                  f"{s['pinned_frac']:7.2f}{l1}{l4}"
                  f"{st['lag1_autocorr']:8.3f}{extra}")
        print()

    # ── 차원 단위 인증. **[M-38]은 렌즈 단위로만 돈다 — 그것이 신호를 지웠다**
    lvp = OUT / "lens_validation.json"
    if lvp.exists():
        lv_doc = json.loads(lvp.read_text(encoding="utf-8"))
        if all("bandstop_2k" in v["response"] for v in lv_doc.get("track", {}).values()):
            ah = score_ah(lv_doc)
            doc["AH"] = ah
            print("━━ AH (§8-f 계기·자기점검) — bandstop_2k가 2–8 kHz 밖 "
                  "**대역-내부** 좌표를 안 건드리는가")
            for tr, v in ah["track"].items():
                worst = max(v["dims"].values(), key=lambda x: x["over_noise"])
                print(f"   {tr[:30]:32}ΔLUFS {v['dlufs']:+.2f} · 최대 ×잡음 "
                      f"{worst['over_noise']:.3f}")
            print(f"   {ah['n_pass']}/{ah['n']} → **{ah['verdict']}**\n")
            ai = score_ai(lv_doc)
            doc["AI"] = ai
            print("━━ AI (§8-f 본) — 국소 vs 전역 (대역 조작 4종, 잡음 바닥 ×3)")
            for k, s in ai["summary"].items():
                mark = "  ◀ 이 판의 대상" if k == ai["target_pair"] else ""
                print(f"   {k:34}국소=자기대역만 {s['local_only_own']}/{s['n']} · "
                      f"전역=넷 다 {s['global_all']}/{s['n']}{mark}")
            print(f"   → **{ai['verdict']}**\n")
        cert = certify_dims(lv_doc)
        doc["dim_certification"] = cert
        print("━━ 차원 단위 인증 — `compress`가 어느 좌표를 **선택적으로** 움직이는가")
        print("   (자기 대역을 지우는 조작은 분모에서 뺀다 — d²=36.0은 Z_CLIP 포화다)")
        for tr, rows in cert["track"].items():
            print(f"   ▸ {tr[:30]}")
            for d, r in rows.items():
                if r["over_noise"] is None or r["over_noise"] <= 1.0:
                    continue
                sel = "—" if r["selectivity"] is None else f"{r['selectivity']:7.2f}"
                print(f"      {d:15}×잡음 {r['over_noise']:7.1f}  선택도 {sel}  "
                      f"최강 타 {str(r['best_other']):14}→ {r['verdict']}")
        print(f"   **4곡 전부 · 무조건: "
              f"{cert.get('certified_all_tracks_unconditional') or '없음'}**")
        print(f"   4곡 전부 · 자기 대역 제외 조건부 포함: "
              f"{cert.get('certified_all_tracks_conditional') or '없음'}\n")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"→ out/{args.json}")


if __name__ == "__main__":
    main()
