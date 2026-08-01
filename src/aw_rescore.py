"""§8-y — **AW 정합 재판.** 선언은 커밋 `5da8cbc`에 잠겨 있다.

## 왜

§8-r 선언의 AW 행은 *"순열 `p` < 0.05 **(풀링, 트랙 내 층화)**"*였는데, 채점은
**트랙별 4/4**를 요구했다. 「4트랙 전부」는 **AU 행에만** 있었다([L-47]).
**선언된 검정은 두 판 동안 한 번도 실행되지 않았다.**

**0단계 — 선언 전문 재독을 마쳤다.** 커밋 `6956790` 전문 어디에도 AW의 트랙별
요구가 없다. **정합 재판이 맞고 새 검사가 아니다.**

## null을 2종 **미리 잠근다** ([M-11]의 순열 판본)

    null-1  트랙 내 iid 재배정    "위계 배치와 무관한가"      ← §8-s가 쓴 것
    null-2  트랙 내 **순환 이동**  "시간 정렬과 무관한가"      ← 자기상관을 보존한다

**null-2가 필요한 이유**: AW의 순열은 생존 문턱을 iid로 섞는데 **같은 판의 AV가
「이웃 생존 문턱은 비슷하다」를 성립시켰다.** `p`값이 **같은 판이 기각한
교환가능성 위에서** 계산됐다.

**새 측정이 없다.** 기존 산출물과 이미 등록된 주석만 쓴다 ([D-01]).

용법:

    python src/aw_rescore.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod    # noqa: E402
import multirate as mr          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
N_PERM = 5000
SEED = 20260801

# 기록된 트랙별 ρ — **BG는 이것과 맞아야 한다.**
# ⚠ **판본마다 기준이 다르다** — §8-s는 v1 주석, §8-u는 v2 주석으로 냈다.
#    처음엔 v2를 §8-s 표와 비교해 거짓 불일치가 났다. 비교 대상을 나눈다.
EXPECTED = {
    "v1": {"01.cry of viyella (2024 ReMaster)": -0.106,     # §8-s
           "03.Grievous Lady": -0.305,
           "07.Viyella’s Nightmare": -0.174,
           "09.Swift Swing (2024 ReMaster)": -0.230},
    "v2": {"01.cry of viyella (2024 ReMaster)": -0.057,     # §8-u
           "03.Grievous Lady": -0.305,
           "07.Viyella’s Nightmare": -0.174,
           "09.Swift Swing (2024 ReMaster)": -0.230},
    # §8-r 예측 AX — 좌표 축 트리거 판본. **비교 기준이 없으므로 BG를 안 건다**
    "ax": {},
}


def load_pairs(grad: dict, events: dict) -> dict:
    """트랙별 (생존 문턱, 최근접 사건 거리). **새 계산이 아니라 재조립이다.**"""
    out = {}
    for tr, r in grad.get("track", {}).items():
        ms = r.get("mentions")
        ev = events.get(tr)
        if not ms or not ev:
            continue
        s = np.array([m["survival"] for m in ms], dtype=float)
        e = np.asarray(ev, dtype=float)
        d = np.array([float(np.min(np.abs(e - m["t"]))) for m in ms])
        out[tr] = (s, d)
    return out


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    return np.roll(x, k)


def stratified_test(pairs: dict, rng, kind: str) -> dict:
    """**풀링 Spearman + 트랙 내 층화 순열.** 선언 문구 그대로.

    `kind="iid"`  — 트랙 안에서 생존 문턱을 무작위 재배정 (§8-s가 쓴 null)
    `kind="roll"` — 트랙 안에서 **순환 이동**. 생존 열의 자기상관을 보존하고
                    **시간 정렬만** 파괴한다 — AV가 세운 사실을 반영한 null
    """
    S = np.concatenate([s for s, _ in pairs.values()])
    D = np.concatenate([d for _, d in pairs.values()])
    obs = float(spearmanr(S, D).statistic)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        parts = []
        for s, _ in pairs.values():
            if kind == "iid":
                parts.append(rng.permutation(s))
            else:
                parts.append(_shift(s, int(rng.integers(1, max(2, len(s))))))
        null[i] = spearmanr(np.concatenate(parts), D).statistic
    return {"n": int(len(S)), "n_tracks": len(pairs), "spearman": round(obs, 4),
            "null_p05": round(float(np.percentile(null, 5)), 4),
            "p": round(float((null <= obs).mean()), 4),
            "significant": bool(obs < 0 and (null <= obs).mean() < 0.05)}


def per_track(pairs: dict, rng, kind: str) -> dict:
    """트랙별 판정 — **[D-11]대로 순위를 안 읽는다.** 「구별되는가」까지만."""
    out = {}
    for tr, (s, d) in pairs.items():
        obs = float(spearmanr(s, d).statistic)
        null = np.empty(N_PERM)
        for i in range(N_PERM):
            ss = (rng.permutation(s) if kind == "iid"
                  else _shift(s, int(rng.integers(1, max(2, len(s))))))
            null[i] = spearmanr(ss, d).statistic
        out[tr] = {"spearman": round(obs, 4),
                   "p": round(float((null <= obs).mean()), 4),
                   "significant": bool(obs < 0 and (null <= obs).mean() < 0.05)}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-y AW 정합 재판")
    ap.add_argument("--json", default="aw_rescore.json")
    args = ap.parse_args()

    print("§8-y — AW 정합 재판. 선언은 커밋 5da8cbc에 잠겨 있다\n")
    print("⚠ **새 측정이 없다.** 기존 산출물과 등록된 주석만 재조립한다")
    print("⚠ **0단계 완료** — 선언 전문 어디에도 AW의 트랙별 요구가 없다.")
    print("   정합 재판이 맞고 새 검사가 아니다")
    print("⚠ null 2종을 **미리 잠갔다** — iid 재배정 · 트랙 내 순환 이동\n")

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    ev_v2 = {}
    for p in mr.target_paths(None):
        a = reg.get(p.name)
        if a:
            ev_v2[p.stem] = [e.t for e in a.events]
    # v1 — 보존본을 직접 읽는다. **커밋됐고 수정 안 됐으므로 사전 등록 상태다**
    ev_v1 = dict(ev_v2)
    v1p = ROOT / "Docs" / "annotations" / "_laur_cry_of_viyella_v1.md"
    if v1p.exists():
        a1 = ann_mod.load(v1p)
        key = a1.meta.get("source_file", "")
        for stem in ev_v1:
            if key.startswith(stem[:12]):
                ev_v1[stem] = [e.t for e in a1.events]

    doc: dict = {"declared_commit": "5da8cbc", "n_perm": N_PERM,
                 "step0": "선언 전문 재독 완료 — AW의 트랙별 요구 없음. 정합 재판",
                 "expected_per_track": EXPECTED, "version": {}}

    for ver, evs, gfile in (("v1", ev_v1, "gradient.json"),
                            ("v2", ev_v2, "gradient_v2.json"),
                            ("ax", ev_v2, "gradient_ax.json")):
        gp = OUT / gfile
        if not gp.exists():
            continue
        pairs = load_pairs(json.loads(gp.read_text(encoding="utf-8")), evs)
        rec: dict = {"source": gfile, "n_tracks": len(pairs)}

        # ── BG 자기점검
        bg = {}
        for tr, (s, d) in pairs.items():
            rho = round(float(spearmanr(s, d).statistic), 3)
            exp = EXPECTED[ver].get(tr)
            bg[tr] = {"recomputed": rho, "expected_8s": exp,
                      "match": (exp is None or abs(rho - exp) <= 0.002)}
        rec["BG"] = {"rows": bg,
                     "verdict": ("성립" if all(v["match"] for v in bg.values())
                                 else "**불성립 — 재판 코드가 틀렸다.** 아래 판정 불가")}

        if rec["BG"]["verdict"] != "성립":
            print(f"━━ BG ({ver}) → {rec['BG']['verdict']}")
            for tr, v in bg.items():
                print(f"   {tr[:28]:30}재계산 {v['recomputed']:+.3f} vs "
                      f"§8-s {v['expected_8s']}")
            doc["version"][ver] = rec
            continue

        rng = np.random.default_rng(SEED)
        rec["pooled"] = {k: stratified_test(pairs, np.random.default_rng(SEED), k)
                         for k in ("iid", "roll")}
        rec["per_track"] = {k: per_track(pairs, np.random.default_rng(SEED), k)
                            for k in ("iid", "roll")}
        doc["version"][ver] = rec

        print(f"━━ {ver}  ({gfile})")
        print(f"   BG 자기점검 → **{rec['BG']['verdict']}**")
        for k in ("iid", "roll"):
            p = rec["pooled"][k]
            nm = "iid 재배정" if k == "iid" else "순환 이동"
            print(f"   풀링·층화 [{nm:8}] n={p['n']:4d} ρ={p['spearman']:+.4f} "
                  f"p={p['p']:.4f} {'○' if p['significant'] else '×'}")
        print(f"   {'트랙':30}{'ρ':>9}{'iid p':>9}{'roll p':>9}")
        for tr in pairs:
            a_ = rec["per_track"]["iid"][tr]
            b_ = rec["per_track"]["roll"][tr]
            print(f"   {tr[:28]:30}{a_['spearman']:+9.3f}{a_['p']:9.4f}"
                  f"{b_['p']:9.4f}  {'○' if a_['significant'] else '×'}"
                  f"{'○' if b_['significant'] else '×'}")
        print()

    # ── 채점
    ok = [doc["version"][k] for k in ("v1", "v2")
          if "pooled" in doc["version"].get(k, {})]
    be = all(v["pooled"]["roll"]["significant"] for v in ok) and len(ok) == 2
    doc["BE"] = {"rule": "풀링·층화 ρ<0 이고 순환 이동 null에서도 p<0.05 — v1·v2 모두",
                 "verdict": ("성립" if be else
                             "불성립 — **AW의 성립이 자기상관 인공물이었다.** "
                             "표적 교체가 유일한 길로 남는다")}
    print(f"━━ BE (본) → **{doc['BE']['verdict']}**")
    if ok:
        n_iid = sum(x["significant"] for x in ok[0]["per_track"]["iid"].values())
        n_rol = sum(x["significant"] for x in ok[0]["per_track"]["roll"].values())
        doc["BF"] = {"n_sig_iid": n_iid, "n_sig_roll": n_rol,
                     "note": ("[D-11] — n=4에 오차 막대가 없다. 순위를 안 읽고 "
                              "**구별되는가**까지만 읽는다")}
        print(f"━━ BF (대조) — 트랙별 유의: iid {n_iid}/4 → 순환 이동 {n_rol}/4")

    # ── AX (§8-r 대조) — 회계 트리거 vs 좌표 트리거. **손이 이겨도 정보다**
    ax, v2 = doc["version"].get("ax"), doc["version"].get("v2")
    if ax and v2 and "pooled" in ax and "pooled" in v2:
        a_, b_ = v2["pooled"]["roll"], ax["pooled"]["roll"]
        doc["AX"] = {
            "accounting": {"rho": a_["spearman"], "p_roll": a_["p"], "n": a_["n"]},
            "coord": {"rho": b_["spearman"], "p_roll": b_["p"], "n": b_["n"]},
            "rule": "회계 트리거가 좌표 트리거보다 AW에서 낫다는 보장은 없다",
            "note": "**손이 이겨도 정보다** — 좌표 쪽이 나으면 [M-22]를 다시 본다",
            "verdict": ("회계 우세" if a_["spearman"] < b_["spearman"] else
                        "**좌표 우세 — [M-22]를 다시 봐야 한다**")}
        print(f"\n━━ AX (대조) — 풀링·층화 · 순환 이동 null (v2 주석)")
        print(f"   회계 트리거  ρ={a_['spearman']:+.4f}  p={a_['p']:.4f}  n={a_['n']}")
        print(f"   좌표 트리거  ρ={b_['spearman']:+.4f}  p={b_['p']:.4f}  n={b_['n']}")
        print(f"   → **{doc['AX']['verdict']}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
