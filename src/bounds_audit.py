"""⚠ **이 도구는 결함이 확인됐다. 고치기 전에 쓰지 마라** (§10-i, 2026-08-01).

§10-h — **`out/*.json`의 경계 전수 대조.** 선언은 HANDOFF §22에 잠겨 있다.

## ⚠ 무엇이 고장났나 — **먼저 읽는다**

선언이 *"어느 형제가 「그」 관측인지 고르지 않는다"*(사후 선택 회피)로 짝을
**규칙 생성**했고, *"무의미한 쌍은 위반도 안 낼 것"*이라고 적었다. **그 가정에
근거가 없었다** ([L-50]):

    ceiling_occupancy 0.207  vs  duration_s 634.76      단위가 다르다
    chance 0.2               vs  median_step 0.31       비율 vs 초
    floor 0.311              vs  seg 0                  seg는 **인덱스**다

**수치 크기가 다르면 무의미한 쌍은 반드시 위반을 낸다.** 위반 499건이 거의 전부
그것이었고 본 예측이 5.08%로 죽었는데 **죽음의 내용을 못 적었다.**

**고치려면 짝을 이름 사전으로 선언에 박아야 하고, 그건 새 선언이다** ([D-13]).
그 전까지 이 도구의 출력은 **읽으면 안 된다** — `--broken-ok` 없이는 안 돈다.

`out/bounds_audit.json`은 그 결함 상태의 산출물이다(gitignore라 리포에는 없다).
**§10-i 채점 수치는 `Docs/Archive/handoff/HANDOFF_2026-08-01_§10완결.md`에 있다.**

---


## 왜

§10-g가 `predictor` npz만 봤다. 주석자 지적 — *"`H_x`처럼 만들어진 수치도
미검증한 것들은 싹 해봐야 할 수 있음"* — 의 나머지 절반이다.

**「이름이 어디에도 안 나오는 키」로 훑는 검사는 약하다** — `out/*.json`은 대부분
채점된 판의 산출물이라 판정문이 읽고 지나갔다. **`H_x`의 실패 형태로 본다** —
*"관측과 천장·바닥이 나란히 실렸는데 대조된 적이 없다"*.

## 경계 두 종류를 갈라서 본다

    ① 이론 경계   ceiling* · *floor* · chance*     관측이 넘으면 **파탄** (= H_x)
    ② 대조 바닥   null_* · random_p95 · perm_*     관측이 넘는 것이 **신호**

**섞으면 안 된다.** `H_x`가 하한을 100% 위반한 것은 파탄이었고, 관측이
`null_p95`를 넘는 것은 성립이다.

## 짝 짓기 — 사후 선택을 없앤다

**어느 형제가 「그」 관측인지 고르지 않는다.** 같은 dict 안 형제 수치 필드
**전부**와 대조하고 **경계 밖으로 나간 쌍만** 표로 낸다. 고르면 그 선택이 자유
파라미터가 된다 ([D-21] [L-47]). 무의미한 쌍(`noise_floor` vs `sample_rate`)은
섞이지만 **위반도 안 내므로 표에 안 뜬다.**

## 예측 (HANDOFF §22)

    BY  천장·관문   경계 44종 중 형제 관측이 있는 것이 **과반**
    BZ  본         **이론 경계에서 위반 쌍 비율 < 5%**
    CA  대조·정보   대조 바닥에서 관측이 **전부 같은 쪽**인 파일이 절반 미만
    CB  보고만     형제 없는 경계 · 이름이 어디에도 안 나오는 키

용법:

    python src/bounds_audit.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

VIOLATION_MAX = 0.05        # BZ. 선언에 잠김
ONE_SIDED_MAX = 0.50        # CA. 선언에 잠김

# ── 경계 분류. **이름이 방향을 정한다** (선언 §22)
THEORY = re.compile(r'(ceiling|floor|chance)', re.I)
CONTROL = re.compile(r'(null|random|perm|surrogate)', re.I)
UPPER = re.compile(r'(ceiling|chance|_p9[05]|_p95|_hi$|cap)', re.I)
LOWER = re.compile(r'(floor|_p0[05]|_p10|_lo$)', re.I)
BOTH = re.compile(r'(_median|_mean|_p80|_band)', re.I)
# 경계처럼 보이지만 경계가 아닌 것 — 반복 횟수 · 표본 수 · 설정값
SKIP = re.compile(r'(reps|^n_|_n$|seed|^n$|hw_floor|n_above_floor|fmin|'
                  r'sample_rate|channels|threshold|_flag)', re.I)

BOUND = re.compile(r'(ceiling|floor|_lo$|_hi$|_p05|_p95|_p80|_p10|_p90|'
                   r'null|chance|random|perm|surrogate|cap)', re.I)


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def walk(o, path=""):
    """경계 필드를 가진 dict마다 `(경로, 경계들, 형제 수치들)`."""
    if isinstance(o, dict):
        b = [k for k in o if BOUND.search(k) and not SKIP.search(k) and is_num(o[k])]
        sib = [k for k in o if not BOUND.search(k) and not SKIP.search(k)
               and is_num(o[k])]
        if b:
            yield path, o, b, sib
        for k, v in o.items():
            yield from walk(v, f"{path}.{k}" if path else k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            if isinstance(v, (dict, list)):
                yield from walk(v, f"{path}[{i}]")


def direction(name: str) -> str:
    if BOTH.search(name):
        return "both"
    if UPPER.search(name):
        return "upper"
    if LOWER.search(name):
        return "lower"
    return "both"


def kind(name: str) -> str:
    if THEORY.search(name):
        return "theory"
    if CONTROL.search(name):
        return "control"
    return "other"


def audit_file(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:                                   # noqa: BLE001
        return {"error": str(e)}
    viol, pairs, orphan = [], 0, []
    side = defaultdict(list)
    for loc, node, bounds, sibs in walk(d):
        for b in bounds:
            if not sibs:
                orphan.append(f"{loc}.{b}" if loc else b)
                continue
            bv, dr, kd = node[b], direction(b), kind(b)
            for s in sibs:
                sv = node[s]
                pairs += 1
                over = sv > bv
                if kd == "control" and dr != "both":
                    side[b].append(bool(over if dr == "upper" else not over))
                if kd != "theory" or dr == "both":
                    continue
                bad = over if dr == "upper" else (sv < bv)
                if bad:
                    viol.append({"loc": loc, "bound": b, "bound_value": bv,
                                 "observed_field": s, "observed": sv,
                                 "direction": dr})
    one_sided = {b: len(v) for b, v in side.items()
                 if len(v) >= 3 and (all(v) or not any(v))}
    return {"n_pairs": pairs, "n_violations": len(viol),
            "violations": viol[:20], "orphan_bounds": sorted(set(orphan)),
            "control_one_sided": one_sided,
            "n_control_bounds": len(side)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§10-h out/*.json 경계 전수 대조")
    ap.add_argument("--json", default="bounds_audit.json")
    ap.add_argument("--broken-ok", action="store_true",
                    help="결함을 알고도 돌린다 (§10-i · [L-50]). "
                         "출력을 판정에 쓰지 말 것")
    args = ap.parse_args()

    if not args.broken_ok:
        print("⚠ **이 도구는 결함이 확인됐다** (§10-i, 2026-08-01 · [L-50])\n")
        print("   짝을 규칙으로 생성해 **무의미한 쌍**이 위반을 만든다 —")
        print("   `ceiling_occupancy 0.207 vs duration_s 634.76` 같은 것들이고,")
        print("   §10-i의 위반 499건이 거의 전부 그것이었다.\n")
        print("   고치려면 **짝을 이름 사전으로 선언에 박아야 하고 새 선언이다** ([D-13]).")
        print("   그 전까지 이 출력은 **판정에 쓰면 안 된다.**\n")
        print("   그래도 돌리려면: python src/bounds_audit.py --broken-ok")
        return

    print("⚠ **결함을 알고 도는 중이다.** 출력을 판정에 쓰지 말 것 ([L-50])\n")
    print("§10-h — out/*.json 경계 전수 대조. 선언은 HANDOFF §22\n")
    print("⚠ 이론 경계(넘으면 파탄)와 대조 바닥(넘는 것이 신호)을 **갈라서** 본다")
    print("⚠ 어느 형제가 「그」 관측인지 **안 고른다** — 전부 대조하고 위반만 낸다")
    print("⚠ **점검이지 수리가 아니다** ([D-13])\n")

    files = sorted(OUT.glob("*.json"))
    per, tot_pairs, tot_viol = {}, 0, 0
    bound_names, orphans = Counter(), []
    for p in files:
        r = audit_file(p)
        if "error" in r:
            print(f"   ⚠ {p.name} 읽기 실패 — {r['error']}")
            continue
        per[p.name] = r
        tot_pairs += r["n_pairs"]
        tot_viol += r["n_violations"]
        orphans += [f"{p.name}:{o}" for o in r["orphan_bounds"]]
    for p in files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:                                     # noqa: BLE001
            continue
        for _loc, _node, bs, _s in walk(d):
            bound_names.update(bs)

    n_bounds = len(bound_names)
    matched = sum(1 for p in per.values() for _ in [0]) and None
    orph_names = {o.split(":")[-1].split(".")[-1] for o in orphans}
    n_matched = n_bounds - len(orph_names & set(bound_names))
    by = {"n_bound_names": n_bounds, "n_matched": n_matched,
          "n_orphan_names": len(orph_names & set(bound_names)),
          "rule": "경계 필드 이름 중 형제 관측이 있는 것이 과반",
          "verdict": ("성립" if n_matched * 2 > n_bounds else
                      "불성립 — 자동 대조가 안 된다. 손으로 해야 한다")}
    print(f"━━ BY (천장·관문) → **{by['verdict']}**")
    print(f"   경계 필드 이름 {n_bounds}종 · 짝 맞춘 것 {n_matched}종 "
          f"· 형제 없는 것 {by['n_orphan_names']}종 · 대조 쌍 {tot_pairs:,}개")

    frac = tot_viol / max(tot_pairs, 1)
    worst = sorted(((v["n_violations"], k) for k, v in per.items()), reverse=True)
    bz = {"n_pairs": tot_pairs, "n_violations": tot_viol,
          "frac": round(frac, 6), "threshold": VIOLATION_MAX,
          "rule": f"이론 경계 위반 쌍 비율 < {VIOLATION_MAX:.0%}",
          "verdict": ("성립" if frac < VIOLATION_MAX else
                      "불성립 — H_x형 파탄이 또 있다. 적고 멈춘다 [D-13]")}
    print(f"\n━━ BZ (본) → **{bz['verdict']}**")
    print(f"   이론 경계 위반 {tot_viol}건 / 대조 쌍 {tot_pairs:,}개 = {frac:.4%}")
    for n, k in worst[:6]:
        if n:
            print(f"   ◀ {k:32} 위반 {n}건")

    n_os = sum(1 for r in per.values() if r["control_one_sided"])
    n_cf = sum(1 for r in per.values() if r["n_control_bounds"])
    ca = {"n_files_with_control": n_cf, "n_files_one_sided": n_os,
          "frac": round(n_os / max(n_cf, 1), 4), "threshold": ONE_SIDED_MAX,
          "rule": f"대조 바닥이 전부 같은 쪽인 파일이 {ONE_SIDED_MAX:.0%} 미만",
          "verdict": ("성립" if n_os < ONE_SIDED_MAX * max(n_cf, 1) else
                      "불성립 — 그 바닥들이 정보를 안 나른다 ([M-43])")}
    print(f"\n━━ CA (대조·정보) → **{ca['verdict']}**")
    print(f"   대조 바닥을 실은 파일 {n_cf}개 중 **전부 같은 쪽** {n_os}개 "
          f"({ca['frac']:.0%})")
    for k, r in per.items():
        if r["control_one_sided"]:
            print(f"   ◀ {k:32} {list(r['control_one_sided'])[:4]}")

    print(f"\n━━ CB (보고만) — 형제 없는 경계 {len(set(orphans))}건")
    for o in sorted(set(orphans))[:12]:
        print(f"   {o}")
    print("   그리고 이름이 코드·문서 어디에도 안 나오는 키 6종: "
          "A_unit_s · C_unit_s · final0~2+dbn · n_correct")
    print("   ⚠ **판정에 안 쓴다**")

    doc = {"declared": "HANDOFF §22", "n_files": len(per),
           "BY": by, "BZ": bz, "CA": ca,
           "CB": {"orphan_bounds": sorted(set(orphans)),
                  "unnamed_keys": ["A_unit_s", "C_unit_s", "final0+dbn",
                                   "final1+dbn", "final2+dbn", "n_correct"],
                  "status": "**보고만.** 판정에 안 쓴다"},
           "per_file": per}
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
