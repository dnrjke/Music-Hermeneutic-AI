"""§10-e — **누설 자기점검을 도구로.** 선언은 HANDOFF §18에 잠겨 있다.

## 왜 이것이 코드가 되는가

두 판 연속으로 자기점검이 **한 방향만** 봤다.

    [L-48] §9-a   "위조가 다른가"는 검사하고 "위조를 골라낼 수 있는가"는 안 물었다
    [L-49] §10-a  "쌍이 있는가"는 검사하고 "쌍이 독립인가"는 안 물었다

**둘 다 처방을 적어 뒀는데 손으로 하는 처방이었다.** 손으로 되는 것을 도구로
만들면 다음 판이 안 잊는다.

## 무엇을 내는가

    audit(items, label, fields)   필드 하나하나에 대해 「이 필드만 보고
                                  두 군을 가를 수 있는가」 — AUC / 최선 단일값
    inherited(items, src_fields)  대조 항목이 출처에서 그대로 물려받은 필드
    pair_overlap(pairs)           짝지은 두 측정이 같은 표본·창을 공유하는 비율

문턱은 **선언에 박혀 있다** ([D-21]) — 누설 AUC ≥ 0.75 · 겹침 ≥ 0.50.

## ⚠ 한 겹만 막는다

**단일 필드만 본다.** 필드 **둘의 조합**이 가르는 경우는 안 잡힌다 — 조합까지
돌리면 자유도가 터진다. 선언에 그렇게 적었다.

## 이 도구의 실제 의의 — **§9-a 재실행이 아니다**

만든 계기는 §9-a 검증 과제였지만 **그 과제는 다시 안 한다**(응답자 결정). 그래서
*"쓸 데 없는 것을 만들었다"*로 읽힐 수 있는데, 값어치는 다른 데 있다:

**① 이 프로젝트에서 **유일하게** 산문 처방을 실행 가능한 검사로 바꾼 것이다.**
[L-48]·[L-49]는 *"모든 필드에 대해 돌려라"* · *"독립성 항을 넣어라"*라고 적었는데,
**산문 처방은 이 세션에서 네 번 안 지켜졌다.** 함수는 안 지켜질 수가 없다 —
부르기만 하면 된다.

**② 프로젝트 자신의 과거 실패 둘에 대해 검증됐다.** 도구가 정답을 아는 자료로
검증되는 일은 드물다:

    §9-a 누설    `생존 문턱` AUC 0.8033 ◀ 경보     — [L-48]이 **사후에** 찾은 그 필드
    §10-a 겹침   lag 1 99.5% ◀ · lag 2·3 조용     — 거짓 경보를 안 낸다

**③ 반사실이 구체적이다.** `pair_overlap`을 §10-a **선언 시점에** 불렀다면
*"lag-1 쌍의 100%가 창 겹침"*이 **판을 돌리기 전에** 나왔다. 그 판은 관측의
내용을 못 적은 채 죽었고, 그 비용이 판 하나다.

**④ 이 세션이 낸 계기 실패 넷 중 둘을 미리 잡는 모양이다** — §10-a(겹침) ·
§10-h(무의미한 짝). 나머지 둘(§10-l·§10-p의 관문 구조)은 이 도구의 관할 밖이고,
그건 [L-53]이 절차로 받는다.

**한계는 그대로다** — 한 겹만 막고(단일 필드), 강한 누설만 잡는다(§9-a 여유 0.053).

## 부르는 자리

**대조·null·surrogate를 만드는 자리에서 부른다.** [L-49] 처방 ③ — 사람에게
보여주는 대조에만 걸지 않는다. **도구가 있어도 안 부르면 소용없다.**

⚠ **2026-08-01 현재 호출자가 0개다.** 이 도구의 값어치는 **다음 판이 부르는
순간에만** 실현된다.

용법:

    python src/leakage.py          # 자기검증 ① ② 를 돌린다
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

AUC_FLAG = 0.75           # 누설 경보. 0.5가 우연. 선언에 잠김
OVERLAP_FLAG = 0.50       # 겹침 경보. 선언에 잠김


# ─────────────────────────────────────────────────────────── [L-48] ②

def _auc(x: np.ndarray, y: np.ndarray) -> float:
    """순위 기반 AUC. **대칭으로 낸다** — 어느 방향으로든 가르면 누설이다."""
    from scipy.stats import rankdata

    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(x)
    a = (r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return float(max(a, 1.0 - a))


def _best_category(v: list, y: np.ndarray) -> tuple[float, str | None]:
    """범주형 — **단일 값 하나로 가를 때의 최선 정확도.**

    「이 값이면 위조」라는 규칙 하나로 얼마나 맞히는가. 우연은 다수군 비율이라
    그것을 빼서 **우연 대비 이득**이 아니라 **정확도 자체**를 낸다 — 문턱은
    AUC와 같은 눈금에 두기 위해 균형 정확도로 적는다.
    """
    best, who = 0.5, None
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan"), None
    for u in sorted(set(map(str, v))):
        m = np.array([str(z) == u for z in v])
        acc = 0.5 * ((m & y).sum() / n1 + (~m & ~y).sum() / n0)
        acc = max(acc, 1.0 - acc)
        if acc > best:
            best, who = acc, u
    return float(best), who


def audit(items: list[dict], label: str, fields: list[str] | None = None,
          flag: float = AUC_FLAG) -> dict:
    """**[L-48] 처방 ② — 모든 필드에 대해 「이 필드만 보고 가를 수 있는가」.**

    `label`은 bool로 읽히는 키. 집합·리스트 필드는 **크기**로 잰다(내용까지
    보려면 별도 지표가 필요하고 그건 이 도구의 한 겹 밖이다).
    """
    y = np.array([bool(it[label]) for it in items])
    keys = fields or sorted({k for it in items for k in it if k != label})
    rows = {}
    for k in keys:
        vals = [it.get(k) for it in items]
        if any(v is None for v in vals):
            rows[k] = {"kind": "결측 있음 — 건너뜀",
                       "n_missing": sum(v is None for v in vals)}
            continue
        if all(isinstance(v, (list, tuple, set)) for v in vals):
            s = _auc(np.array([len(v) for v in vals], dtype=float), y)
            rows[k] = {"kind": "집합(크기)", "auc": round(s, 4),
                       "flagged": bool(s >= flag)}
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool)
                 for v in vals):
            s = _auc(np.asarray(vals, dtype=float), y)
            rows[k] = {"kind": "수치", "auc": round(s, 4),
                       "flagged": bool(s >= flag)}
        else:
            s, who = _best_category(vals, y)
            rows[k] = {"kind": "범주", "auc": round(s, 4), "best_value": who,
                       "flagged": bool(s >= flag)}
    fl = [k for k, r in rows.items() if r.get("flagged")]
    return {"n": len(items), "n_positive": int(y.sum()), "threshold": flag,
            "fields": rows, "flagged": fl,
            "verdict": ("누설 경보 — " + ", ".join(f"`{k}`" for k in fl)
                        if fl else "단일 필드 누설 없음 (한 겹 기준)")}


# ─────────────────────────────────────────────────────────── [L-48] ①

def inherited(items: list[dict], label: str, content_fields: list[str],
              src_key: str, own_key: str) -> dict:
    """**[L-48] 처방 ① — 대조 항목이 출처에서 그대로 물려받은 필드를 센다.**

    위조가 `src_key` 시점의 내용을 `own_key` 시점에 붙인 것이라면, **내용
    필드는 출처와 같고 시점만 다르다.** 상속 목록이 곧 누설 후보다 — §9-a에서
    생존 문턱이 그랬다.
    """
    pos = [it for it in items if bool(it[label])]
    rows = {}
    for k in content_fields:
        same = sum(1 for it in pos
                   if it.get(f"{k}__at_src") == it.get(f"{k}__shown"))
        rows[k] = {"n": len(pos), "n_same_as_source": same,
                   "frac": round(same / max(len(pos), 1), 4)}
    inh = [k for k, r in rows.items() if r["frac"] > 0.99]
    return {"source_key": src_key, "own_key": own_key, "fields": rows,
            "fully_inherited": inh,
            "note": "**상속 목록이 곧 누설 후보다** — `audit`으로 확인한다"}


# ─────────────────────────────────────────────────────────── [L-49] ①

def pair_overlap(pairs: list[dict], window: float,
                 flag: float = OVERLAP_FLAG) -> dict:
    """**[L-49] 처방 ① — 짝지은 두 측정이 같은 창을 공유하는 비율.**

    `pairs`의 각 항목은 `{"t1": .., "t2": ..}`이고, **항목마다 `"window"`를
    실을 수 있다.** 창이 `±window`면 두 창은 간격이 `2·window` 미만일 때 겹친다.
    **`n`이 충분한가와 별개 항목이다.**

    ⚠ **창을 통째로 평균 내지 말 것.** 트랙마다 마디 길이가 1.16~2.18 s로
    다르므로 평균 창을 쓰면 짧은 트랙에서 겹침을 놓치고 긴 트랙에서 없는 겹침을
    만든다 — 실제로 그 형태의 오류를 이 도구가 처음 돌 때 냈다.
    """
    if not pairs:
        return {"n": 0, "undecidable": "쌍이 없다 [D-19]"}
    gaps = np.array([abs(p["t2"] - p["t1"]) for p in pairs], dtype=float)
    wins = np.array([float(p.get("window", window)) for p in pairs], dtype=float)
    ov = gaps < 2 * wins
    frac = float(ov.mean())
    return {"n": len(pairs), "window_median": round(float(np.median(wins)), 4),
            "window_range": [round(float(wins.min()), 4),
                             round(float(wins.max()), 4)],
            "overlap_frac": round(frac, 4),
            "gap_median": round(float(np.median(gaps)), 4),
            "gap_min": round(float(gaps.min()), 4),
            "threshold": flag, "flagged": bool(frac >= flag),
            "verdict": ("겹침 경보 — 두 측정이 같은 자료를 본다"
                        if frac >= flag else "겹침 없음")}


# ─────────────────────────────────────────────────────────── 자기검증

def selfcheck_9a(verbose: bool = True) -> dict:
    """① §9-a — **`생존 문턱`이 경보를 울려야 한다.**

    응답자에게 보인 필드를 키 + 회계 산출물에서 재구성한다. 위조는 **내용이
    출처 시점에서 오고 시점만 이 자리**이므로, 내용 필드는 `decoy_source_t`의
    언급에서 받는다.
    """
    key = json.loads((ROOT / "Docs" / "Archive" / "verify" /
                      "2026-08-01_§9-a" / "verify_key.json").read_text("utf-8"))
    grad = json.loads((OUT / key.get("gradient", "gradient_v2.json"))
                      .read_text("utf-8"))["track"]
    items = []
    for it in key["items"]:
        ms = {round(m["t"], 2): m for m in grad[it["track"]]["mentions"]}
        src_t = it["decoy_source_t"] if it["is_decoy"] else it["t"]
        m = ms.get(round(src_t, 2))
        if m is None:
            continue
        ref = m.get("reference", {}) or {}
        items.append({
            "is_decoy": bool(it["is_decoy"]),
            "트랙": it["track"],
            "시점": float(it["t"]),
            "생존 문턱": float(m["survival"]),
            "움직인 좌표 수": int(m.get("n_axes", len(m.get("axes", [])))),
            "참조 군데 수": int(ref.get("n_blobs", 0)),
            "상위k 질량": float(ref.get("topk_coverage", 0.0)),
        })
    a = audit(items, "is_decoy")
    ok = "생존 문턱" in a["flagged"]
    if verbose:
        print("━━ 자기검증 ① §9-a 누설 — **`생존 문턱`을 잡아야 한다**")
        for k, r in a["fields"].items():
            if "auc" not in r:
                continue
            print(f"   {k:14} {r['kind']:9} AUC {r['auc']:.4f}"
                  f"  {'◀ 경보' if r['flagged'] else ''}")
        print(f"   → {a['verdict']}")
        print(f"   → 검증 **{'통과' if ok else '실패 — 도구를 못 쓴다'}**\n")
    return {"audit": a, "caught_survival": ok, "n_items": len(items)}


def selfcheck_10a(verbose: bool = True) -> dict:
    """② §10-a 겹침 — **lag 1은 울리고 lag 2·3은 안 울려야 한다.**

    **뒷조건이 핵심이다** — 전부 경보하는 도구는 아무것도 안 잡는 도구와 같다.
    """
    grad = json.loads((OUT / "gradient.json").read_text("utf-8"))["track"]
    out, ok = {}, True
    for lag in (1, 2, 3):
        pr = []
        for v in grad.values():
            if "mentions" not in v:
                continue
            t = [m["t"] for m in v["mentions"]]
            bar = float(v["bar_s"])          # **트랙별 창.** 평균 내지 않는다
            pr += [{"t1": t[i], "t2": t[i + lag], "window": bar}
                   for i in range(len(t) - lag)]
        r = pair_overlap(pr, window=float("nan"))
        out[str(lag)] = r
        ok &= (r["flagged"] if lag == 1 else not r["flagged"])
    if verbose:
        print("━━ 자기검증 ② §10-a 겹침 — **lag 1만 울려야 한다**")
        for lag, r in out.items():
            print(f"   lag {lag}  겹침 {r['overlap_frac']:.1%} "
                  f"(간격 중앙 {r['gap_median']:.2f}s, 창 ±"
                  f"{r['window_range'][0]:.2f}~{r['window_range'][1]:.2f}s)"
                  f"  {'◀ 경보' if r['flagged'] else ''}")
        print(f"   → 검증 **{'통과' if ok else '실패 — 거짓 경보이거나 못 잡는다'}**\n")
    return {"by_lag": out, "lag1_flagged": out["1"]["flagged"],
            "lag23_silent": not (out["2"]["flagged"] or out["3"]["flagged"]),
            "ok": ok}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§10-e 누설 자기점검 도구")
    ap.add_argument("--json", default="leakage_selfcheck.json")
    args = ap.parse_args()

    print("§10-e — 누설 자기점검 도구. 선언은 HANDOFF §18\n")
    print("⚠ **예측이 없다.** 음악에 대한 주장을 하나도 안 한다 — 계기 판이다")
    print(f"⚠ 문턱은 선언에 잠겨 있다 — 누설 AUC ≥ {AUC_FLAG} · 겹침 ≥ {OVERLAP_FLAG}")
    print("⚠ **한 겹만 막는다** — 단일 필드만 본다. 조합은 안 잡힌다\n")

    a = selfcheck_9a()
    b = selfcheck_10a()
    ok = a["caught_survival"] and b["ok"]
    print(f"━━ 도구 판정 → **{'쓸 수 있다' if ok else '못 쓴다'}**")
    if not ok:
        print("   ⚠ 아는 실패를 못 잡거나 거짓 경보를 낸다. **그렇게 적는다**")

    doc = {"declared": "HANDOFF §18", "auc_flag": AUC_FLAG,
           "overlap_flag": OVERLAP_FLAG,
           "selfcheck_9a": a, "selfcheck_10a": b,
           "usable": bool(ok),
           "limits": ["단일 필드만 본다 — 조합은 안 잡힌다",
                      "§9-a 재구성은 키 + 회계 산출물에서 온다 (과제 산문은 아니다)",
                      "도구가 있어도 부르지 않으면 소용없다"]}
    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
