"""§10-j — **상위 스케일 hub 진단.** 선언은 HANDOFF §24 (+수정)에 잠겨 있다.

## 무엇이 열려 있었나

§4가 *"선택이 아니라 필수"*로 남긴 가장 오래된 항목이다.

    프레임 스케일   원본 2.64x  ·  블록 셔플 **2.59x**   → 순서를 깨도 안 움직인다

**인간 기준선이 장거리를 요구한다** — 주석의 되돌아가기가 4:09→1:02, **190초**다.

## 기전을 먼저 적는다 ([L-36])

**k-occurrence는 원리상 순서에 둔감할 수 있다.** hub 점수를 정하는 것은 **벡터
구름의 기하**(중심에 가까운 벡터가 인기 있다)이고, 순서를 섞어도 **다중집합이
보존되면 기하가 그대로**다. 바뀌는 것은 인과 마스크가 누구에게 누구를 보여주는가뿐.

**기전이 위험을 진다** — 기전이 맞으면 위상 무작위화(구름 기하 자체를 바꾼다)는
**움직여야** 한다. 둘 다 안 움직이면 계기가 죽은 것이고 판정 불가다.

## ⚠ 수정 — `bar`는 표본이 아니다

    D1 상수   TOP_K = 50 · ELIG_MULT = 4  →  질의 자격에 후보 **≥ 200개**
    bar 단위  전곡 82~154개               →  **자격 질의 0개**

k-occurrence 집중도는 `N ≫ k ≫ 1`을 요구한다. **판정은 `beat`만** 하고
`bar` 이상은 보고만 한다. `k`는 **{3,5,10,20} 스윕**이고 고르지 않는다 ([R-27]) —
판정은 **네 칸 전부에서 같은 결론**일 때만.

## 예측 (HANDOFF §24)

    CC  천장·관문   시드 5회 gini 배율 표준편차 < 0.05
    CD  계기 감도   **위상 무작위화가 움직인다** — |Δ| > 오차 × 3   ([L-30] 관문)
    CE  본         **순서 파괴가 안 움직인다** — 두 surrogate 다 |Δ| < 오차 × 3
    CF  보고만     bar · 4bar · 8bar · top1pct · 유사도 분포

용법:

    python src/hub_scale.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hub_diagnosis as hd         # noqa: E402
import multirate as mr             # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

K_SWEEP = (3, 5, 10, 20)        # **고르지 않는다** ([R-27]). 선언에 잠김
JUDGE_SCALES = ("beat",)        # 수정: bar 이상은 표본이 아니다
REPORT_SCALES = ("beat", "bar", "4bar", "8bar")
N_SEED = 5                      # CC — 추정 오차
ERR_MAX = 0.05                  # CC 문턱. 선언에 잠김
SIGMA_MULT = 3.0                # CD·CE 문턱 「오차 × 3」. 선언에 잠김
SEED0 = 20260801

# **짝을 이름으로 박는다** ([L-50]) — 규칙으로 생성하지 않는다
CONDITIONS = ("original", "phase_randomized", "block_shuffle", "unit_shuffle")
ORDER_BREAKING = ("block_shuffle", "unit_shuffle")


def load_full(path: Path) -> np.ndarray:
    """**전곡**을 모노로. D1의 120 s 고정 창은 트랙 간 비교용이고 이 판은
    트랙 안 짝 비교라 창 위치 잡음([L-11])을 안 들인다 (선언 §24)."""
    import soundfile as sf

    info = sf.info(str(path))
    if info.samplerate != hd.SR:
        raise ValueError(f"{path.name}: {info.samplerate} Hz")
    x, _ = sf.read(str(path), always_2d=True, dtype="float32")
    return x.mean(axis=1)


def fold(D: np.ndarray, edges_s: np.ndarray) -> np.ndarray:
    """log-mel을 **단위 안에서 평균**낸다. D1의 표현을 단위로 접은 것.

    ⚠ `logmel`은 **파형마다 한 번만** 돈다 — 스케일·`k`마다 다시 돌리면
    트랙당 240회가 되어 못 쓴다 (첫 판본이 그랬다).
    """
    fps = hd.SR / hd.HOP
    idx = np.clip((edges_s * fps).astype(int), 0, len(D))
    rows = [D[a:b].mean(axis=0) for a, b in zip(idx[:-1], idx[1:]) if b > a]
    return np.asarray(rows, dtype=np.float32)


def gini_ratio(X: np.ndarray, k: int, seed: int) -> dict | None:
    """관측 `gini` / null `gini`. **D1과 같은 루프·같은 마스크** (`hd`)."""
    valid = np.ones(len(X), dtype=bool)
    Xn, valid = hd.normalize(X, "centered")
    if valid.sum() < 4 * k + 2:
        return None
    r = hd.similarity_and_hubs(Xn, valid, k, lag=1, sim_lo=-1.0, seed=seed)
    qidx, vidx = r["qidx"], r["valid_idx"]
    if not len(qidx):
        return None
    pool = vidx[vidx <= qidx.max() - 1]
    if len(pool) < 4 * k:
        return None
    obs = hd.concentration(r["counts"][pool])
    nul = float(np.mean([hd.concentration(c[pool])["gini"] for c in r["nulls"]]))
    return {"gini_obs": obs["gini"], "gini_null": nul,
            "ratio": obs["gini"] / nul if abs(nul) > 1e-9 else float("nan"),
            "top1pct_share": obs["top1pct_share"],
            "n_pool": int(len(pool)), "n_queries": int(len(qidx))}


def spectrograms(y: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """**시드마다 파형 surrogate를 만들고 log-mel을 한 번씩만** 낸다.

    `unit_shuffle`은 파형이 아니라 **단위 벡터**의 순열이므로 여기서 안 만든다 —
    스케일마다 달라서 `fold` 뒤에 붙인다.
    """
    D0 = hd.logmel(y, hd.FMAX)
    per_seed = []
    for i in range(N_SEED):
        rng = np.random.default_rng(SEED0 + 1000 * i)
        per_seed.append({
            "phase_randomized": hd.logmel(hd.phase_randomize(y, rng), hd.FMAX),
            "block_shuffle": hd.logmel(hd.block_shuffle(y, rng, hd.BLOCK_S),
                                       hd.FMAX),
            "perm_rng": np.random.default_rng(SEED0 + 7 + i),
        })
    return D0, per_seed


def run_track(path: Path, device: str) -> dict:
    built = mr.build_track(path, device=device, scales=list(REPORT_SCALES))
    y = load_full(path)
    D0, per_seed = spectrograms(y)
    res: dict = {}
    for sc in REPORT_SCALES:
        s = built.get(sc)
        if s is None:
            continue
        edges = np.asarray(s.edges, dtype=float)
        X0 = fold(D0, edges)
        mats_by_seed = []
        for st in per_seed:
            m = {"original": X0,
                 "phase_randomized": fold(st["phase_randomized"], edges),
                 "block_shuffle": fold(st["block_shuffle"], edges)}
            m["unit_shuffle"] = X0[st["perm_rng"].permutation(len(X0))]
            mats_by_seed.append(m)
        per_k: dict = {}
        for k in K_SWEEP:
            per_seed_vals: dict = {c: [] for c in CONDITIONS}
            for i, mats in enumerate(mats_by_seed):
                for c in CONDITIONS:
                    g = gini_ratio(mats[c], k, seed=SEED0 + i)
                    if g is not None:
                        per_seed_vals[c].append(g["ratio"])
            row = {}
            for c, v in per_seed_vals.items():
                if not v:
                    continue
                row[c] = {"mean": round(float(np.mean(v)), 4),
                          "sd": round(float(np.std(v, ddof=1)) if len(v) > 1
                                      else 0.0, 4),
                          "n_seed": len(v)}
            if "original" in row:
                for c in CONDITIONS[1:]:
                    if c in row:
                        row[c]["delta"] = round(row[c]["mean"]
                                                - row["original"]["mean"], 4)
            per_k[str(k)] = row
        res[sc] = {"n_units": int(len(edges) - 1), "unit_s": round(float(s.unit_s), 3),
                   "by_k": per_k}
    return res


# ─────────────────────────────────────────────────────────── 채점

def _cells(doc: dict, scales: tuple[str, ...]):
    for tr, per in doc.items():
        for sc in scales:
            if sc not in per:
                continue
            for k, row in per[sc]["by_k"].items():
                yield tr, sc, k, row


def score_cc(doc: dict) -> dict:
    sds, worst = [], None
    for tr, sc, k, row in _cells(doc, JUDGE_SCALES):
        for c, v in row.items():
            sds.append(v["sd"])
            if worst is None or v["sd"] > worst[0]:
                worst = (v["sd"], f"{tr[:20]}/{sc}/k={k}/{c}")
    if not sds:
        return {"undecidable": "판정 스케일에 셀이 없다 [D-19]"}
    mx = float(max(sds))
    return {"n_cells": len(sds), "max_sd": round(mx, 4),
            "median_sd": round(float(np.median(sds)), 4),
            "worst": worst[1] if worst else None, "threshold": ERR_MAX,
            "rule": f"시드 {N_SEED}회 gini 배율 표준편차 < {ERR_MAX}",
            "verdict": ("성립" if mx < ERR_MAX else
                        "불성립 — 그 스케일은 아무것도 못 읽는다")}


def score_cd(doc: dict, err: float) -> dict:
    rows, ok = {}, True
    for tr, sc, k, row in _cells(doc, JUDGE_SCALES):
        if "phase_randomized" not in row:
            continue
        d = abs(row["phase_randomized"]["delta"])
        rows[f"{tr[:20]}/{sc}/k={k}"] = round(d, 4)
        ok &= d > SIGMA_MULT * err
    if not rows:
        return {"undecidable": "셀이 없다 [D-19]"}
    return {"per_cell": rows, "min_abs_delta": round(min(rows.values()), 4),
            "threshold": round(SIGMA_MULT * err, 4),
            "rule": f"|Δ| > 오차 × {SIGMA_MULT:g}, k 네 칸 전부",
            "verdict": ("성립" if ok else
                        "불성립 — 계기가 상위 스케일에서 죽었다. 아래 판정 불가 [L-30]")}


def score_ce(doc: dict, err: float) -> dict:
    rows, ok = {}, True
    for tr, sc, k, row in _cells(doc, JUDGE_SCALES):
        for c in ORDER_BREAKING:
            if c not in row:
                continue
            d = abs(row[c]["delta"])
            rows[f"{tr[:20]}/{sc}/k={k}/{c}"] = round(d, 4)
            ok &= d < SIGMA_MULT * err
    if not rows:
        return {"undecidable": "셀이 없다 [D-19]"}
    bad = {k: v for k, v in rows.items() if v >= SIGMA_MULT * err}
    return {"n_cells": len(rows), "max_abs_delta": round(max(rows.values()), 4),
            "median_abs_delta": round(float(np.median(list(rows.values()))), 4),
            "threshold": round(SIGMA_MULT * err, 4),
            "n_moved": len(bad), "moved": dict(list(bad.items())[:8]),
            "rule": f"두 surrogate 다 |Δ| < 오차 × {SIGMA_MULT:g}, k 네 칸 전부",
            "verdict": ("성립" if ok else
                        "불성립 — 열린 항목이 옳았다. 상위 스케일이 장기 구조를 잰다")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§10-j 상위 스케일 hub 진단")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="hub_scale.json")
    args = ap.parse_args()

    print("§10-j — 상위 스케일 hub 진단. 선언은 HANDOFF §24 (+수정)\n")
    print("⚠ 기전을 먼저 적었다 — k-occurrence는 **구름의 기하**를 재고 순서를 안 잰다")
    print("⚠ 기전이 위험을 진다 — 위상 무작위화는 **움직여야** 한다 (CD)")
    print(f"⚠ 판정은 **beat만** · k는 스윕 {list(K_SWEEP)}이고 **네 칸 전부**여야 한다\n")

    doc = {}
    for p in mr.target_paths(None):
        r = run_track(p, args.device)
        doc[p.stem] = r
        line = " · ".join(f"{sc} {v['n_units']}u" for sc, v in r.items())
        print(f"▸ {p.stem[:30]:32}{line}")

    cc = score_cc(doc)
    print(f"\n━━ CC (천장·관문) → **{cc.get('verdict', cc.get('undecidable'))}**")
    if "max_sd" in cc:
        print(f"   시드 {N_SEED}회 표준편차 최대 {cc['max_sd']:.4f} "
              f"· 중앙 {cc['median_sd']:.4f} (문턱 {ERR_MAX}) · 셀 {cc['n_cells']}개")
        print(f"   최악 {cc['worst']}")

    res = {"declared": "HANDOFF §24 (+수정)", "k_sweep": list(K_SWEEP),
           "judge_scales": list(JUDGE_SCALES), "n_seed": N_SEED,
           "conditions": list(CONDITIONS), "track": doc, "CC": cc}

    if not cc.get("verdict", "").startswith("성립"):
        res["CD"] = res["CE"] = {"undecidable": "CC 불성립"}
        (OUT / args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                default=float), encoding="utf-8")
        print("\nCC가 죽었다 — CD·CE 판정 불가")
        print(f"\n→ out/{args.json}")
        return

    err = max(cc["median_sd"], 1e-4)
    cd = score_cd(doc, err)
    print(f"\n━━ CD (계기 감도) → **{cd.get('verdict', cd.get('undecidable'))}**")
    if "min_abs_delta" in cd:
        print(f"   위상 무작위화 |Δ| 최소 {cd['min_abs_delta']:.4f} "
              f"(문턱 {cd['threshold']:.4f})")

    ce = score_ce(doc, err) if cd.get("verdict", "").startswith("성립") else \
        {"undecidable": "CD 불성립 [L-30]"}
    print(f"\n━━ CE (본) → **{ce.get('verdict', ce.get('undecidable'))}**")
    if "max_abs_delta" in ce:
        print(f"   순서 파괴 |Δ| 최대 {ce['max_abs_delta']:.4f} "
              f"· 중앙 {ce['median_abs_delta']:.4f} (문턱 {ce['threshold']:.4f})")
        print(f"   문턱을 넘은 셀 {ce['n_moved']} / {ce['n_cells']}")

    print("\n━━ CF (보고만) — 판정에서 뺀 스케일")
    for tr, per in doc.items():
        for sc in REPORT_SCALES[1:]:
            if sc not in per:
                continue
            k0 = per[sc]["by_k"].get("3") or {}
            if "original" in k0:
                print(f"   {tr[:22]:24} {sc:5} {per[sc]['n_units']:3}u "
                      + " ".join(f"{c[:5]} {k0[c]['mean']:.3f}"
                                 for c in CONDITIONS if c in k0))
            else:
                print(f"   {tr[:22]:24} {sc:5} {per[sc]['n_units']:3}u "
                      f"— **표본이 아니다** (자격 질의 0)")
    print("   ⚠ **판정에 안 쓴다**")

    res.update({"CD": cd, "CE": ce})
    (OUT / args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
