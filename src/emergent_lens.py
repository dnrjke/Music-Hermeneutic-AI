"""§7-a 슬라이스 2 — 자생 렌즈 MVP. **선언은 커밋 `c0bf3f3`에 잠겨 있다.**

## 사양은 `Slice01.md` §10에 있고 바꾸지 않는다

    제약: 각 렌즈는 자기 메트릭 아래 held-out 예측 log-loss에서 베이스라인을 이긴다
    목표: 자격을 통과한 렌즈들 사이에서 발산 최대화

**⚠ 목적함수 함정** — *"최대 발산 = 최대 노이즈"*. 무상관 랜덤 투영 둘은
어디서나 불일치한다. **자격을 먼저 통과시키는 순서가 필수**이고, §4-e가 그것을
실증했다(`L_rhythm`이 상보성 최고·기여도 0).

## 군집화 입력 — 교란 프로파일이 아니라 `w_τ` 겹침

§6-b의 차원별 교란 프로파일은 **트랙 간 재현이 약하다**(트랙쌍 Spearman 중앙
+0.151 / +0.243 / +0.392, 음수까지). 곡마다 다른 것을 군집화하면 군집이 곡의
산물이 된다.

대신 **단일 차원 렌즈의 `w_τ` 겹침**([M-39])을 쓴다:

    sim(i, j) = overlap( w_τ(차원 i만), w_τ(차원 j만) )

*"이 두 좌표가 같은 과거를 불러오는가"* 가 곧 *"같은 역할인가"* 다. 그리고
**자격 검사(`gain_over_uniform`)와 다른 양이라 순환이 아니다.**

## 이름을 안 붙인다

군집은 `G1`~`G4`다 — [D-26]의 세 갈래 중 "이름을 버린다". 이름 붙이기는 §10대로
**사후에 사람이** 한다. 여기서 만들면 [D-23]이 다시 걸린다.

사용:
  python src/emergent_lens.py
  python src/emergent_lens.py --k 3
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import features as feat_mod   # noqa: E402
import lens_diagnosis as ld   # noqa: E402
import multirate as mr        # noqa: E402
import predictor as pred      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
SCALE = "frame"
K_DECLARED = 4          # 손 렌즈와 같은 수 — 비교 가능성이 목적이다
K_SWEEP = (2, 3, 4, 5)  # [M-28] 흔들어 보고만 한다
N_RANDOM = 200          # 무작위 분할 바닥 ([D-18])
SEED = 20260731


def _free():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                   # noqa: BLE001
        pass


def _run(s, dims: list[int], keep_topk: bool):
    """임의의 차원 집합을 렌즈로 삼아 보정 + 실행.

    **`features.LENSES`를 안 건드린다** — `pred.Engine(dims=...)`로 인덱스를
    직접 넘긴다. 정본 렌즈 집합에 임시 항목을 넣으면 [D-13]에 걸린다.
    """
    tag = "__tmp"
    st = pred.setup(s)
    if st is None:
        return None
    eng = pred.Engine(st, [tag], dims={tag: np.asarray(dims, dtype=int)})
    cal = pred.calibrate(eng)
    gain = float(cal["baseline_uniform"] - cal["lens"][tag]["logloss_cal"])
    out = {"gain": gain}
    if keep_topk:
        r = pred.run(eng, {tag: cal["lens"][tag]}, keep_topk=True)
        out["topk_idx"] = r["topk"][tag]["idx"]
        out["topk_w"] = r["topk"][tag]["w"]
        del r
    del eng, cal
    _free()
    return out


def single_dim_topk(s, d: int) -> dict | None:
    """차원 `d` **하나만** 보는 렌즈의 상위 k와 단독 이득."""
    return _run(s, [d], True)


def group_gain(s, dims: list[int]) -> float:
    """차원 집합 하나를 렌즈로 삼았을 때 **균일 가중 혼합 대비 이득** ([M-33])."""
    r = _run(s, list(dims), False)
    return float("nan") if r is None else r["gain"]


def overlap_matrix(s) -> tuple[np.ndarray, np.ndarray]:
    """(20×20) 단일 차원 `w_τ` 겹침 + 차원별 단독 이득."""
    D = s.X.shape[1]
    tk, gain = [], np.full(D, np.nan)
    for d in range(D):
        r = single_dim_topk(s, d)
        tk.append(r)
        if r is not None:
            gain[d] = r["gain"]
    M = np.full((D, D), np.nan)
    for i in range(D):
        if tk[i] is None:
            continue
        M[i, i] = 1.0
        for j in range(i + 1, D):
            if tk[j] is None:
                continue
            n = min(len(tk[i]["topk_idx"]), len(tk[j]["topk_idx"]))
            ov = ld.overlap({"topk_idx": tk[i]["topk_idx"][:n],
                             "topk_w": tk[i]["topk_w"][:n]},
                            {"topk_idx": tk[j]["topk_idx"][:n],
                             "topk_w": tk[j]["topk_w"][:n]}, int(s.m_units))
            M[i, j] = M[j, i] = float(ov["binned"]["p50"])
    return M, gain


def cluster(M: np.ndarray, k: int) -> np.ndarray:
    """`1 − 겹침` 위의 평균 연결 병합. 라벨은 `0..k-1`."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    D = 1.0 - np.nan_to_num(M, nan=0.0)
    np.fill_diagonal(D, 0.0)
    D = 0.5 * (D + D.T)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, k, criterion="maxclust") - 1


def random_floor(s, sizes: list[int], n: int, rng) -> np.ndarray:
    """**같은 크기의 무작위 분할** `n`개의 gain 합. 관측 전에 낸다 ([D-18])."""
    D = s.X.shape[1]
    out = []
    for _ in range(n):
        p = rng.permutation(D)
        tot, a = 0.0, 0
        for sz in sizes:
            g = group_gain(s, sorted(p[a: a + sz].tolist()))
            a += sz
            tot += 0.0 if not np.isfinite(g) else g
        out.append(tot)
    return np.asarray(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§7-a 자생 렌즈 MVP")
    ap.add_argument("--k", type=int, default=K_DECLARED)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-random", type=int, default=N_RANDOM)
    ap.add_argument("--json", default="emergent_lens.json")
    args = ap.parse_args()

    print("§7-a 슬라이스 2 자생 렌즈 MVP — 선언은 커밋 c0bf3f3에 잠겨 있다\n")
    print("⚠ causal:false — 겹침은 `m`(최소 지연)에 의존하고 `m`은 격자에서 온다 ([M-27])")
    print("⚠ 20차원 × 4곡은 §10이 상정한 200곡이 아니다 — **방법 시연이지**")
    print("   **자생 렌즈의 확정이 아니다**")
    print("⚠ 군집에 이름을 안 붙인다. `G1`~`G4`다 ([D-26] — 이름을 버린다)\n")

    from scipy.stats import spearmanr

    doc: dict = {"declared_commit": "c0bf3f3", "scale": SCALE, "k": args.k,
                 "causal": False, "track": {}}
    mats, names = {}, None
    for p in mr.target_paths(None):
        s = mr.build_track(p, device=args.device, scales=[SCALE]).get(SCALE)
        if s is None:
            continue
        names = list(s.names)
        M, g = overlap_matrix(s)
        mats[p.stem] = M
        doc["track"][p.stem] = {"solo_gain": g.tolist(), "n_units": int(s.n)}
        print(f"▸ {p.name[:34]:36}겹침 행렬 완료 · 단독 이득 중앙 "
              f"{np.nanmedian(g):+.4f}")
    doc["feature_names"] = names

    # ── 예측 V (계기) — 겹침 행렬이 트랙 간 재현되는가
    keys = list(mats)
    iu = np.triu_indices(len(names), 1)
    vec = {k: np.nan_to_num(mats[k][iu], nan=0.0) for k in keys}
    obs = [float(spearmanr(vec[a], vec[b]).statistic)
           for i, a in enumerate(keys) for b in keys[i + 1:]]
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(2000):
        sh = {k: rng.permutation(vec[k]) for k in keys}
        null.append(float(np.median(
            [spearmanr(sh[a], sh[b]).statistic
             for i, a in enumerate(keys) for b in keys[i + 1:]])))
    null = np.asarray(null)
    p95 = float(np.percentile(null, 95))
    V = {"pairwise_spearman": obs, "median": float(np.median(obs)),
         "null_p95": p95, "p": float((null >= np.median(obs)).mean()),
         "rule": "트랙쌍 행렬 상관 중앙이 순열 null p95 초과. 임계를 안 고른다",
         "verdict": "성립" if np.median(obs) > p95 else "불성립"}
    doc["V"] = V
    print(f"\n━━ 예측 V (계기) — 겹침 행렬이 트랙 간 재현되는가")
    print(f"   트랙쌍 Spearman {' '.join(f'{x:+.3f}' for x in obs)}")
    print(f"   중앙 {V['median']:+.3f} vs 순열 null p95 {p95:+.3f} (p={V['p']:.4f})"
          f" → **{V['verdict']}**\n")
    if V["verdict"] != "성립":
        doc["W"] = doc["X"] = {"verdict": "판정 불가 — V가 불성립이다 [D-19]"}
        OUT.mkdir(exist_ok=True)
        (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                                default=float), encoding="utf-8")
        print(f"→ out/{args.json}")
        return

    # ── 군집화 (트랙 평균 행렬)
    Mbar = np.nanmean(np.stack([mats[k] for k in keys]), axis=0)
    lab = cluster(Mbar, args.k)
    groups = [sorted(np.flatnonzero(lab == c).tolist()) for c in range(args.k)]
    doc["groups"] = {f"G{c+1}": [names[i] for i in g] for c, g in enumerate(groups)}
    print("━━ 자생 군집 (이름 없음)")
    for c, g in enumerate(groups):
        print(f"   G{c+1} ({len(g)}차원)  {', '.join(names[i] for i in g)}")

    # ── Y — ARI(자료 군집, 손 렌즈). **보고만 한다. 판정에 안 쓴다**
    hand = ["L_rhythm", "L_timbre", "L_spectral", "L_space"]
    hand_lab = np.full(len(names), -1, dtype=int)
    for c, h in enumerate(hand):
        hand_lab[pred.lens_index(list(names), h)] = c
    from sklearn.metrics import adjusted_rand_score
    doc["Y"] = {"ari": float(adjusted_rand_score(hand_lab, lab)),
                "hand_sizes": [int((hand_lab == c).sum()) for c in range(len(hand))],
                "emergent_sizes": [len(g) for g in groups],
                "note": "보고만 한다 — 판정에 안 쓴다"}
    print(f"\n━━ Y (보고만) — ARI(자생, 손) = {doc['Y']['ari']:+.4f}")

    # ── `k` 스윕 — [M-28] 패턴. **흔들어 보고만 하고 고르지 않는다**
    doc["k_sweep"] = {}
    for kk in K_SWEEP:
        lk = cluster(Mbar, kk)
        doc["k_sweep"][str(kk)] = {
            f"G{c+1}": [names[i] for i in np.flatnonzero(lk == c)] for c in range(kk)}
    doc["k_sweep_note"] = "흔들어 보고만 한다 — 선언값 k=4를 안 바꾼다"
    print(f"━━ k 스윕 (보고만) — 군집 크기 " + " · ".join(
        f"k={kk}: {[len(v) for v in doc['k_sweep'][str(kk)].values()]}" for kk in K_SWEEP))

    # ── W·X — 자격과 바닥
    per_track = {}
    for p in mr.target_paths(None):
        s = mr.build_track(p, device=args.device, scales=[SCALE]).get(SCALE)
        eg = [group_gain(s, g) for g in groups]
        hg = [group_gain(s, pred.lens_index(list(s.names), h).tolist()) for h in hand]
        fl = random_floor(s, [len(g) for g in groups], args.n_random,
                          np.random.default_rng(SEED))
        per_track[p.stem] = {
            "emergent_gain": eg, "emergent_sum": float(np.nansum(eg)),
            "hand_gain": hg, "hand_sum": float(np.nansum(hg)),
            "random_p95": float(np.percentile(fl, 95)),
            "random_median": float(np.median(fl))}
        r = per_track[p.stem]
        print(f"\n▸ {p.name[:30]:32}자생 {r['emergent_sum']:+.4f} · "
              f"손 {r['hand_sum']:+.4f} · 무작위 p95 {r['random_p95']:+.4f}")
    doc["per_track"] = per_track

    e = np.array([v["emergent_sum"] for v in per_track.values()])
    h = np.array([v["hand_sum"] for v in per_track.values()])
    q = np.array([v["random_p95"] for v in per_track.values()])
    doc["W"] = {"n_beat_random": int((e > q).sum()), "n": len(e),
                "rule": "자료 군집 gain 합이 같은 크기 무작위 분할 p95 초과, 4/4",
                "verdict": "성립" if (e > q).all() else "불성립"}
    doc["X"] = {"n_emergent_beats_hand": int((e > h).sum()), "n": len(e),
                "emergent_mean": float(e.mean()), "hand_mean": float(h.mean()),
                "note": "손이 이겨도 정보다 — 손 묶음이 이 코퍼스에서 정당했다는 뜻",
                "verdict": ("자생 우세" if (e > h).all() else
                            "손 우세" if (e < h).all() else "갈린다")}
    print(f"\n━━ 예측 W — 자생 군집이 무작위 분할 바닥을 넘는가")
    print(f"   {doc['W']['n_beat_random']}/{doc['W']['n']} → **{doc['W']['verdict']}**")
    print(f"━━ 예측 X — 자생 vs 손 (손이 이겨도 정보다)")
    print(f"   자생 평균 {e.mean():+.4f} · 손 평균 {h.mean():+.4f} · "
          f"자생 승 {doc['X']['n_emergent_beats_hand']}/{len(e)}"
          f" → **{doc['X']['verdict']}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
