"""§8-d — `bandratio:2000` 기전 검사. **선언은 커밋 `fb24cc6`에 잠겨 있다.**

## 기전 (해석 가설)

주석 어휘가 **여성 목소리 · 재즈 · 마림바 · 브라스 · 덥스텝 · 실로폰**이고 전부
**2–8 kHz에 식별 단서**를 갖는다. 그리고 주석 사건의 형태가 *"무엇이 들어왔다/
빠졌다"*다. **새 음원이 들어오면 대역 점유가 바뀌고 대역 안의 뾰족함은 덜 바뀐다.**

    bandratio:2000 = 2–8 kHz 크기 합 / 전대역 합    그 대역이 차지하는 **몫**
    crest:2000     = 2–8 kHz의 max / mean           그 대역 안의 **뾰족함**

## 사전 등록 예측 — 계기 → 본 → 대조

    AE (계기)  음색 어휘 사건에서 계단이 나머지보다 크다 — 라벨 순열 단측 p < 0.05
               불성립이면 AG·AF **판정 불가**
    AG (본)    그 분리가 **2–8 kHz에서 최대**다. 다른 대역이 더 크면 **기전이 틀렸다**
    AF (대조)  `crest:2000`은 못 가른다 — **검정력을 먼저 낸다** ([L-30])

**AG가 본이다.** 기전이 대역을 특정했으므로, "스펙트럼 특징이 사건에 반응한다"가
전부라면 모든 대역이 비슷하게 가른다. AE는 필요조건이고 **구조적으로 유리하다** —
기전이 그 관측을 설명하려고 만들어졌기 때문이다.

## 어휘를 새로 만들지 않는다

`predictor_score.SYNTH_WORDS`는 §4 조사용으로 **결과를 보기 전에 고정**된 목록이다.
지금 "2–8 kHz 목록"을 만들면 그게 자유 파라미터다. ⚠ **그래서 목록과 기전이
정확히 일치하지 않는다** — `피아노`·`바이올린`·`스트링`은 2–8 kHz 특정이 아니다.

용법:

    python src/band_mechanism.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod          # noqa: E402
import multirate as mr                # noqa: E402
import predictor_score as ps          # noqa: E402
import transient_intrinsic as ti      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

STEP_S = ti.STEP_S          # 1.5 s — §8-c와 같은 정의
N_PERM = 2000               # 라벨 순열
N_RANDOM = 400              # 검정력 검사용 무작위 시각
MIN_PER_GROUP = 3           # 한쪽이 3건 미만인 트랙은 제외 (선언)
SEED = 20260801

MAIN = "bandratio:2000"
BANDS = ["bandratio:2000", "bandratio:500", "bandratio:120", "lowratio", "highratio"]
CONTROL = "crest:2000"
EXTRA = ["crest:500", "crest:8000", "centroid", "flatness", "hpss:perc", "superflux"]


def step_at(z: np.ndarray, times: np.ndarray, t: float) -> float | None:
    """`|중앙(뒤 1.5 s) − 중앙(앞 1.5 s)|`. §8-c `annotation_step`과 같은 정의."""
    a = (times >= t - STEP_S) & (times < t)
    b = (times >= t) & (times < t + STEP_S)
    if a.sum() < 5 or b.sum() < 5:
        return None
    return abs(float(np.median(z[b]) - np.median(z[a])))


def signed_step_at(z, times, t: float) -> float | None:
    """**부호 있는** 계단. `|·|`를 씌우지 않는다 — §8-f 예측 AK가 방향을 묻는다."""
    a = (times >= t - STEP_S) & (times < t)
    b = (times >= t) & (times < t + STEP_S)
    if a.sum() < 5 or b.sum() < 5:
        return None
    return float(np.median(z[b]) - np.median(z[a]))


def score_ak(tracks: dict, dim: str) -> dict:
    """§8-f 예측 AK — **기전 감사.** 음색 사건에서 부호가 상승 우세인가.

    §8-e의 기전은 *"2–8 kHz 음원이 들어온다"*인데 `bandratio`는 **몫**이라
    **다른 대역이 빠져도 오른다.** 부호를 안 보면 그 위협이 안 걸린다 —
    **방금 채점한 결과에 대한 감사다.**

    부호 검정(우연 0.5). 이항 단측.
    """
    from scipy.stats import binomtest

    up, tot, per = 0, 0, {}
    for tr, d in tracks.items():
        z, tm = d["z"][dim], d["times"]
        s = [signed_step_at(z, tm, t)
             for t, syn in zip(d["events"], d["is_synth"]) if syn]
        s = [v for v in s if v is not None]
        if not s:
            continue
        per[tr] = {"n": len(s), "n_up": int(sum(v > 0 for v in s)),
                   "median_signed": round(float(np.median(s)), 4)}
        up += per[tr]["n_up"]
        tot += len(s)
    if tot < 5:
        return {"undecidable": "부호가 정의되는 음색 사건이 5건 미만이다 [D-19]"}
    p = float(binomtest(up, tot, 0.5, alternative="greater").pvalue)
    return {"per_track": per, "n": tot, "n_up": up,
            "frac_up": round(up / tot, 3), "binom_p": round(p, 4),
            "rule": "음색 사건에서 상승 우세 — 부호 검정 우연 0.5, 단측",
            "verdict": ("성립" if p < 0.05 else
                        "불성립 — **§8-e의 기전 진술이 위태롭다.** 판정(AE·AG·AF)은 "
                        "그대로 두고 기전 진술만 철회한다 [D-24]")}


def collect(tracks: dict, dim: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """전 트랙의 (계단, 음색 딱지, 트랙 id). **순열은 트랙 안에서만 섞는다.**"""
    s, m, g = [], [], []
    for gi, (_, d) in enumerate(tracks.items()):
        z, tm = d["z"][dim], d["times"]
        for ev, syn in zip(d["events"], d["is_synth"]):
            v = step_at(z, tm, ev)
            if v is None:
                continue
            s.append(v)
            m.append(syn)
            g.append(gi)
    return np.asarray(s), np.asarray(m, dtype=bool), np.asarray(g)


def sep_test(s: np.ndarray, m: np.ndarray, g: np.ndarray, rng) -> dict:
    """음색 사건 − 나머지 사건의 계단 중앙 차. **층화 라벨 순열**이 바닥이다.

    트랙 안에서만 딱지를 섞는다 — 트랙끼리 섞으면 트랙 간 차이가 통계량에
    들어와 "분리"가 아니라 "어느 트랙이 사건이 많은가"를 재게 된다.
    """
    ok = np.array([(m[g == k].sum() >= MIN_PER_GROUP
                    and (~m[g == k]).sum() >= MIN_PER_GROUP) for k in np.unique(g)])
    keep = np.isin(g, np.unique(g)[ok])
    s, m, g = s[keep], m[keep], g[keep]
    if not len(s) or m.sum() < MIN_PER_GROUP or (~m).sum() < MIN_PER_GROUP:
        return {"undecidable": ("한쪽 집단이 3건 미만이다 — 분리를 잴 수 없다 "
                               "[D-19]"), "n_tracks_kept": int(ok.sum())}
    obs = float(np.median(s[m]) - np.median(s[~m]))
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        mm = m.copy()
        for k in np.unique(g):
            sel = g == k
            mm[sel] = rng.permutation(m[sel])
        null[i] = np.median(s[mm]) - np.median(s[~mm])
    p = float((null >= obs).mean())
    return {"n": int(len(s)), "n_synth": int(m.sum()), "n_other": int((~m).sum()),
            "n_tracks_kept": int(ok.sum()),
            "median_synth": round(float(np.median(s[m])), 4),
            "median_other": round(float(np.median(s[~m])), 4),
            "separation": round(obs, 4), "null_p95": round(float(np.percentile(null, 95)), 4),
            "p": round(p, 4), "significant": bool(p < 0.05)}


def power_test(tracks: dict, dim: str, rng) -> dict:
    """**검정력 — 이 좌표가 사건 결합 자체를 보이는가.**

    안 보이면 "가르지 못했다"를 증거로 쓸 수 없다 ([D-19] [L-30]). AF가 자동으로
    성립하는 것을 막는 장치다.
    """
    obs, nul = [], []
    for _, d in tracks.items():
        z, tm = d["z"][dim], d["times"]
        obs += [v for v in (step_at(z, tm, t) for t in d["events"]) if v is not None]
        lo, hi = float(tm[0]) + STEP_S, float(tm[-1]) - STEP_S
        nul += [v for v in (step_at(z, tm, float(t))
                            for t in rng.uniform(lo, hi, N_RANDOM)) if v is not None]
    if len(obs) < MIN_PER_GROUP or len(nul) < 50:
        return {"undecidable": "표본이 모자라다"}
    o, n = np.asarray(obs), np.asarray(nul)
    stat = float(np.median(o) - np.median(n))
    both = np.concatenate([o, n])
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        p_ = rng.permutation(both)
        null[i] = np.median(p_[:len(o)]) - np.median(p_[len(o):])
    p = float((null >= stat).mean())
    return {"n_events": len(o), "n_random": len(n),
            "median_event": round(float(np.median(o)), 4),
            "median_random": round(float(np.median(n)), 4),
            "excess": round(stat, 4), "p": round(p, 4),
            "has_power": bool(p < 0.05)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§8-d bandratio 기전 검사")
    ap.add_argument("--json", default="band_mechanism.json")
    args = ap.parse_args()

    print("§8-d — `bandratio:2000` 기전 검사. 선언은 커밋 fb24cc6에 잠겨 있다\n")
    print("⚠ 기전은 **해석 가설**이다 ([D-24]). 성립해도 '사람이 2–8 kHz를")
    print("   듣는다'가 아니라 '이 코퍼스의 주석 사건이 2–8 kHz 점유 변화와")
    print("   함께 온다'까지다")
    print("⚠ 어휘는 `SYNTH_WORDS`(결과 보기 전 고정) 그대로다. **목록과 기전이")
    print("   정확히 일치하지 않는다** — 피아노·바이올린·스트링은 2–8 kHz 특정이 아니다\n")

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    rng = np.random.default_rng(SEED)
    dims = list(dict.fromkeys(BANDS + [CONTROL] + EXTRA))

    tracks: dict = {}
    for p in mr.target_paths(None):
        a = reg.get(p.name)
        if a is None:
            continue
        F = mr.load_features(p)
        names = list(F.names)
        ev = [e.t for e in a.events]
        syn = [any(w in (e.kind + " " + e.note) for w in ps.SYNTH_WORDS)
               for e in a.events]
        tracks[p.stem] = {
            "times": np.asarray(F.times, dtype=float), "events": ev, "is_synth": syn,
            "z": {d: ti._z(np.asarray(F.X[:, names.index(d)], dtype=np.float64))
                  for d in dims if d in names}}
        print(f"▸ {p.stem[:34]:36}사건 {len(ev):3d}건 · 음색 어휘 {sum(syn):3d}건 · "
              f"나머지 {len(ev)-sum(syn):3d}건")

    doc: dict = {"declared_commit": "fb24cc6", "step_s": STEP_S,
                 "vocabulary": ps.SYNTH_WORDS, "n_perm": N_PERM,
                 "vocabulary_note": ("§4 조사용으로 결과 전에 고정된 목록. "
                                     "**기전과 정확히 일치하지 않는다** — "
                                     "피아노·바이올린·스트링은 2–8 kHz 특정이 아니다"),
                 "separation": {}, "power": {}}

    print(f"\n━━ 분리 검정 — 음색 어휘 사건 vs 나머지 (층화 라벨 순열 {N_PERM}회)")
    print(f"   {'차원':16}{'음색 중앙':>10}{'나머지':>9}{'분리':>9}{'null p95':>10}{'p':>8}")
    for d in dims:
        r = sep_test(*collect(tracks, d), rng)
        doc["separation"][d] = r
        if "undecidable" in r:
            print(f"   {d:16}{r['undecidable']}")
            continue
        mark = "  ◀ 본" if d == MAIN else ("  ◀ 대조" if d == CONTROL else "")
        print(f"   {d:16}{r['median_synth']:10.3f}{r['median_other']:9.3f}"
              f"{r['separation']:+9.3f}{r['null_p95']:+10.3f}{r['p']:8.4f}{mark}")

    print(f"\n━━ 검정력 — 그 좌표가 **사건 결합 자체**를 보이는가 ([D-19] [L-30])")
    for d in dims:
        r = power_test(tracks, d, rng)
        doc["power"][d] = r
        if "undecidable" in r:
            continue
        print(f"   {d:16}사건 {r['median_event']:.3f} vs 무작위 {r['median_random']:.3f}"
              f"  초과 {r['excess']:+.3f}  p={r['p']:.4f}  "
              f"{'검정력 있음' if r['has_power'] else '**검정력 없음**'}")

    # ── 채점. AE 불성립이면 AG·AF는 판정 불가
    S, P = doc["separation"], doc["power"]
    ae_ok = bool(S.get(MAIN, {}).get("significant"))
    doc["AE"] = {"dim": MAIN, "p": S.get(MAIN, {}).get("p"),
                 "rule": "음색 어휘 사건에서 계단이 크다 — 층화 라벨 순열 단측 p<0.05",
                 "verdict": "성립" if ae_ok else "불성립"}
    print(f"\n━━ AE (계기) — {MAIN} 분리 p={doc['AE']['p']} → **{doc['AE']['verdict']}**")

    if not ae_ok:
        doc["AG"] = doc["AF"] = {"verdict": "판정 불가 — AE가 불성립이다 [D-19]"}
    else:
        seps = {b: S[b]["separation"] for b in BANDS if "separation" in S.get(b, {})}
        best = max(seps, key=seps.get) if seps else None
        doc["AG"] = {"separations": seps, "argmax": best,
                     "rule": "분리가 2–8 kHz에서 최대. 다른 대역이 더 크면 기전이 틀렸다",
                     "verdict": ("성립" if best == MAIN else
                                 f"불성립 — {best}가 더 크다. **기전 진술이 틀렸다**")}
        print(f"━━ AG (본) — 대역별 분리 "
              + " · ".join(f"{b.split(':')[-1]}:{v:+.3f}" for b, v in seps.items()))
        print(f"   최대 = {best} → **{doc['AG']['verdict']}**")

        pw = P.get(CONTROL, {})
        if not pw.get("has_power"):
            doc["AF"] = {"verdict": ("판정 불가 — `crest:2000`이 사건 결합 자체를 "
                                     "못 보인다. '못 갈랐다'를 증거로 쓸 수 없다 "
                                     "[D-19] [L-30]"), "power": pw}
        else:
            cs = S.get(CONTROL, {})
            doc["AF"] = {"p": cs.get("p"), "power": pw,
                         "rule": "crest:2000은 못 가른다 (p ≥ 0.05)",
                         "verdict": ("성립 — 이중 해리" if not cs.get("significant")
                                     else "불성립 — 뾰족함도 가른다. 기전이 틀렸다")}
        print(f"━━ AF (대조) — **{doc['AF']['verdict']}**")

    # ── §8-f 예측 AK — 기전 감사. **방금 채점한 결과에 대한 감사다**
    doc["AK"] = score_ak(tracks, MAIN)
    ak = doc["AK"]
    print(f"\n━━ AK (기전 감사) — 음색 사건에서 {MAIN}의 **부호**")
    if "undecidable" in ak:
        print(f"   {ak['undecidable']}")
    else:
        for tr, r in ak["per_track"].items():
            print(f"   {tr[:30]:32}상승 {r['n_up']:2d}/{r['n']:2d} · "
                  f"부호 중앙 {r['median_signed']:+.3f}")
        print(f"   합계 {ak['n_up']}/{ak['n']} ({ak['frac_up']:.0%}) · "
              f"p={ak['binom_p']:.4f} → **{ak['verdict']}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}")


if __name__ == "__main__":
    main()
