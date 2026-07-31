"""(c) V1 — 의존성 테스트. `Slice01.md` §6-V1, 선언은 HANDOFF §5-a.

시스템이 *"`T`의 읽기는 `A`에 의존한다"*고 말한다. `A`를 교란하고 `T`의 읽기가
바뀌는지 본다 — 그리고 **다른 자리를 같은 크기로 교란했을 때는 안 바뀌는지**를
같이 본다.

## ⚠ 이 검사가 보일 수 있는 것과 없는 것 ([D-19] [D-24])

§6-V1이 스스로 적었다: *"인용한 자리를 교란하면 판독이 바뀐다"는 **구성상 거의
자동으로 참**이다.* 그래서 대상을 `A → T` 의존성으로 바꿨다.

**그런데 그것도 부분적으로 기계적이다.** `w_τ(T)`는 특징에서 계산되므로 `A`를
교란하면 `A`에 걸린 질량이 **정의상** 움직인다. 게다가 `A`를 **질량 최대
위치로 고르므로** 기계적으로 유리하다.

| 보일 수 있는 것 | 못 보이는 것 |
|---|---|
| **회계가 실재한다** — 판독이 특정 오디오 구간에 실제로 추적된다 | "음악이 그렇게 작동한다" |
| 그 추적이 **위치 특이적**이고 **교란 크기로 설명되지 않는다** | `A`가 `C`보다 중요하다 (질량으로 골랐으므로 순환) |
| 운세 생성기가 통과 못 한다 | |

**산출물은 발견이 아니라 시연이다.**

## 교란 넷 — [M-32]가 요구하는 통제 둘을 포함한다

| 이름 | 창 | 대역 | 역할 |
|---|---|---|---|
| `A` | `w_τ(T)`의 최빈 후보 단위 | 30–120 Hz | 주장된 의존 |
| `C` | 질량 **최소** 자격 단위 | 30–120 Hz | **특이성** — 안 바뀌어야 한다 |
| `pos_ctrl` | ΔLUFS가 `A`와 가장 가까운 **다른** 단위 | 30–120 Hz | 위치 매칭 |
| `band_ctrl` | `A` (같은 창) | ΔLUFS를 맞춘 **다른 대역** | 대역 매칭 |

## 구현 사양은 [M-31] 그대로

**8193-tap 선형위상 FIR · 해당 창에만 · 10 ms 크로스페이드 · 전곡 적용 금지.**
전곡에 걸면 지정 렌즈([R-07])의 좌표를 직접 움직여 국소 검사가 묻힌다.

**ΔLUFS는 창 안에서 잰다.** 1마디를 지워도 전곡 integrated는 거의 안 움직이므로
전곡으로 재면 통제가 성립하지 않는다. 창이 짧아 게이팅이 걸리면 **K-가중 RMS**로
떨어뜨리고 그 사실을 산출물에 적는다.

## 산문 규율 ([M-31] [D-23] [D-24])

- **"킥을 제거했다"가 아니라 "30–120 Hz를 제거했다"** — 타점 에너지의 26~30%가
  살아남는다
- **"`L_spectral`(대역비 5종)이 움직였다"** — 렌즈 이름을 대상의 속성으로 쓰지
  않는다
- `causal:false` · `noncausal_span_s`를 산출물에 전파 ([M-27])

사용:
  python src/v1_dependency.py                 # 대상 4곡
  python src/v1_dependency.py --track 03
  python src/v1_dependency.py --no-clips
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import annotation as ann_mod     # noqa: E402
import features as feat_mod      # noqa: E402
import lens_diagnosis as ld      # noqa: E402
import lens_validation as lv     # noqa: E402
import multirate as mr           # noqa: E402
import predictor as pred         # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CACHE = OUT / "v1_cache"
CLIPS = OUT / "clips"
SR = feat_mod.SR

# 전부 HANDOFF §5-a에 결과 이전 고정 ([D-21])
SCALE = "bar"
LENS = "L_spectral"
BAND = (30.0, 120.0)          # [M-31]. 킥 타점 에너지의 69.6~73.7%
CROSSFADE_S = 0.010           # [M-31]
BAND_CTRL_CENTER = 6325.0     # 대역 매칭 통제의 중심. §4-i와 같은 값
CLIP_S = 8.0                  # `Slice01.md` §5-5


# ─────────────────────────────────────────────────────────── 교란

def window_bandstop(L, R, t0: float, t1: float, lo: float, hi: float):
    """창 `[t0, t1)`에만 대역을 지운다. **전곡에 걸지 않는다** ([M-31]).

    전곡을 필터링한 뒤 창 안쪽만 갈아 끼우고 경계에 10 ms 크로스페이드를 건다.
    선형위상 FIR이라 시간축이 정확히 보존되므로 갈아 끼워도 밀림이 없다.
    """
    h = lv._fir_bandstop(lo, hi)
    out = []
    a, b = int(round(t0 * SR)), int(round(t1 * SR))
    f = int(round(CROSSFADE_S * SR))
    for x in (L, R):
        y = x.copy()
        filt = lv._apply(h, x)
        a2, b2 = max(0, a - f), min(len(x), b + f)
        seg = np.ones(b2 - a2, dtype=np.float32)
        seg[:f] = np.linspace(0.0, 1.0, f, dtype=np.float32)
        seg[-f:] = np.linspace(1.0, 0.0, f, dtype=np.float32)
        y[a2:b2] = (1 - seg) * x[a2:b2] + seg * filt[a2:b2]
        out.append(y.astype(np.float32))
    return out[0], out[1]


def window_loudness(L, R, t0: float, t1: float) -> tuple[float, str]:
    """창 안의 라우드니스. **전곡으로 재면 1마디 제거가 안 보인다.**

    게이팅이 걸려 `-inf`가 나오면 K-가중 없는 RMS(dBFS)로 떨어뜨리고 어느
    방식을 썼는지 같이 돌려준다 — 산출물에 적어야 통제의 지위를 읽을 수 있다.
    """
    import pyloudnorm as pyln

    a, b = int(round(t0 * SR)), int(round(t1 * SR))
    seg = np.stack([L[a:b], R[a:b]], axis=1)
    if len(seg) >= int(0.4 * SR):
        try:
            v = pyln.Meter(SR).integrated_loudness(seg)
            if np.isfinite(v):
                return float(v), "lufs"
        except Exception:
            pass
    rms = float(np.sqrt(np.mean(seg ** 2) + 1e-20))
    return 20 * np.log10(rms + 1e-20), "rms_dbfs"


def match_band(L, R, t0: float, t1: float, target: float,
               center: float = BAND_CTRL_CENTER) -> tuple[float, float, float]:
    """`A` 창의 ΔLUFS를 맞추는 **다른 대역**을 이분 탐색으로 찾는다 (§4-i 방식).

    반환 `(lo, hi, ΔLUFS)`. **폭은 통제되지 않는다** — 중심을 고정하고 폭만
    움직이므로 [L-25]의 그 비대칭이 그대로 남는다. 산출물에 폭을 적는다.
    """
    base, _ = window_loudness(L, R, t0, t1)

    def dl(w):
        lo = max(25.0, center / 2 ** (w / 2))
        hi = min(20000.0, center * 2 ** (w / 2))
        yl, yr = window_bandstop(L, R, t0, t1, lo, hi)
        return window_loudness(yl, yr, t0, t1)[0] - base, lo, hi

    lo_w, hi_w = 0.1, 7.0
    d_hi, _, _ = dl(hi_w)
    if d_hi > target:
        d, lo, hi = dl(hi_w)
        return lo, hi, d
    for _ in range(14):
        m = 0.5 * (lo_w + hi_w)
        d, lo, hi = dl(m)
        if abs(d - target) < 0.05:
            return lo, hi, d
        lo_w, hi_w = (m, hi_w) if d > target else (lo_w, m)
    d, lo, hi = dl(0.5 * (lo_w + hi_w))
    return lo, hi, d


# ─────────────────────────────────────────────────────────── 실행

def cache_path(path: Path, tag: str) -> Path:
    stamp = int(Path(feat_mod.__file__).stat().st_mtime)
    return CACHE / f"{path.stem}__{tag}__{stamp}.npz"


def load_cached(dest: Path):
    z = np.load(dest, allow_pickle=False)
    return feat_mod.Features(X=z["X"], names=[str(v) for v in z["names"]],
                             times=z["times"], sr=int(z["sr"]), hop=int(z["hop"]))


def extract_plan(plan_file: Path) -> None:
    """계획서를 읽어 교란본 특징을 캐시에 채운다. **별도 프로세스에서 돈다.**

    torch/CUDA가 올라온 프로세스에서 특징을 뽑으면 호스트 RAM이 겹쳐 터진다 —
    HPSS·centroid를 블록으로 쪼개도 여전히 터졌다(16 GB 기계, 8.65 MiB 할당
    실패까지 갔다). **격리가 유일하게 확실한 수리다.**
    """
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    CACHE.mkdir(parents=True, exist_ok=True)
    for item in plan:
        path = Path(item["path"])
        dest = cache_path(path, item["tag"])
        if dest.exists():
            continue
        L, R = feat_mod.read_raw(path)
        if item["window_s"] is not None:
            L, R = window_bandstop(L, R, *item["window_s"], *item["band_hz"])
        F = feat_mod.extract_from(*feat_mod.lufs_normalize(L, R))
        np.savez_compressed(dest, X=F.X, names=np.asarray(F.names), times=F.times,
                            sr=F.sr, hop=F.hop)
        print(f"   [추출] {path.stem[:24]} · {item['tag']}")


def run_extraction(plan: list[dict]) -> None:
    """추출을 **별도 프로세스**에 맡긴다. 끝나면 메모리가 통째로 회수된다."""
    import subprocess
    import tempfile

    todo = [it for it in plan if not cache_path(Path(it["path"]), it["tag"]).exists()]
    if not todo:
        return
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     encoding="utf-8") as fh:
        json.dump(todo, fh, ensure_ascii=False)
        tmp = fh.name
    print(f"[추출] {len(todo)}건을 별도 프로세스에서 뽑는다 (RAM 격리)")
    subprocess.run([sys.executable, str(Path(__file__).resolve()),
                    "--extract-plan", tmp], check=True)
    Path(tmp).unlink(missing_ok=True)


def topk_run(series, params=None):
    st = pred.setup(series)
    if st is None:
        return None, None, None
    eng = pred.Engine(st, [LENS])
    if params is None:
        params = {LENS: pred.calibrate(eng)["lens"][LENS]}
    r = pred.run(eng, params, keep_topk=True)
    return r, params, st


def row_overlap(ia, wa, ib, wb) -> float:
    """한 질의의 `w_τ` 겹침 — `Σ_τ min(w_A, w_B)`. 상위 k 정규화 후."""
    da, db = {}, {}
    for i, w in zip(ia, wa):
        if i >= 0:
            da[int(i)] = da.get(int(i), 0.0) + float(w)
    for i, w in zip(ib, wb):
        if i >= 0:
            db[int(i)] = db.get(int(i), 0.0) + float(w)
    sa, sb = sum(da.values()) or 1.0, sum(db.values()) or 1.0
    return sum(min(da.get(k, 0.0) / sa, db.get(k, 0.0) / sb)
               for k in set(da) | set(db))


def write_clip(path: Path, L, R, t0: float, gain: float, dest: Path) -> None:
    import soundfile as sf

    a = max(0, int(round(t0 * SR)))
    b = min(len(L), a + int(round(CLIP_S * SR)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), np.stack([L[a:b], R[a:b]], axis=1) * gain, SR)


def _tag(tag: str, win, band) -> str:
    return f"{tag}_{win[0]:.1f}-{win[1]:.1f}_{band[0]:.0f}-{band[1]:.0f}"


def _eligible(t_u: int, u: int, outside_context: bool) -> bool:
    """`A` 후보 자격. `outside_context`면 **질의 자신의 컨텍스트를 뺀다.**

    `c_T`는 단위 `[T−K+1 … T]`다. `A`가 그 안에 있으면 `A`를 교란할 때
    **질의도 같이 움직여** 의존성 검사가 성립하지 않는다 (§5-b 수정).
    """
    return (t_u - u) >= pred.K_CONTEXT if outside_context else True


def _clips(path: Path, win) -> None:
    L0, R0 = feat_mod.read_raw(path)
    aL, aR = window_bandstop(L0, R0, *win, *BAND)
    g = 1.0 / max(1e-9, max(np.abs(L0).max(), np.abs(aL).max()) * 1.05)
    t0 = max(0.0, win[0] - 1.0)
    write_clip(path, L0, R0, t0, g, CLIPS / f"{path.stem}__A_orig.wav")
    write_clip(path, aL, aR, t0, g, CLIPS / f"{path.stem}__A_perturbed.wav")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="(c) V1 의존성 테스트")
    ap.add_argument("--track")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-clips", action="store_true")
    ap.add_argument("--json", default="v1_dependency.json")
    ap.add_argument("--extract-plan", help="내부용 — 별도 프로세스 추출")
    ap.add_argument("--outside-context", action="store_true",
                    help="§5-b 수정 — A를 질의 컨텍스트 밖에서만 고른다")
    args = ap.parse_args()

    if args.extract_plan:
        extract_plan(Path(args.extract_plan))
        return

    reg, _ = ann_mod.registered(ROOT / "Docs" / "annotations")
    print("⚠ 이 검사는 **시연**이지 발견이 아니다 ([D-24]). 보일 수 있는 것은")
    print("   '회계가 실재하고 위치 특이적이다'까지고, 'A가 C보다 중요하다'는")
    print("   A를 질량 최대로 골랐으므로 순환이다\n")
    print("⚠ causal:false — 격자를 탄 다섯 단계째다. 산출물에 전파된다 ([M-27])\n")
    print(f"고정: 스케일 {SCALE} · 렌즈 {LENS} · 대역 {BAND[0]:.0f}–{BAND[1]:.0f} Hz "
          f"· 봉우리 트랙당 1개  (HANDOFF §5-a, 커밋 cfd18c6)")
    print(f"A 후보 제한: {'컨텍스트 밖만 (§5-b 수정)' if args.outside_context else '없음 (선언 원안)'}\n")

    doc: dict = {"causal": False,
                 "causal_note": "격자를 탄 다섯 단계째. [M-27] [R-09]",
                 "scale": SCALE, "lens": LENS, "band_hz": list(BAND),
                 "outside_context": bool(args.outside_context),
                 "note": ("시연이지 발견이 아니다. A는 질량 최대로 골랐으므로 "
                          "A>C는 순환이다 — 통제 둘이 막는 것은 '교란 크기' 설명이다"),
                 "track": {}}

    tracks = [p for p in mr.target_paths(args.track) if p.name in reg]

    # ── 0단: 원본 특징을 **격리 프로세스**에서 먼저 채운다
    run_extraction([{"path": str(p), "tag": "identity", "window_s": None,
                     "band_hz": list(BAND)} for p in tracks])

    # ── 1단: 계획 — 봉우리·A·C·통제 창을 정한다 (torch를 쓴다)
    plans: dict = {}
    for p in tracks:
        F0 = load_cached(cache_path(p, "identity"))
        s_ = mr.build_track(p, device=args.device, scales=[SCALE],
                            features=F0).get(SCALE)
        if s_ is None:
            continue
        base, params, st = topk_run(s_)
        if base is None:
            continue
        c = base["curves"][LENS]
        pk = pred.peaks(c["B"], base["times"], min_gap_s=max(2.0, 2 * s_.unit_s))
        if not len(pk):
            print(f"▸ {p.name} — B 봉우리가 없다")
            continue
        qi = int(np.argmax(np.where(np.isin(base["times"], pk),
                                    np.nan_to_num(c["B"], nan=-np.inf), -np.inf)))
        idx, w = base["topk"][LENS]["idx"][qi], base["topk"][LENS]["w"][qi]
        good = idx >= 0
        t_u = int(st.queries[qi])
        cand = [(int(u), float(x)) for u, x in zip(idx[good], w[good])
                if _eligible(t_u, int(u), args.outside_context)]
        if not cand:
            print(f"▸ {p.name} — 조건을 만족하는 A 후보가 없다")
            continue
        A_u = max(cand, key=lambda t: t[1])[0]
        elig = [u for u in range(pred.K_CONTEXT - 1, t_u - s_.m_units + 1)
                if _eligible(t_u, u, args.outside_context)]
        seen = {int(u) for u in idx[good]}
        C_u = next((u for u in elig if u not in seen), None)
        if C_u is None or C_u == A_u:
            print(f"▸ {p.name} — C를 못 고른다")
            continue

        L0, R0 = feat_mod.read_raw(p)
        winA = (float(s_.edges[A_u]), float(s_.edges[A_u + 1]))
        aL, aR = window_bandstop(L0, R0, *winA, *BAND)
        base_lu, lu_mode = window_loudness(L0, R0, *winA)
        d_A = window_loudness(aL, aR, *winA)[0] - base_lu
        del aL, aR
        best, best_gap, d_pos = None, 1e9, None
        for u in [x for x in elig if x not in (A_u, C_u)][:: max(1, len(elig) // 20)]:
            t0, t1 = float(s_.edges[u]), float(s_.edges[u + 1])
            yl, yr = window_bandstop(L0, R0, t0, t1, *BAND)
            d = window_loudness(yl, yr, t0, t1)[0] - window_loudness(L0, R0, t0, t1)[0]
            if abs(d - d_A) < best_gap:
                best, best_gap, d_pos = u, abs(d - d_A), d
            del yl, yr
        if best is None:
            print(f"▸ {p.name} — 위치 통제를 못 고른다")
            continue
        bc_lo, bc_hi, d_band = match_band(L0, R0, *winA, d_A)
        del L0, R0

        plans[p] = {
            "series": s_, "base": base, "params": params, "qi": qi,
            "T": float(base["times"][qi]), "B": float(c["B"][qi]),
            "idx": idx, "w": w, "t_u": t_u, "A_u": A_u, "C_u": C_u,
            "lu_mode": lu_mode, "dist_A": t_u - A_u,
            "probe": {
                "A": (winA, BAND, d_A),
                "C": ((float(s_.edges[C_u]), float(s_.edges[C_u + 1])), BAND, None),
                "pos_ctrl": ((float(s_.edges[best]), float(s_.edges[best + 1])),
                             BAND, d_pos),
                "band_ctrl": (winA, (bc_lo, bc_hi), d_band),
            }}

    # ── 2단: 교란본 특징을 **격리 프로세스**에서 뽑는다
    run_extraction([{"path": str(p), "tag": _tag(t, win, band),
                     "window_s": list(win), "band_hz": list(band)}
                    for p, pl in plans.items()
                    for t, (win, band, _) in pl["probe"].items()])

    # ── 3단: 교란본으로 예측기를 돌리고 겹침을 잰다
    for p, pl in plans.items():
        s_, base, params, qi = pl["series"], pl["base"], pl["params"], pl["qi"]
        rows: dict = {}
        for tag, (win, band, dl_) in pl["probe"].items():
            F = load_cached(cache_path(p, _tag(tag, win, band)))
            s2 = mr.build_track(p, device=args.device, scales=[SCALE],
                                features=F).get(SCALE)
            r2, _, _ = topk_run(s2, params)
            ov_T = row_overlap(pl["idx"], pl["w"], r2["topk"][LENS]["idx"][qi],
                               r2["topk"][LENS]["w"][qi])
            n = min(len(base["times"]), len(r2["times"]))
            ov_g = ld.overlap({"topk_idx": base["topk"][LENS]["idx"][:n],
                               "topk_w": base["topk"][LENS]["w"][:n]},
                              {"topk_idx": r2["topk"][LENS]["idx"][:n],
                               "topk_w": r2["topk"][LENS]["w"][:n]},
                              int(s_.m_units))["binned"].get("p50")
            rows[tag] = {"window_s": list(win), "band_hz": list(band),
                         "dlufs_window": dl_, "overlap_at_T": ov_T,
                         "overlap_global_median": ov_g}

        worst = min(rows, key=lambda k: rows[k]["overlap_at_T"])
        bc = pl["probe"]["band_ctrl"][1]
        doc["track"][p.stem] = {
            "T_s": pl["T"], "B_at_T": pl["B"], "n_units": s_.n,
            "A_window_s": list(pl["probe"]["A"][0]),
            "C_window_s": list(pl["probe"]["C"][0]),
            "A_distance_units": pl["dist_A"], "K_context": pred.K_CONTEXT,
            "A_outside_context": bool(pl["dist_A"] >= pred.K_CONTEXT),
            "loudness_mode": pl["lu_mode"], "rows": rows, "worst": worst,
            "A_is_worst": bool(worst == "A"),
            "band_ctrl_width_oct": float(np.log2(bc[1] / bc[0])),
            "noncausal_span_s": s_.noncausal_span_s, "causal": s_.causal}

        print(f"▸ {p.name}   T = {pl['T']:.2f} s (B = {pl['B']:.3f}) · "
              f"A = {pl['probe']['A'][0][0]:.2f} s (거리 {pl['dist_A']}단위, "
              f"K={pred.K_CONTEXT}) · C = {pl['probe']['C'][0][0]:.2f} s")
        print(f"   {'교란':11}{'창(s)':>17}{'대역(Hz)':>17}{'ΔLU(창)':>9}"
              f"{'겹침@T':>9}{'겹침(전역)':>11}")
        for tag, r in rows.items():
            dl_s = f"{r['dlufs_window']:.2f}" if r["dlufs_window"] is not None else "—"
            print(f"   {tag:11}{r['window_s'][0]:7.2f}~{r['window_s'][1]:<9.2f}"
                  f"{r['band_hz'][0]:7.0f}~{r['band_hz'][1]:<9.0f}{dl_s:>9}"
                  f"{r['overlap_at_T']:9.3f}{r['overlap_global_median']:11.3f}")
        print(f"   → 겹침@T 최저: **{worst}**   (대역통제 폭 "
              f"{np.log2(bc[1] / bc[0]):.2f}옥타브 — 통제 안 됨 [L-25])")
        if not args.no_clips:
            _clips(p, pl["probe"]["A"][0])
        print()

    got = list(doc["track"].values())
    k, n = sum(v["A_is_worst"] for v in got), len(got)
    verdict = ("통과 (우연 0.4%)" if n == 4 and k == 4 else
               "약한 지지 — **유의 경계, 통과로 안 쓴다** (5.1%)"
               if n == 4 and k == 3 else "불통과")
    doc["V1"] = {"n_tracks": n, "n_A_worst": k, "verdict": verdict,
                 "rule": "A가 넷 중 겹침@T 최저인 트랙 4/4면 통과. 커밋 cfd18c6에 고정"}
    print(f"━━ V1 — A가 겹침@T 최저인 트랙 {k}/{n} → **{verdict}**")

    OUT.mkdir(exist_ok=True)
    (OUT / args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=1,
                                            default=float), encoding="utf-8")
    print(f"\n→ out/{args.json}" + ("" if args.no_clips else "  ·  out/clips/*.wav"))


if __name__ == "__main__":
    main()
