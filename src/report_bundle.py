"""§6-e MVP-B — (d)-lite 숫자 묶음 조립. **선언은 커밋 `ccb0ab4`에 잠겨 있다.**

**재실행이 없다.** `out/citation.json`과 `out/predictor/*.npz`에 이미 있는 것만
모은다.

## 두 판본을 만든다

    full   타임코드·단위 수·마디 길이 포함  → V4 1단 (**회계 점검. 증거로 안 센다**)
    blind  절대 시각·구조 수치 제거          → V4 2단 (**본 검정**, p = 1/24)

`blind`가 지우는 것: 절대 타임코드 · 곡 길이 · 단위 수 · 마디 길이 · 봉우리 수.
남기는 것: **상대량과 표준화 수치**뿐이다. 실측이 그 필요를 보여 준다 —
단위 수(82/87/154/89)와 마디 길이(1.34/1.16/2.18/1.60 s)만으로 사실상 풀린다.

## 렌즈 둘

`L_spectral`·`L_space` 두 벌을 낸다 (4트랙 × 2렌즈 = 8). V5는 **"텍스트가
바뀌었나"가 아니라 "어느 렌즈에서 나왔는지 맞히는가"**다 — 앞은 숫자가
입력이므로 구성상 참이다.

## 생성기는 이 파일의 출력만 본다

[D-14] — 오디오·트랙명·앨범명·아티스트명 없음. `track_id`는 `A`~`D`로
익명화하고 대응표는 **별도 파일**에 둔다.

사용:
  python src/report_bundle.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import multirate as mr        # noqa: E402
import predictor as pred      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CURVES = OUT / "predictor"
LENSES = ["L_spectral", "L_space"]
ANON = ["A", "B", "C", "D"]


def _at(z, t: float) -> dict:
    """인용 시각의 곡선 값들. `npz`에서 최근접 질의를 집는다."""
    times = z["times"]
    i = int(np.argmin(np.abs(times - t)))
    out = {}
    for k in ("S", "H_w", "H_w_norm", "H_x", "B", "new_mass", "n_elig"):
        if k in z:
            v = float(z[k][i])
            out[k] = None if not np.isfinite(v) else round(v, 4)
    idx, w = z["topk_idx"][i], z["topk_w"][i].astype(np.float64)
    keep = idx >= 0
    if keep.any():
        j = int(np.argmax(np.where(keep, w, -1)))
        # ⚠ `idx`는 **단위 인덱스**이고 `i`는 **질의 순번**이다. 처음에 둘을 빼서
        # 거리가 음수로 나왔다 — 인과 예측기에서 불가능한 값이라 바로 드러났다.
        # 질의의 단위 인덱스는 `queries[i]`다
        q = int(z["queries"][i])
        out["winning_tau_distance_units"] = int(q - int(idx[j]))
        out["winning_tau_weight"] = round(float(w[j]), 4)
        m = np.where(keep, w, 0.0)
        m = m / max(m.sum(), 1e-30)
        out["top5_weights"] = [round(float(x), 4) for x in np.sort(m)[::-1][:5]]
    return out


def build() -> dict:
    cit = json.loads((OUT / "citation.json").read_text(encoding="utf-8"))
    rows = cit["scale"]["bar"]["tracks"]
    paths = {p.stem: p for p in mr.target_paths(None)}

    key, full, blind = {}, [], []
    for anon, r in zip(ANON, rows):
        key[anon] = r["track"]
        t = r.get("citation_s")
        s = mr.build_track(paths[r["track"]], scales=["bar"]).get("bar")
        names = list(s.names)
        for lens in LENSES:
            z = np.load(CURVES / f"{r['track']}__bar__{lens}.npz", allow_pickle=False)
            cur = _at(z, t) if t is not None else {}
            dims = [names[i] for i in pred.lens_index(names, lens)]
            base = {
                "track_id": anon, "lens": lens,
                "lens_dimensions": dims, "lens_n_dims": len(dims),
                "lens_note": ("이 묶음은 **손으로 정한 것**이다. 대상이 이렇게 "
                              "가르라고 한 적이 없다 ([D-26])"),
                "curves_at_citation": cur,
                "n_degenerate_units": r["n_degenerate"],
                # 봉우리 수와 조건 수는 다른 것이다 — 처음에 라벨을 섞었다
                "n_peaks_reproduced_in_all_conditions": r["n_fully_reproduced"],
                "n_peaks_scored": r["n_peaks_scored"],
                "n_conditions": r["conditions_ran"],
                "causal": False,
                "noncausal_span_s": r["noncausal_span_s"],
                "grid_caveat": ("격자는 비인과 컴포넌트다. 6조건(체크포인트 3 × "
                                "후처리 2)에서 재현돼도 **정확하다는 뜻이 아니다** "
                                "— 여섯이 완벽히 재현하면서 여섯 다 틀린 사례가 "
                                "있다 ([M-18])"),
                "master_caveat": ("같은 연주의 두 마스터에서 이 규칙이 고른 인용 "
                                  "자리가 32.6 s 떨어졌다. **인용 자리는 마스터 "
                                  "판본에 의존한다** (§6-d)"),
            }
            full.append({**base,
                         "citation_time_s": t,
                         "unit_s": r["unit_s"], "n_units": r["n_units"],
                         "n_peaks": r["n_peaks_qualified"],
                         "tolerance_s": r["tolerance_s"]})
            blind.append({**base, "note": (
                "**절대 시각·곡 길이·단위 수·마디 길이·봉우리 수를 뺐다.** "
                "남은 것은 표준화 수치와 상대량뿐이다 (§6-e 2단)")})
    return {"key": key, "full": full, "blind": blind}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    d = build()
    OUT.mkdir(exist_ok=True)
    (OUT / "bundle_full.json").write_text(
        json.dumps(d["full"], ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "bundle_blind.json").write_text(
        json.dumps(d["blind"], ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "bundle_key.json").write_text(
        json.dumps(d["key"], ensure_ascii=False, indent=1), encoding="utf-8")
    print("§6-e 숫자 묶음 — 재실행 없이 조립했다\n")
    print(f"   {'id':4}{'렌즈':12}{'차원':>5}{'B':>9}{'S':>9}{'H_w':>9}"
          f"{'이긴 τ 거리':>12}{'재현':>7}")
    for r in d["full"]:
        c = r["curves_at_citation"]
        print(f"   {r['track_id']:4}{r['lens']:12}{r['lens_n_dims']:5d}"
              f"{c.get('B', float('nan')):9.3f}{c.get('S', float('nan')):9.3f}"
              f"{c.get('H_w', float('nan')):9.3f}"
              f"{str(c.get('winning_tau_distance_units')):>12}"
              f"{r['n_peaks_reproduced_in_all_conditions']}/"
              f"{r['n_peaks_scored']:<4}")
    print("\n⚠ `bundle_key.json`은 **생성기에 주지 않는다** ([D-14])")
    print("→ out/bundle_full.json · out/bundle_blind.json · out/bundle_key.json")


if __name__ == "__main__":
    main()
