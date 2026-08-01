"""§9-a — **검증 과제.** 선언은 커밋 `ed8702d`에 잠겨 있다.

## 사람이 「이 서술이 음악적으로 맞다」고 확인한 적이 한 번도 없다

§6-g의 V4는 **식별**(보고문 → 곡)이었고 V5는 **기계의 숫자 귀속**이었다.
[R-24]가 *"검증이 식별보다 먼저다"*로 순서를 정했다.

## 두 산출물

    ① out/verify_full_<track>.md     전체 언급 목록. **채점 안 한다** ([R-27])
    ② out/verify_task.md             표본 38건 + 위조. **채점한다** ([L-45])

**충돌하지 않는다** — 채널 용량은 채점되는 과제에 걸리지 보여 주는 것에 안 걸린다.

## 표본 크기는 검정력에서 왔다

2-비율 단측, `α`=0.05, 검정력 0.80, **진짜 0.70 vs 위조 0.30** → **군당 19건**.
⚠ 효과 크기는 손으로 고른 값이고 근거는 *"위조가 우연 수준이고 진짜가 과반"*이라는
최소 기대치뿐이다 (§9-a 선언에 박혀 있다).

용법:

    python src/verify_task.py            # 문서 생성
    python src/verify_task.py --score answers.json   # 응답을 받아 채점
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import multirate as mr    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

N_PER_GROUP = 19        # 검정력에서 온 값. 선언에 잠겼다
MIN_BAR_GAP = 4         # 위조 출처는 최소 4마디 떨어진 언급에서
SEED = 20260801
GRADIENT = "gradient_v2.json"       # 회계 트리거 · v2 주석
LEGEND = "legend.json"


def load() -> tuple[dict, dict]:
    g = json.loads((OUT / GRADIENT).read_text(encoding="utf-8"))
    lg = {}
    p = OUT / LEGEND
    if p.exists():
        lg = json.loads(p.read_text(encoding="utf-8"))
    return g, lg


def axis_tag(lg: dict, track: str) -> dict:
    """좌표 축 → 인라인 연산 태그. **인증 딱지를 단 채로 싣는다** ([R-23] [D-23]).

    ⚠ `LENSES`의 값은 **접두사 집합**이다(`bandratio`) — 차원 이름은
    `bandratio:2000`이다. 처음엔 완전 일치로 매칭해 **태그가 거의 안 붙었고**,
    그러면 읽는 쪽이 좌표 이름만 보게 된다 — §6-g를 죽인 (가) 지시대상 없음이다.
    """
    import features as feat
    out = {}
    t = lg.get("track", {}).get(track, {})
    for a in t.get("legend", []):
        pref = feat.LENSES.get(a["lens"], set())
        out[a["lens"]] = (pref, a["inline_tag"])
    return out


def tag_for(tags: dict, dim: str) -> str:
    """차원 이름 → 태그. 없으면 **왜 없는지**를 적는다 ([D-19])."""
    base = dim.split(":")[0]
    for _, (pref, tg) in tags.items():
        if base in pref:
            return tg
    return "**이 좌표가 무엇을 읽는지 확인 못 했다 — 탐침 실패 또는 범례 미등재**"


def stratified_sample(mentions: list[dict], n: int, rng) -> list[int]:
    """**생존 문턱 층화** — 사다리 칸별로 균등하게. 층이 칸이라 새 파라미터가 아니다.

    단순 무작위로 뽑으면 낮은 칸만 뽑힌다(생존 분포가 아래로 치우쳐 있다).
    """
    by: dict[float, list[int]] = {}
    for i, m in enumerate(mentions):
        by.setdefault(m["survival"], []).append(i)
    levels = sorted(by)
    picked: list[int] = []
    k = 0
    while len(picked) < n and any(by.values()):
        lv = levels[k % len(levels)]
        pool = by[lv]
        if pool:
            j = int(rng.integers(len(pool)))
            picked.append(pool.pop(j))
        k += 1
    return picked


def make_decoy(mentions: list[dict], i: int, bar_s: float, rng) -> dict | None:
    """위조 — **같은 트랙의 다른 시각** 내용을 이 시각에 붙인다.

    형식·어휘·수치 범위가 진짜와 같고 **가리키는 시점만 틀리다.** 출처는 최소
    `MIN_BAR_GAP`마디 떨어진 언급에서 고른다.
    """
    t = mentions[i]["t"]
    far = [j for j, m in enumerate(mentions)
           if abs(m["t"] - t) >= MIN_BAR_GAP * bar_s]
    if not far:
        return None
    j = far[int(rng.integers(len(far)))]
    src = mentions[j]
    return {"t": t, "survival": src["survival"], "axes": src.get("axes", {}),
            "reference": src.get("reference", {}), "_source_t": src["t"],
            "_is_decoy": True}


def fmt_time(x: float) -> str:
    return f"{int(x) // 60}:{x - 60 * (int(x) // 60):04.1f}"


def render(m: dict, tags: dict, idx: int) -> str:
    """언급 하나를 사람이 읽을 형태로. **타임코드를 공개한다** ([R-24])."""
    # `gradient.py`의 귀속은 **축 이름 목록**이다 (`attribution`이 그렇게 낸다)
    ax = m.get("axes") or []
    if isinstance(ax, dict):
        ax = sorted(ax)
    lines = [f"### {idx}. **{fmt_time(m['t'])}**  (생존 문턱 {m['survival']:g} `z`)"]
    if ax:
        lines.append(f"**이 자리에서 움직인 좌표** ({len(ax)}개)")
        for nm in ax:
            lines.append(f"- `{nm}` — {tag_for(tags, nm)}")
    ref = m.get("reference") or {}
    if ref.get("top"):
        r = " · ".join(
            (f"{fmt_time(x['t'])} ({x['share']:.2f})" if x.get("span") is None or
             x["span"][1] - x["span"][0] < 0.5 else
             f"{fmt_time(x['span'][0])}–{fmt_time(x['span'][1])} ({x['share']:.2f})")
            for x in ref["top"])
        lines.append(f"**어느 과거를 불러왔나** — {r}"
                     + (f"  · 과거 {ref['n_blobs']}군데 중 상위 {len(ref['top'])}"
                        if ref.get("n_blobs") else "")
                     + f"  · 상위 k가 담은 질량 {ref.get('topk_coverage', 0):.2f}")
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="§9-a 검증 과제")
    ap.add_argument("--score", help="응답 json을 받아 채점")
    args = ap.parse_args()

    g, lg = load()
    rng = np.random.default_rng(SEED)

    if args.score:
        score(Path(args.score), g)
        return

    print("§9-a — 검증 과제. 선언은 커밋 ed8702d에 잠겨 있다\n")
    print("⚠ **타임코드를 공개한다** ([R-24]) — 확인할 수 없는 서술로는 대화가 안 된다")
    print("⚠ 표본 크기는 **검정력에서** 왔다 (군당 19건). 연산자를 조이지 않았다 [L-45]")
    print("⚠ 진짜/위조는 **비공개**다 ([R-22])\n")

    tracks = [t for t, r in g["track"].items() if r.get("mentions")]
    # **군당 19건을 트랙에 나눈다.** `//`로 자르면 16건이 되어 선언과 어긋난다 —
    # 나머지를 앞 트랙에 하나씩 준다 (5·5·5·4)
    base, rem = divmod(N_PER_GROUP, len(tracks))
    quota = {tr: base + (1 if i < rem else 0) for i, tr in enumerate(tracks)}
    key: dict = {"declared_commit": "ed8702d", "n_per_group": N_PER_GROUP,
                 "gradient": GRADIENT, "items": []}
    doc = ["# 검증 과제 — **이 서술이 그 시점에 대해 맞습니까**", "",
           "각 항목은 **한 시점**에 대한 서술입니다. 그 시점을 들어 보시고",
           "**맞다 / 틀리다 / 판단 불가** 중 하나로 답해 주세요.", "",
           "- **맞다** — 그 시점에 대해 이 서술이 맞다",
           "- **틀리다** — 그 시점에 대해 이 서술이 안 맞다",
           "- **판단 불가** — 이 서술로는 맞는지 틀린지 판단할 수 없다", "",
           "> 항목 중 일부는 **다른 시점의 서술을 이 시점에 붙인 것**입니다.",
           "> 어느 것인지는 알려 드리지 않습니다. 몇 개인지도 적지 않습니다.", "",
           "**「판단 불가」를 아끼지 마세요** — 그 비율 자체가 이 검사의 결과입니다.",
           "", "---", ""]

    # ── 전체 목록 (①) — 채점 안 한다
    for tr in tracks:
        r = g["track"][tr]
        tags = axis_tag(lg, tr)
        full = [f"# 전체 언급 목록 — {tr}", "",
                f"언급 **{r['n_mentions']}건** · 마디 {r['bar_s']:.2f}s · "
                f"생존 문턱 {min(m['survival'] for m in r['mentions']):g}"
                f"~{max(m['survival'] for m in r['mentions']):g} `z`", "",
                "**채점 대상이 아닙니다.** 읽는 깊이는 읽는 분이 정합니다 ([R-27]) —",
                "생존 문턱이 높은 것만 보시면 굵은 것만, 전부 보시면 다 나옵니다.", "",
                "---", ""]
        for i, m in enumerate(sorted(r["mentions"], key=lambda x: x["t"]), 1):
            full.append(render(m, tags, i))
            full.append("")
        (OUT / f"verify_full_{tr[:2]}.md").write_text("\n".join(full), encoding="utf-8")

    # ── 표본 채점 과제 (②)
    items = []
    for tr in tracks:
        r = g["track"][tr]
        ms = r["mentions"]
        bar_s = r["bar_s"]
        for i in stratified_sample(ms, quota[tr], rng):
            items.append((tr, dict(ms[i]), False))
            d = make_decoy(ms, i, bar_s, rng)
            if d:
                items.append((tr, d, True))
    rng.shuffle(items)

    for n, (tr, m, is_decoy) in enumerate(items, 1):
        tags = axis_tag(lg, tr)
        doc.append(f"## {n}. `{tr}`")
        doc.append(render(m, tags, n).split("\n", 1)[1] if "\n" in render(m, tags, n)
                   else "")
        doc.insert(len(doc) - 1, f"**시점 {fmt_time(m['t'])}**  "
                                 f"(생존 문턱 {m['survival']:g} `z`)")
        doc.append("")
        doc.append("**판정**: ☐ 맞다  ☐ 틀리다  ☐ 판단 불가")
        doc.append("")
        doc.append("---")
        doc.append("")
        key["items"].append({"n": n, "track": tr, "t": m["t"],
                             "survival": m["survival"], "is_decoy": bool(is_decoy),
                             "decoy_source_t": m.get("_source_t")})

    (OUT / "verify_task.md").write_text("\n".join(doc), encoding="utf-8")
    (OUT / "verify_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")

    n_real = sum(not x["is_decoy"] for x in key["items"])
    n_dec = sum(x["is_decoy"] for x in key["items"])
    print(f"▸ 전체 목록  out/verify_full_*.md  ({len(tracks)}개 트랙, "
          f"{sum(g['track'][t]['n_mentions'] for t in tracks)}건)")
    print(f"▸ 채점 과제  out/verify_task.md   진짜 {n_real} · 위조 {n_dec} "
          f"= {len(key['items'])}건")
    print(f"▸ 정답지    out/verify_key.json  **매칭자에게 안 보인다** ([R-22])")

    # ── BH 자기점검 — 위조가 실제로 위조인가
    bh = []
    for it, (tr, m, is_decoy) in zip(key["items"], items):
        if not is_decoy:
            continue
        real = next((x for x in g["track"][tr]["mentions"]
                     if abs(x["t"] - m["t"]) < 1e-6), None)
        a = set((real or {}).get("axes", {}))
        b = set(m.get("axes", {}))
        j = len(a & b) / max(len(a | b), 1)
        bh.append({"n": it["n"], "jaccard": round(j, 3), "differs": bool(j < 1.0)})
    ok = sum(x["differs"] for x in bh)
    key["BH"] = {"rows": bh, "n_differs": ok, "n": len(bh),
                 "rule": "위조의 귀속 축 집합이 그 시각의 실제와 다르다 (Jaccard<1.0)",
                 "verdict": ("성립" if bh and ok == len(bh) else
                             "**불성립 — 위조가 위조가 아니다.** 아래 전부 판정 불가 [L-30]")}
    (OUT / "verify_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n━━ BH (계기·자기점검) — 위조가 실제로 위조인가")
    print(f"   {ok}/{len(bh)} · Jaccard 중앙 "
          f"{np.median([x['jaccard'] for x in bh]) if bh else float('nan'):.3f}"
          f" → **{key['BH']['verdict']}**")


def score(path: Path, g: dict) -> None:
    """응답을 받아 BI → BJ → BK 채점. **BI를 BJ 앞에 둔다** ([L-30])."""
    from scipy.stats import fisher_exact

    key = json.loads((OUT / "verify_key.json").read_text(encoding="utf-8"))
    ans = json.loads(path.read_text(encoding="utf-8"))
    by = {int(k): v for k, v in ans.items()} if isinstance(ans, dict) else \
        {a["n"]: a["answer"] for a in ans}
    rows = [{**it, "answer": by.get(it["n"])} for it in key["items"]]
    got = [r for r in rows if r["answer"]]

    n_und = sum(r["answer"] == "판단 불가" for r in got)
    bi = {"n_undecidable": n_und, "n": len(got),
          "frac": round(n_und / max(len(got), 1), 3),
          "rule": "「판단 불가」가 절반 이하",
          "verdict": ("성립" if n_und <= len(got) / 2 else
                      "불성립 — **서술이 판정 가능한 형태가 아니다.** BJ 판정 불가 [D-19]")}
    print(f"━━ BI (대조) — 판단 불가 {n_und}/{len(got)} ({bi['frac']:.0%}) "
          f"→ **{bi['verdict']}**")

    out = {"BI": bi}
    if bi["verdict"].startswith("성립"):
        dec = [r for r in got if r["is_decoy"] and r["answer"] != "판단 불가"]
        rea = [r for r in got if not r["is_decoy"] and r["answer"] != "판단 불가"]
        a = sum(r["answer"] == "맞다" for r in rea)
        b = sum(r["answer"] == "맞다" for r in dec)
        tbl = [[a, len(rea) - a], [b, len(dec) - b]]
        p = float(fisher_exact(tbl, alternative="greater").pvalue)
        out["BJ"] = {"real_correct": a, "real_n": len(rea),
                     "decoy_correct": b, "decoy_n": len(dec),
                     "real_rate": round(a / max(len(rea), 1), 3),
                     "decoy_rate": round(b / max(len(dec), 1), 3),
                     "fisher_p": round(p, 4),
                     "rule": "진짜의 「맞다」 비율 > 위조의 「맞다」 비율, 단측 p<0.05",
                     "verdict": ("성립" if p < 0.05 else
                                 "불성립 — **서술이 그 시점에 대해 참임을 사람이 "
                                 "확인 못 한다**")}
        j = out["BJ"]
        print(f"━━ BJ (본) — 진짜 {j['real_correct']}/{j['real_n']} "
              f"({j['real_rate']:.0%}) vs 위조 {j['decoy_correct']}/{j['decoy_n']} "
              f"({j['decoy_rate']:.0%})  p={j['fisher_p']:.4f} → **{j['verdict']}**")
        lv = {}
        for r in rea:
            lv.setdefault(r["survival"], []).append(r["answer"] == "맞다")
        out["BK"] = {"by_survival": {str(k): [sum(v), len(v)] for k, v in sorted(lv.items())},
                     "note": "**보고만 한다.** 층별 n이 작다"}
        print("━━ BK (보고만) — 생존 문턱별 「맞다」: "
              + " · ".join(f"{k:g}z {sum(v)}/{len(v)}" for k, v in sorted(lv.items())))
    else:
        out["BJ"] = {"verdict": "판정 불가 — BI 불성립 [D-19]"}

    (OUT / "verify_score.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n→ out/verify_score.json")


if __name__ == "__main__":
    main()
