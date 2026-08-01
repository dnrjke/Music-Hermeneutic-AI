"""블라인드 주석(Docs/annotations/*.md) 파서.

주석은 사전 등록된 인간 기준선이다. 이 모듈은 읽기만 한다 — 절대 쓰지 않는다.
형식은 Docs/Slice01.md §1-a 참조.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


def parse_timecode(s: str) -> float:
    """'1:38' 또는 '98.5' → 초."""
    s = s.strip()
    if ":" in s:
        parts = [float(p) for p in s.split(":")]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        raise ValueError(f"타임코드 형식 불명: {s!r}")
    return float(s)


def _parse_span(s: str) -> tuple[float, float]:
    """'1:20–1:36' → (80.0, 96.0). en-dash / hyphen / '~' 모두 허용."""
    parts = re.split(r"\s*[–—~-]\s*", s.strip())
    if len(parts) != 2:
        raise ValueError(f"구간 형식 불명: {s!r}")
    return parse_timecode(parts[0]), parse_timecode(parts[1])


@dataclass(frozen=True)
class Event:
    t: float
    kind: str
    note: str


@dataclass(frozen=True)
class Span:
    start: float
    end: float
    note: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Annotation:
    track_id: str
    duration: float
    meta: dict[str, str] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    null_spans: list[Span] = field(default_factory=list)
    unsure_spans: list[Span] = field(default_factory=list)

    @property
    def null_seconds(self) -> float:
        return sum(s.duration for s in self.null_spans)

    @property
    def null_ratio(self) -> float:
        """표시된 null / 전체. 미표시 구간은 null이 아니라 미분류다."""
        return self.null_seconds / self.duration if self.duration else 0.0

    @property
    def coverage(self) -> float:
        """명시적으로 판정된 시간의 비율 (null + 자신없음). V2 채점 범위."""
        marked = self.null_seconds + sum(s.duration for s in self.unsure_spans)
        return marked / self.duration if self.duration else 0.0


_TABLE_ROW = re.compile(r"^\|(?!\s*-)(.+)\|\s*$")


def _rows(block: str) -> list[list[str]]:
    out = []
    for line in block.splitlines():
        m = _TABLE_ROW.match(line.strip())
        if not m:
            continue
        cells = [c.strip() for c in m.group(1).split("|")]
        if cells and cells[0] in ("시각", "구간"):  # 헤더
            continue
        if not any(cells):     # 템플릿 자리표시 행 (`| | |`)
            continue
        out.append(cells)
    return out


def _section(text: str, heading: str) -> str:
    """'## <heading>' 부터 다음 '## ' 또는 '---' 까지."""
    m = re.search(rf"^##\s+{re.escape(heading)}\s*$", text, re.M)
    if not m:
        return ""
    rest = text[m.end():]
    stop = re.search(r"^(##\s|---\s*$)", rest, re.M)
    return rest[: stop.start()] if stop else rest


def annotation_files(directory: str | Path) -> list[Path]:
    """주석 파일 목록. `_`로 시작하는 것은 템플릿·보조 문서이므로 뺀다."""
    return sorted(
        p for p in Path(directory).glob("*.md") if not p.name.startswith("_")
    )


def registered(directory: str | Path) -> tuple[dict[str, "Annotation"], list[str]]:
    """사전 등록이 끝난 주석만. `source_file` → `Annotation`.

    측정 진입점은 전부 이것을 쓴다. 두 조건을 **같이** 걸어야 잠금이 성립한다.
      1. `load`를 통과한다        (완전한 날짜 + 내용 있는 표)
      2. 커밋됐고 그 뒤 수정이 없다 (사전 등록의 증거는 커밋 해시다)

    반환 두 번째 값은 제외 사유 목록이다. 조용히 빠지면 잠금이 아니라 버그가 된다.
    """
    ok: dict[str, Annotation] = {}
    dup: set[str] = set()
    why: list[str] = []
    for p in annotation_files(directory):
        try:
            a = load(p)
        except ValueError as e:
            why.append(f"작성 중 — {e}")
            continue
        if not is_committed(p):
            why.append(
                f"{p.name}: 다 썼는데 커밋이 안 됐다. 사전 등록의 증거는 커밋 "
                "해시다 — 커밋한 뒤에 측정한다"
            )
            continue
        key = a.meta.get("source_file", "")
        # ⚠ **같은 음원을 가리키는 주석이 둘 이상이면 조용히 덮어쓰지 않는다.**
        #
        # 2026-08-01 사고: `laur_cry_of_viyella_v1.md`(보존본)가 새 주석과 같은
        # `source_file`을 가리켰고, 알파벳순으로 나중에 처리돼 **새 주석을 조용히
        # 덮어썼다.** 측정이 v1으로 돌았는데 산출물은 v2인 것처럼 보였다 —
        # 값이 비트 단위로 안 변한 것을 보고서야 알았다.
        #
        # [L-09]가 "규율보다 잠금이 낫다"고 세운 체계에 **조용한 덮어쓰기** 구멍이
        # 있었던 것이다. 보존본을 같은 디렉터리에 두는 것은 정당한 행위이므로
        # **막을 것은 보존이 아니라 침묵**이다. 둘 다 뺀다 — 어느 쪽이 현행인지
        # 코드가 고를 문제가 아니다 ([D-19]: 못 고르면 판정하지 않는다).
        if key in ok or key in dup:
            dup.add(key)
            why.append(
                f"{key}: **같은 음원을 가리키는 주석이 둘 이상이다** — "
                f"보존본을 `_` 접두사로 옮기거나 디렉터리 밖으로 빼라. "
                f"어느 쪽이 현행인지 코드가 못 고른다 [D-19]")
            ok.pop(key, None)
            continue
        ok[key] = a
    return ok, why


def is_committed(path: str | Path) -> bool:
    """주석이 커밋됐고 그 뒤로 수정되지 않았는가.

    **사전 등록의 증거는 커밋 해시다.** `load`가 통과시키는 조건(완전한 날짜 +
    내용 있는 표)은 "다 썼다"까지만 보증하고 "코드 실행 이전에 확정됐다"는
    보증하지 못한다. 파일은 언제든 다시 열 수 있기 때문이다.

    실제로 이 가드가 없는 동안, 주석이 채워졌지만 커밋 전인 트랙이 진단에
    한 번 들어갔다. 날짜와 표가 다 있으니 `load`는 막을 이유가 없었다.

    git이 없는 환경에서는 판정하지 않는다 — 막지 않고 통과시킨다. 잠금은
    거짓 양성으로 작업을 세우는 것보다 조용히 빠지는 편이 낫다.
    """
    p = Path(path).resolve()
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", str(p)],
            cwd=p.parent, capture_output=True,
        )
        if tracked.returncode != 0:
            return False        # 추적조차 안 된다 = 한 번도 커밋된 적 없다
        # 추적 중인 파일은 git diff가 본다. 작업 트리 수정이 있으면 미확정이다
        dirty = subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", str(p)],
            cwd=p.parent, capture_output=True,
        )
        return dirty.returncode == 0
    except (OSError, ValueError):
        return True


def load(path: str | Path) -> Annotation:
    text = Path(path).read_text(encoding="utf-8")

    fm = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    if not fm:
        raise ValueError(f"frontmatter 없음: {path}")
    meta = {}
    for line in fm.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.split("#")[0].strip()

    # 빈/미완성 템플릿이 사전 등록 기준선으로 오인되는 것을 막는다.
    # 템플릿은 사건 0건·null 0%로 멀쩡히 파싱되기 때문에 조용히 통과하면 위험하다.
    # `annotated`가 완전한 날짜일 때만 통과시킨다 — `TODO`나 `2026-07-`처럼
    # 쓰다 만 값이 지나가면 안 된다. 이 날짜가 사전 등록 주장의 전부다.
    stamp = meta.get("annotated", "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", stamp):
        raise ValueError(
            f"{Path(path).name}: 아직 작성 중이다 (annotated: {stamp or '없음'}). "
            "다 쓰고 YYYY-MM-DD로 적을 것"
        )

    ann = Annotation(
        track_id=meta.get("track_id", Path(path).stem),
        duration=parse_timecode(meta["duration"]),
        meta=meta,
    )

    for cells in _rows(_section(text, "사건")):
        if len(cells) >= 3:
            ann.events.append(
                Event(parse_timecode(cells[0]), cells[1].replace(" ", ""), cells[2])
            )

    for cells in _rows(_section(text, "읽을 것 없는 구간")):
        if len(cells) >= 2:
            s, e = _parse_span(cells[0])
            ann.null_spans.append(Span(s, e, cells[1]))

    for cells in _rows(_section(text, "자신 없는 곳")):
        if len(cells) >= 2:
            s, e = _parse_span(cells[0])
            ann.unsure_spans.append(Span(s, e, cells[1]))

    # 날짜만 먼저 적고 내용을 안 쓴 경우. 세 표가 전부 비면 주석이 아니다.
    if not (ann.events or ann.null_spans or ann.unsure_spans):
        raise ValueError(
            f"{Path(path).name}: 날짜({stamp})는 있는데 세 표가 전부 비어 있다. "
            "쓰다 만 템플릿으로 본다"
        )

    return ann


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔이 cp932인 경우 대비
    sys.stderr.reconfigure(encoding="utf-8")

    for p in sys.argv[1:] or annotation_files("Docs/annotations"):
        try:
            a = load(p)
        except ValueError as e:      # 미완성 템플릿 등. 나머지는 계속 본다
            print(f"[건너뜀] {e}")
            continue
        print(f"{a.track_id}  {a.duration:.0f}s")
        print(f"  사건 {len(a.events)}건: {[f'{e.t:.0f}s/{e.kind}' for e in a.events]}")
        print(f"  null {a.null_seconds:.0f}s = {a.null_ratio:.1%}   커버리지 {a.coverage:.1%}")
