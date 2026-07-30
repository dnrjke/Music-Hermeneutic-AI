# Tempo-Aware Surrogate Design
## 음악 시간 구조 분석을 위한 적응형 Null Model 설계

Version: 1.0

---

# 1. 배경

음악 신호 분석에서 반복성(periodicity)을 검증할 때,
단순히 하나의 surrogate(null model)을 사용하는 것은 충분하지 않다.

특히 BPM, 박절, 리듬 구조는 서로 다른 시간 층위를 가진다.

예:

- 물리적 반복:
  - 킥 드럼의 실제 타격 주기
  - 저역 에너지 반복
  - transient 발생 간격

- 인지적 반복:
  - 사람이 박자로 인식하는 beat grid
  - half-time / double-time 해석
  - 마디 단위 구조

따라서 "반복성이 존재하는가?"라는 질문은
어떤 시간 구조를 대상으로 하는지 먼저 정의해야 한다.

---

# 2. 기존 방식의 한계

## 2.1 고정 시간 블록 셔플

기존:


block_size = 2 seconds


장점:

- 구현 단순
- 절대 시간 기준 유지
- 장르 독립적

단점:

- BPM 변화에 대응하지 못함
- 느린 곡에서는 블록 내부 반복 부족
- 빠른 곡에서는 불필요하게 긴 구조 보존 가능

즉:

"2초"라는 값은 음악적 의미가 아니라
분석 편의를 위한 임의 단위다.

---

# 3. 위상 무작위화 Surrogate의 실패

## 3.1 Wiener–Khinchin 관계

자기상관 함수:


ACF(τ) = IFFT(|F(ω)|²)


따라서 ACF는 Fourier magnitude spectrum에 의해 결정된다.

---

## 3.2 위상 랜덤화 문제

Phase randomization:


원본:
Amplitude + Phase

Surrogate:
Amplitude + Random Phase


Amplitude spectrum을 보존한다.

결과:


|F(ω)|² 동일
↓
ACF 동일


따라서 ACF 기반 지표에서:


관측값 ≈ surrogate 값


이 된다.

이는 분석 실패가 아니라
surrogate가 제거해야 할 특성을 제거하지 못한 것이다.

---

# 4. Surrogate 선택 원칙

Surrogate는 데이터를 최대한 파괴하는 방법이 아니다.

검증하려는 가설만 제거해야 한다.

원칙:

> Null model은 관심 구조를 보존하지 않으면서,
> 비관심 구조는 최대한 보존해야 한다.

---

# 5. 이중 Null Model 구조

최종 설계:

             음악 신호

                |
    +-----------+-----------+
    |                       |

시간 연속성 검증 음악 구조 검증
| |
Time-based Null Beat-based Null
| |
Fixed block Tempo adaptive block
shuffle shuffle


---

# 6. Null A: 시간 기반 연속성 검증

## 목적

질문:

> 이 신호는 실제 시간축에서 장기적으로 이어지는 반복성을 가지는가?

검증 대상:

- 저역 에너지 반복
- transient 안정성
- 물리적 pulse

방법:


fixed_time_block_shuffle


예:


[AAAA][BBBB][CCCC][DDDD]

↓

[CCCC][AAAA][DDDD][BBBB]


보존:

- 블록 내부 음향 패턴

파괴:

- 블록 간 장기 시간 관계

---

# 7. Null B: 음악 구조 기반 검증

## 목적

질문:

> 이 음악은 박절 구조상 장기적인 일관성을 가지는가?

고정 초 단위가 아니라
beat 단위를 사용한다.

---

## Block 정의


block_length =
N beats × beat_duration


여기서:


beat_duration = 60 / BPM


예:

4 beat block:

| BPM | block |
|---|---:|
| 60 | 4초 |
| 120 | 2초 |
| 220 | 1.09초 |

---

## 7.1 ⚠ Null B는 비트 주기를 검증할 수 없다 — §3과 같은 함정이다

블록을 **정확히 N비트 길이**로 잡아 섞으면, 재조립된 신호에서도 모든 사건이 여전히 비트 격자 위에 있다.

```
[4beat][4beat][4beat][4beat]   →   [4beat][4beat][4beat][4beat]
   ↑ 순서만 바뀌고 비트 위상은 그대로
```

결과:

```
비트 주기 ACF 봉우리 → 보존됨
```

즉 §3의 위상 무작위화와 **같은 형태의 항등원**이다.

**의도한 것이라면 맞다.** Null B의 질문은 "비트가 있는가"가 아니라 "박절이 장기적으로 일관된가"이고, 비트 보존은 §4 원칙의 "비관심 구조 보존"에 해당한다.

**그러나 반드시 명시해야 한다:**

> Null B로 **비트 주기의 실재**를 검증하지 말 것.
> 그 질문은 Null A(고정 시간 블록)가 답한다.

§3이 가르친 경고를 §7이 스스로 달아야 한다.

---

## 7.2 ⚠ 순환 — Null B는 BPM을 요구하는데 BPM이 쟁점일 수 있다

Beat 기반 블록은 BPM을 입력으로 받는다. 그런데 BPM 자체가 검증 대상인 경우가 있다.

실례:

```
격자:  111.11 BPM
펄스:  219.9 BPM      ← 2배 차이
```

격자 BPM으로 블록을 잡으면 **null이 검사하려던 오류를 그대로 상속한다.** 블록이 2배 길어진다.

원칙:

> **검사 대상이 검사를 정의하면 안 된다.**

따라서:

- BPM이 확정된 경우에만 Null B를 쓴다
- 확정 전이라면 Null A(시간 기준)만 쓴다
- §8의 `{grid_bpm, pulse_bpm}`이 **어긋날 때 Null B를 쓰지 않는다** — 어느 쪽을 골라도 그 선택이 결론을 만든다

---

# 8. Tempo hierarchy 대응

음악은 단일 BPM을 가지지 않는다.

예:

Viyella's Nightmare


Grid BPM:
111.11

Pulse BPM:
219.9


관계:


219.9 ≈ 111.11 × 2


따라서 tempo 정보는:


tempo = {
grid_bpm,
pulse_bpm,
confidence
}


형태로 저장한다.

---

# 9. Adaptive Beat Block

Beat 기반 null은 단일 BPM을 강제하지 않는다.

사용 가능한 기준:

## Pulse 기준

목적:

- 킥
- 드럼
- 실제 반복

예:


block = 8 pulse beats


---

## Grid 기준

목적:

- 사람이 느끼는 박
- 마디 구조

예:


block = 4 grid beats


---

# 10. 최종 분석 구조

권장 파이프라인:


Audio

|
+--> Tempo Detection
| |
| +--> Grid BPM
| |
| +--> Pulse BPM
|
+--> Time Null
| |
| +--> fixed seconds shuffle
|
+--> Structural Null
|
+--> adaptive beat shuffle


---

# 11. 해석 방식

두 결과는 경쟁 관계가 아니다.

예:

| 결과 | 의미 |
|-|-|
| Time Null만 통과 | 물리적 반복 존재 |
| Beat Null만 통과 | 음악적 구조 존재 |
| 둘 다 통과 | 강한 리듬 조직 |
| 둘 다 실패 | 반복성 약함 |

---

## 11.1 ⚠ 이 표를 읽으려면 블록 길이를 맞춰야 한다

Time Null과 Beat Null은 **두 가지가 동시에 다르다**:

```
기준틀:      초  vs  비트
절대 길이:   2 s  vs  N × 60/BPM
```

예:

```
BPM 220,  8비트 →  2.18 s   ≈ 2 s   (거의 같다)
BPM  60,  4비트 →  4.00 s   ≠ 2 s   (두 배)
```

두 null의 결과가 다를 때 그것이 **기준틀 탓인지 길이 탓인지 가릴 수 없다.**

대응:

> **절대 블록 길이를 맞춰 놓고 기준틀만 바꾼다.**
> 그래야 위 2×2가 읽힌다.

맞추지 않으면 이 표는 해석 불가이고, 차이를 "음악적 구조"로 읽는 순간 교란변수를 결론으로 만든 것이다.

---

# 12. 결론

음악의 시간 구조는 하나가 아니다.

따라서 BPM 분석에서도:


연속성 = 시간 축 기준

구조성 = 음악 축 기준


으로 분리해야 한다.

최종 원칙:

> 시간은 초(second)로 측정하고,
> 음악은 beat로 측정한다.

하나의 기준으로 모든 음악을 설명하려 하지 않는다.

---

## 12.1 적용 순서 — 지금 당장은 Null A만

이 설계의 Null B는 **BPM이 확정된 뒤에** 열린다(§7.2). 그리고 이중 null은 기존 측정의 개선이 아니라 **새 측정**이다.

```
1. Null A (고정 시간 블록)  →  지금 쓴다
2. BPM 신뢰 확보            →  선행 조건
3. Null B (비트 적응 블록)  →  그 뒤
```

§4의 원칙은 즉시 유효하고, §5~§11의 구조는 조건이 갖춰진 뒤에 세운다.

적응형 분석 시스템은
여러 시간 표현을 동시에 유지하고,
각 질문에 맞는 null model을 선택해야 한다.