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

적응형 분석 시스템은
여러 시간 표현을 동시에 유지하고,
각 질문에 맞는 null model을 선택해야 한다.