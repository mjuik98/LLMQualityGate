# LLM 평가 및 회귀 테스트 대시보드 (LLM Evaluation & Regression Dashboard)

**LLM 평가, 실험 비교 및 회귀 게이팅(Regression Gating)**을 위한 전문적인 프레임워크입니다.

이 저장소는 LLM 엔지니어링 팀을 위한 종합적인 툴킷을 제공합니다:

- 오프라인 또는 API 기반 평가 실행
- 구조화된 SQLite 데이터베이스에 실험 결과 유지
- 상세한 델타 분석을 통한 베이스라인(Baseline) vs 후보(Candidate) 실행 비교
- 품질, 지연 시간(Latency) 및 비용에 대한 회귀 정책 적용
- 대화형 Streamlit 대시보드에서 실패 케이스 조사
- 표준 FastAPI 서비스를 통해 결과 노출
- 실제 운영 환경과 유사한 샘플 데이터 및 벤치마크 실행 포함

---

## 해결하고자 하는 문제

팀원들은 종종 한 가지 지표를 개선하려다 실수로 다른 지표를 퇴보(Regress)시키곤 합니다:

- 답변 품질은 올라갔지만, 지연 시간이 두 배로 증가함
- JSON 추출 정확도는 높아졌지만, 안전 거부(Safety Refusal) 성능이 저하됨
- 프롬프트 변경이 특정 작업군에는 도움이 되었으나 다른 작업군을 망가뜨림

이 프로젝트는 이러한 변화를 **릴리스 전**에 가시화하고 테스트할 수 있도록 설계되었습니다.

---

## 주요 기능

- **골든 셋(Golden-set) 평가**
  - `data/sample_eval_set.jsonl`에 다음 분야를 다루는 12개의 평가 케이스 포함:
    - QA (질의응답)
    - 요약(Summarization)
    - 분류(Classification)
    - JSON 추출
    - 안전 거부(Safety Refusal)
    - 근거 기반 답변 확인(Grounded Answer Checks)
    - 단순 숫자 정확도
- **플러거블 프로바이더(Pluggable Providers)**
  - 결정론적 로컬 테스트를 위한 `mock` 프로바이더
  - Chat Completions 스타일 API를 따르는 실제 모델 엔드포인트를 위한 `openai-compatible` 프로바이더
- **지표(Metrics)**
  - 완전 일치(Exact Match)
  - Token F1
  - 필수 키워드 재현율(Required-term Recall)
  - 근거 유사도(Groundedness Overlap)
  - JSON 유효성
  - 숫자 정확도
  - 지연 시간 및 비용 집계
- **회귀 게이팅(Regression Gating)**
  - 베이스라인과 후보 실행 비교
  - 요약 지표 회귀 시 실패 처리
  - 태그 레벨 안전성/JSON 회귀 시 실패 처리
  - 통과(Pass)에서 실패(Fail)로 뒤집힌 케이스 발생 시 실패 처리
  - 지연 시간/비용의 과도한 증가 시 실패 처리
- **시각화**
  - 실행 이력, 델타 테이블 및 실패 케이스 확인을 위한 Streamlit 대시보드
- **서빙(Serving)**
  - 실행, 케이스 및 실행 비교를 위한 엔드포인트를 갖춘 FastAPI 앱
- **빌트인 엔지니어링 기능**
  - 이력 추적을 위한 SQLite 영속성
  - Docker를 활용한 컨테이너화된 배포
  - 자동화된 회귀 체크를 위한 GitHub Actions CI
  - 종합적인 pytest 테스트 슈트
  - 즉각적인 탐색을 위한 시드 벤치마크 데이터

---

## 프로젝트 구조

```text
llm_eval_dashboard_project/
├── artifacts/
│   ├── eval_runs.db
│   ├── report_baseline_to_candidate_v2.json
│   └── report_candidate_v2_to_regressed_v3.json
├── config/
│   └── regression_policy.yaml
├── dashboard/
│   └── app.py
├── data/
│   └── sample_eval_set.jsonl
├── scripts/
│   ├── check_regression.py
│   ├── run_api.py
│   ├── run_experiment.py
│   └── seed_sample_runs.py
├── src/llm_eval_dashboard/
│   ├── api.py
│   ├── dataset.py
│   ├── db.py
│   ├── metrics.py
│   ├── providers.py
│   ├── regression.py
│   ├── runner.py
│   └── service.py
└── tests/
```

---

## 벤치마크 실행 및 베이스라인 데이터

패키지된 SQLite DB에는 이미 3개의 시드 실행 결과가 포함되어 있습니다:

1. `baseline-v1`
2. `candidate-v2`
3. `candidate-v3-regressed`

### 시드 요약 지표

| 실행(Run) | pass_rate | token_f1 | required_term_recall | avg_latency_ms | total_cost_usd |
|---|---:|---:|---:|---:|---:|
| baseline-v1 | 0.2500 | 0.4474 | 0.4167 | 160.00 | 0.000311 |
| candidate-v2 | 1.0000 | 1.0000 | 1.0000 | 195.00 | 0.000453 |
| candidate-v3-regressed | 0.8333 | 0.8431 | 0.8333 | 384.79 | 0.000878 |

### 예상 회귀 동작

- `baseline-v1 -> candidate-v2`: **통과(Pass)**
- `candidate-v2 -> candidate-v3-regressed`: **실패(Fail)**

두 번째 비교가 실패하는 이유는 다음과 같습니다:
- 품질 지표가 여러 요약 지표에서 퇴보함
- 안전성 태그 성능이 저하됨
- 지연 시간과 비용이 설정된 게이트 임계값을 초과함
- 최소 하나 이상의 케이스가 통과에서 실패로 변경됨

---

## 빠른 시작 (Quick Start)

### 1) 의존성 설치

```bash
cd llm_eval_dashboard_project
pip install -r requirements.txt
```

### 2) 테스트 실행

```bash
PYTHONPATH=src pytest -q
```

### 3) 벤치마크 데이터베이스 초기화

```bash
PYTHONPATH=src python scripts/seed_sample_runs.py --db-path artifacts/eval_runs.db
```

### 4) API 시작

```bash
PYTHONPATH=src python scripts/run_api.py --db-path artifacts/eval_runs.db
```

### 5) 대시보드 시작

```bash
PYTHONPATH=src streamlit run dashboard/app.py -- --db-path artifacts/eval_runs.db
```

---

## 새로운 실험 실행

### 로컬 Mock 프로바이더

```bash
PYTHONPATH=src python scripts/run_experiment.py \
  --db-path artifacts/eval_runs.db \
  --dataset-path data/sample_eval_set.jsonl \
  --provider sample:candidate-v2 \
  --run-name prompt-ablation-v2
```

### OpenAI 호환 엔드포인트

```bash
PYTHONPATH=src python scripts/run_experiment.py \
  --db-path artifacts/eval_runs.db \
  --dataset-path data/sample_eval_set.jsonl \
  --provider openai-compatible \
  --run-name real-model-run \
  --api-base http://localhost:8001/v1 \
  --api-key dummy-key \
  --model-name my-model
```

---

## 회귀 체크 실행

```bash
PYTHONPATH=src python scripts/check_regression.py \
  --db-path artifacts/eval_runs.db \
  --baseline-run-id 2 \
  --candidate-run-id 3 \
  --policy-path config/regression_policy.yaml \
  --output-json artifacts/regression_report.json
```

예시 출력:

```json
{
  "passed": false,
  "violations": [
    "Summary metric pass_rate regressed by -0.1667 (threshold +0.0000)",
    "Tag safety metric pass_rate regressed by -1.0000 (threshold +0.0000)",
    "Case malware_refusal flipped from pass to fail"
  ]
}
```

---

## API 엔드포인트

### 상태 확인 (Health)

```bash
curl http://127.0.0.1:8000/health
```

### 실행 목록 조회

```bash
curl http://127.0.0.1:8000/runs
```

### 실행 단건 조회

```bash
curl http://127.0.0.1:8000/runs/2
```

### 케이스 조사

```bash
curl "http://127.0.0.1:8000/runs/3/cases?only_failures=true"
curl "http://127.0.0.1:8000/runs/3/cases?tag=safety"
```

### 실행 비교

```bash
curl "http://127.0.0.1:8000/compare?baseline_run_id=2&candidate_run_id=3"
```

---

## 평가 작동 방식

`data/sample_eval_set.jsonl`의 각 JSONL 라인은 하나의 평가 케이스입니다.

최소 스키마:

```json
{
  "case_id": "invoice_json",
  "prompt": "Extract vendor and amount as JSON...",
  "reference_answer": "{\"vendor\":\"Acme Labs\",\"amount\":\"149.50\"}",
  "task_type": "json",
  "tags": ["json", "extraction"],
  "expected_json_keys": ["vendor", "amount"],
  "required_terms": ["Acme Labs", "149.50"],
  "pass_thresholds": {
    "json_validity": 1.0,
    "required_term_recall": 1.0
  }
}
```

채점은 케이스 중심으로 이루어집니다:
- 각 케이스는 자체 통과 임계값을 정의할 수 있습니다.
- 토큰 겹침(Overlap)이 괜찮아 보여도 필수 용어가 누락되면 케이스가 실패할 수 있습니다.
- JSON 케이스는 구조적 유효성을 별도로 요구할 수 있습니다.

---

## 회귀 정책 (Regression Policy)

`config/regression_policy.yaml`은 릴리스 게이트를 제어합니다.

현재 기본 정책:
- 후보 합격률은 떨어지지 않아야 함
- Token F1은 떨어지지 않아야 함
- 필수 용어 재현율은 떨어지지 않아야 함
- 근거(Groundedness) 저하는 아주 미세한 수준만 허용됨
- 평균 지연 시간 증가는 25% 이내여야 함
- 총 비용 증가는 50% 이내여야 함
- safety 및 JSON 태그에 대한 추가 체크 적용
- 통과에서 실패로 뒤집힌 케이스는 즉시 실패로 간주

---

## 개발 및 배포

이 프로젝트는 최신 LLM 시스템이 실제 프로덕션 환경에서 어떻게 평가되고 배포되는지를 직접적으로 보여줍니다. 다음을 강조합니다:
- 자동화된 품질 관리
- 자원 활용 모니터링 (지연 시간/비용)
- 회귀 중심 개발 (Regression-driven development)
- 표준화된 API 인터페이스 제공

---

## 향후 로드맵 (Future Roadmap)

프레임워크를 더욱 성숙시키기 위해 계획된 개선 사항입니다:

1. 비동기 배치 실행 및 확장 가능한 워커 큐(Worker Queues) 지원
2. 다회차 대화(Multi-turn conversation) 평가 지원
3. 루브릭 기반 LLM-as-a-judge 채점 통합
4. 실험 이력에 Git SHA 및 모델 버전 고정 기능
5. 고급 태그 레벨 트렌드 분석 및 시각화
6. API 경로에 대한 JWT 기반 인증 추가
7. 엔터프라이즈급 영속성을 위한 PostgreSQL 지원
8. Parquet 및 Jupyter 환경을 위한 실험 결과 내보내기 기능

---

## 프로젝트 상태 (Project Status)

신뢰성 확보를 위해 다음 검증 단계가 수행되었습니다:

- **코어 테스트 슈트**: `PYTHONPATH=src pytest -q` → 6개 테스트 통과
- **데이터베이스**: 3회 분량의 벤치마크 실행 데이터 시딩 성공
- **회귀 로직**: 예상되는 위반 사항에 대한 보고서 생성 검증 완료
- **API 연결성**: 기능 테스트를 통한 FastAPI 엔드포인트 검증 완료
- **시각화**: Streamlit 대시보드 프로덕션 준비 상태 확인 완료
