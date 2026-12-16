# 2-A 파일럿 사실 분해 실행 기록

기존 SAMSum validation 목록 300개에서 `random.Random(35).sample(validation_ids, 20)`으로 비복원 추출했다. `stage1_echo`와 `stage1_fixed3`의 ID 목록이 같은 순서임을 확인했고, 실행에는 `stage1_echo` 목록을 사용했다. 검토 파일 번호 01–20은 표본 추출 순서다. 로컬 Hugging Face 캐시의 `validation.csv`에서 `id`, `dialogue` 열만 로드했다. 모델 요청에는 영어 분해 프롬프트와 줄 번호를 붙인 대화 원문만 사용했다. 정답 요약, test, A/B/C 판단, Claude 호출, 최적화 실행은 0건이다.

로컬 vLLM에서 Qwen3.8-27B-FP8의 서빙 이름 `qwen3.8-27b`를 확인했다. 모델 seed 35, temperature 0, thinking off, 최대 출력 8,192토큰을 사용했다. 동시 요청은 최대 4건이었고, 대화당 요청 1회로 총 20회 실행했다. 20건 모두 정상 종료했다. 벽시계로 약 88.5초가 걸렸으며, 서로 겹치는 요청의 소요 시간을 합하면 282.9초다. 입력 14,222토큰과 출력 25,842토큰을 썼다. 외부 API 청구액은 미화 0달러다. 로컬 GPU 비용은 단가와 계측값이 없어 산정하지 않았다.

| 점검 단계 | 통과 대화 | 읽은 사실 항목 | 정확 인용이 있는 원문 줄 |
| --- | ---: | ---: | ---: |
| 원본 형식 및 근거 검사 | 15/20 | 234 | 164/196 |
| 오프라인 검토 | 20/20 | 282 | 196/196 |

원본 형식 오류는 최상위 JSON 배열 4건과 코드펜스로 감싼 JSON 1건이다. 별도 오프라인 검토본에서 배열에 `facts` 키를 붙이거나 코드펜스를 제거한 뒤 같은 검사를 실시했다. 각 사실의 문장, ID, 관계, 근거 인용은 모델이 반환한 값을 그대로 사용했다. 오프라인 검토에서 확인한 모호성 표시는 16건이다. 기계 점검은 형식, 사실 ID, 앞선 ID를 가리키는 의존 관계, 근거 줄 번호와 인용문 일치를 검사한다. 원문 줄 인용 수는 각 줄이 적어도 한 번 정확히 인용되었음을 나타낸다. 사실의 의미상 정확성, 원자성, 빠짐 여부는 대화별 표로 검토한다.

`decompose.py`의 `prepare` 명령은 표본을 고정하고 재실행 시 같은 표본인지 확인한다. `generate` 명령은 Qwen에 요청하며 기존 응답 폴더가 있으면 재실행을 중단한다. `review` 명령은 저장된 응답만 읽고 네트워크 호출 없이 별도 검토본을 만든다. 명령은 실험 폴더의 `.venv/bin/python -B analysis/stage2a_pilot/decompose.py` 뒤에 붙여 실행한다.

실행 설정과 토큰 집계는 [run_summary.json](run_summary.json), 원본과 오프라인 결과 비교는 [offline_review_summary.json](offline_review_summary.json)에 있다. 고정 표본은 `logs/stage2a_pilot/sample.json`, 응답 원본과 요청별 점검 기록은 `logs/stage2a_pilot/responses/`, 엄격 검사 검토본은 `logs/stage2a_pilot/review/README.md`, 오프라인 검토본은 `logs/stage2a_pilot/review_offline/README.md`에 있다. 이 로그 경로는 Git에서 무시된다.
