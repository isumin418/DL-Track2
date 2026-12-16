# 단계별 계획

| 일정 | 작업 | 완료 조건 | 상태 | 다음 작업 | 막힌 이유 | 증거 경로 |
|---|---|---|---|---|---|---|
| D1 | 요구사항·문서 정리, 환경과 코어 구성 점검, 실행 기록 도구 준비, 기준선 예비 실행 | 원본 리비전, 실행 도구, CPU 실행 로그 확보 | 진행 중 | 실행 기록 도구 준비 및 환경 확인 | | `scripts/schema.py`, `tests/test_schema.py`, `config/experiment.json` |
| D2 | 변환, 문항 검토, 스레드·출력 시험, benchmark Skill | 30문항·설정·모델 확정 | 8스레드, 사용자 확인 및 해시 7건 검증 완료 | 변경 시 새 버전 | | `data/v1-main.sha256.json`, `data/questions.jsonl` |
| D3 | 성능 A | 정밀도별 5회 | 워밍업 3건 제외, 유효 15건, 9개 검사 통과 | 독립 검산 | | 본 실험 폴더 measurements.csv |
| D4 | 정확도 B 및 KV C·D | 응답 90건과 KV 8건 | 측정 완료 | 형식 오류 및 직접 관측 한계 명시 | | 본 실험 폴더 predictions.csv, kv_cache.csv |
| D5 | 집계·그래프, 가설 검토, 독립 검산, 2-1~2-4 초안 | 수치 출처와 사례 점검 | 독립 검산 113건, 보고서 4쪽 및 AI 사례 2건 확인 | 채점 기준별 검토 | 가설 순서 차이는 AI_LOG에 기록 | `report/report.pdf`, `report/ai_log.md` |
| D6 | 선택 실험 E 또는 필수 문항 보완, 1차 채점 검토 | 가산 결과와 분석 확보 또는 생략 이유 기록 | | | | |
| D7 | verify-submission Skill 적용, 새 폴더 재현, 모의 면접, 제출용 AI 기록 정리 | 필수 검사 통과, PDF·ZIP 확인, 취약 개념 재시험 | U9 실행 계획 및 U10 검사기 검증 완료 | 실측 후 제출물 대조와 새 폴더 재현 | 최종 제출물 미생성 | `run_all.py`, `.agents/skills/verify-submission/SKILL.md`, `tests/test_submission.py` |

## 결정 기록

| 날짜 | 결정 사항 | 대안 | 선택 이유 | 변경 영향 | 재실험 대상 |
|---|---|---|---|---|---|
| 2026-12-15 | U1 이전에는 run_logged.py 없이 .venv Python으로 직접 실행(부트스트랩 예외) | U1까지 검증 보류 | 실행 기록 도구 구현 전에 골격 검증 필요 | 명령·전체 출력·종료 코드를 보고에 보존 | 없음 |
| 2026-12-15 | PRED·KV에 run_id, experiment_version 추가: 버전 혼합 방지(AGENTS.md 5번). PERF에 replacement_run_id 추가: PRD 5.3 대체 실행 ID 요구 | | | CSV 헤더 및 행 검증 변경 | |
| 2026-12-15 | U1부터 run_logged.py로 명령 실행, 실패 시 자동 기록 5개와 빈 resolution.md 보존 | 수동 기록 | PRD 4.7에 따라 실패 증거를 보존하고 AI 오류 판정은 사용자에게 맡김 | 기존 최대 번호 다음 폴더에 저장, 시간 초과 124, 실행 파일 없음 127 | 없음 |
| 2026-12-15 | validate.py에서 성능 CSV 9개 항목과 SHA-256 검사 | | PRD 4.5·5.3·5.6에 따라 집계 전 오류 확인 | 파일 크기 정수 형식 위반은 FAIL, 동일 정밀도 내 크기 차이는 MANUAL, FAIL이 있을 때만 종료 코드 1 | 없음 |
| 2026-12-15 | U3에서 별도 변환용 Python으로 F32를 만들고 Q8_0·Q4_K_M을 각각 F32에서 생성 | 순차 재양자화 | PRD 3.1의 동일 기준 파일 유지 | 기존 출력 보호, 바이트·SHA-256·명령·태그 기록 | 실제 변환 미실시 |
| 2026-12-15 | U3 실제 변환 후 GGUF 3개 검증, Python 3.13.12 환경 목록 35개 보존 후 사용자 승인으로 `.venv-convert` 삭제 | 환경 유지 | 디스크 공간 확보 | 재변환 시 변환 환경 재구성 필요, 원본과 GGUF 유지 | 추론은 미확인 |
| 2026-12-15 | U4 원본 JSONL과 모델 입력 분리, 산술 정답을 유리수로 재계산 | 원본 행 전체 전달 | PRD 4.5·4.6·5.4의 정답 노출 방지 | `scripts/schema.py`, `scripts/validate.py`, `tests/test_questions.py` 변경. 예측 열 수 가정 오류(`results/failures/003`) 수정 후 전체 115개 통과 | 최종 문항 확정 전 재검사 |
| 2026-12-15 | U5a에서 `run_logged`가 전달한 대상 PID의 Windows 최대 작업 집합을 10 ms 간격으로 조회 | RSS 표본 최댓값 | PRD 5.3에 따라 부모·실행기 메모리 제외 | `scripts/benchmark.py`, `scripts/run_logged.py`, `tests/test_benchmark.py` 변경. 전체 126개 통과 | 모델 미실행, U5b는 실제 예비 로그 필요 |
| 2026-12-15 | U5b 파서 초안에서 sampler 토큰 수와 decode 실행 횟수를 구분 | 요청 길이로 대체 | PRD 5.3의 실제 처리량 유지 | `scripts/benchmark.py`, `tests/test_benchmark.py` 변경. b13304 소스 형식 기반 합성 테스트 포함 142개 통과 | `results/raw/`에 예비 로그 미확인. 기존 stderr.txt와 대조 전까지 U5b 미완료 |
| 2026-12-15 | U5b에서 b13304 단일 completion의 생성 수와 decode 평가 횟수 분리 | 요청 길이 대입 | 실제 sampler 누계에 입력도 포함 | 생성 수는 누계에서 입력을 뺀 후 decode 횟수와 교차 확인. 근거가 불충분하면 미확인 | 본 집계 제외 |
| 2026-12-15 | U5c에서 정밀도별 사전 워밍업 1회 후 회차마다 시작 순서를 한 칸씩 순환 | 고정 순서 | PRD 5.1의 워밍업 제외와 순서 순환 | `scripts/benchmark.py`, `scripts/pilot.py`, `tests/test_series.py` 변경. 임시 더미 18회 중 CSV 15행, 9개 검사 통과. 전체 157개 통과 | 본 실험 미실시 |
| 2026-12-15 | U6에서 답안 전체가 사전 지정 형식과 일치할 때만 추출 | 첫 문자 추출 | 복수 답·설명·무응답을 형식 오류로 구분 | `config/experiment.json`, `scripts/evaluate.py`, `scripts/benchmark.py`, `tests/test_evaluate.py` 변경. 샘플 CSV 90행, 전체 테스트 201개 통과 | 실모델 출력 형식은 미검증 |
| 2026-12-15 | U7에서 C는 실효 할당 칸 수, D는 마지막 n_past로 이론값 계산 | 요청 길이 대입 | 정렬과 마지막 미반영 토큰을 구분 | `scripts/kv_cache.py`, `tests/test_kv_cache.py` 추가. 더미 8조건과 손계산 검증, 전체 229개 통과 | 실제 C·D 미실시 |
| 2026-12-15 | U9는 Python에서 계획을 만들고 PowerShell에서 프로젝트 가상환경으로 호출 | 진입점별 구현 | PRD 4.10의 공통 실행 순서 유지 | 두 진입점에서 각각 8단계·전체·가산 포함 미리보기 검증. 전체 테스트 244개 통과 | 본 실험과 새 폴더 재현은 미실시 |
| 2026-12-15 | 본 실험 `v1-main`에서 prefill·decode 공통 8스레드, 원본 `7ae557604adf67be50417f59c2c2f167def9a775` 고정 | 4스레드 | Q8_0 예비 탐색과 사용자 확정 | `config/experiment.json`, `tests/test_schema.py` 갱신. HF 로컬 메타데이터 10건과 원본 해시 일치. 공유 임베딩을 포함한 safetensors 290개 텐서의 원소 합 494,032,768 | `v0-draft` 예비 자료는 집계 제외 |
| 2026-12-15 | U8은 실행별 해시와 설정 대조 후 `summary.json`에서 CSV·표·SVG 생성 | 개별 표마다 별도 집계 | PRD 4.5·5.6의 추적성과 원본 정밀도 유지 | `scripts/analyze.py`, `tests/test_analyze.py` 추가. 더미 14건 포함 전체 258개 통과 | 본 실험 자료 대조와 그림 육안 검토는 미실시 |
| 2026-12-15 | U10 두 Skill과 제출 검사 구현 | PDF 파서 새 의존성 | 기존 pdftotext로 쪽수와 한 줄 표를 추출하고 모호하면 수동 판정 | `scripts/validate.py submission --folder <폴더> --summary <U8 집계> --zip <압축본>` 검사. 신규 17건 포함 275개 통과 | 실물 제출본과 재현 확인 필요 |
| 2026-12-15 | 제작 시 유형별 앞 10개 본 후보, 뒤 2개 예비로 사전 배정 | 독립 풀이 후 선별 | 정오에 따른 선별 방지. 예비 중 각 유형 첫 문항으로 8토큰 형식만 시험 | 제작·풀이 맥락 분리. 사실 오류·복수 정답·모호성·선택지 중복만 탈락 사유로 기록 | 사용자 확인 전 hash 고정 금지 |

| 2026-12-15 | 독립 풀이 36건 모두 일치. L02 선택지에 이 학교를 명시한 후 독립 재검토 | 소속 범위 생략 | 다른 합창단과 구분 | 탈락 없음. 사용자 검토 후 본 문항 30개와 해시 확정 | 예비 6개 본 집계 제외 |
| 2026-12-15 | b13304 completion.cpp가 EOG에 덧붙이는 공백과 [end of text]를 엔진 출력 끝에서 한 번만 분리 | 종료 표시까지 답으로 채점 | 원응답과 허용 패턴 유지 | `format-06aec2f699c44a01a0a3657ec70f90ba` K11·M11·L11 재채점. A 두 건 허용, D. 20은 형식 오류. 전체 테스트 280개 통과 | 실측 전에 반영 |

## v1-main 본 실험

- `results/processed/run-3ebc97aa133442c68481bdc05ffd16f9/`에 실행 계획, 설정, 전원, 환경, 단계별 출력, CSV, 표와 그림 저장. U9 plan에서 기존 변환과 스레드 탐색을 재사용하고 execute 호출. 성능 회차 간 3초 대기. 시작 CPU 6.9%, 시작·종료 전원 연결 확인.
- CPU 전용 및 8스레드 명령과 로그 116건, 문항별 프롬프트·정답 대조 90건, 시작 전과 종료 후 입력 해시 7건씩 확인. 실험 중 코드에는 커밋 전 U6·U8 종료 표시 처리 변경이 포함됨.
- F32, Q8_0, Q4_K_M 순 형식 오류 8·12·26건. 모두 선택지 기호와 추가 텍스트를 출력했고 5건은 대체 문자를 포함했다. 사전 기준 그대로 오답 처리. C에서 128칸 요청은 실효 256칸, D 마지막 길이는 2047토큰. D 사용량은 이론값만 기록했다.

## Q8_0 스레드 예비 탐색

- U9 커밋 `5702214`에서 1·2·4·8스레드를 조건별 4회 측정했다. 각 조건은 각 실행 순서에 한 번씩 배치하고 실행 간 3초 대기했다. 매회 전원 연결을 확인했다. 16회 모두 CPU 전용, 입력 256토큰, 생성 128토큰, decode 127회이며 본 집계에서 제외한다.
- 8스레드의 decode 평균은 98.28 token/s, 표본표준편차는 1.93 token/s다. 4스레드는 79.51 ± 0.26 token/s였다. 8스레드 최저 96.74가 4스레드 최고 79.78보다 높아 세 정밀도의 prefill과 decode에 공통으로 8스레드를 권장한다. Q8_0 기준의 예비 비교로 다른 정밀도의 최적값은 미확인이다.
- 실행 ID와 집계는 `results/processed/thread_sweep_ceaeda36.json`에 보존했다. 사용자 승인 후 `config/experiment.json`에 8스레드를 반영했다.

## U9 통합 실행

- `.\.venv\Scripts\python.exe -B -m scripts.run_logged -- .\.venv\Scripts\python.exe -B run_all.py --dry-run` 또는 `.\run_all.ps1 --dry-run`으로 계획을 확인한다. 미리보기의 종료 코드 0은 계획 생성 성공을 뜻한다. 준비되지 않은 항목은 `NOT READY`로 표시하고 실제 실행은 시작 전에 중단한다.
- `--stage`는 setup, convert, threads, benchmark, evaluate, kv, analyze, validate 중 하나를 선택한다. 기존 변환 매니페스트가 있으면 실제 convert 단계는 GGUF 크기·해시를 검증한다. 스레드 탐색은 Q8_0 1·2·4·8개이며 설정을 자동 수정하지 않는다.
- 전체 실행은 `results/processed/run-<UUID>/`에 설정 사본과 계획을 보존한다. 단독 analyze·validate의 `--input-dir`에는 동일 버전의 실험 결과 경로를 지정한다. U8은 `--input-dir` 및 `--output-dir`, 선택 U11은 `--output` 연결을 예정한다. `--with-sd`는 전체 실행에만 추가한다.
- 샌드박스 PowerShell 권한 오류는 `results/failures/004/`에 보존했다. 실행 정책 변경 없이 승인된 환경에서 재검증했다.

## U7 KV 이론과 더미 검증

- 원본 `models/qwen2.5-0.5b-instruct-hf/config.json`에서 24층, KV head 2개, head 차원 896 ÷ 14 = 64를 확인했다. 실험 설정의 KV f16으로 계산하면 토큰당 2 × 24 × 2 × 64 × 2 = 12,288 B = 12 KiB다. 128·512·1,024·2,048토큰의 이론값은 1.5·6·12·24 MiB다.
- `scripts.kv_cache`는 기본적으로 계획만 출력한다. Q8_0, 단일 시퀀스, 배치·마이크로배치 1, CPU 전용이다. C는 16토큰 입력과 16토큰 생성으로 고정한다. 예약량 관측은 CPU KV 버퍼의 반올림된 MiB 로그를 바이트로 환산한다.
- D는 컨텍스트 2,048에서 동일 입력의 생성 경로를 길이별로 다시 실행하고 출력 접두부를 대조한다. 마지막 미반영 토큰을 고려해 목표보다 한 토큰 더 요청하되 입력과 생성의 합은 2,048로 제한한다. 목표 미달은 그대로 기록한다. 사용 바이트 직접 관측이 없으면 CSV 관측값을 비워 둔다.
- `results/processed/<batch_id>/kv_cache.csv`와 `results/raw/<run_id>/observation.json`을 연결한다. 후자는 목표 길이, 실제 길이, 프로세스 피크와 관측 방식을 구분한다. 더미의 128 요청→256칸 및 2,048 목표→2,047 저장은 검증 사례다. 실측 로그와 호환성은 미확인이다.

## U6 샘플 응답 검증

- `scripts.evaluate --questions <문항.jsonl> --responses <응답.jsonl>`은 추론 없이 채점한다. 응답 한 줄의 필수 필드는 `question_id`, `precision`, `raw_response`다. 모든 문항·정밀도 조합이 한 번씩 있어야 한다. 무응답은 빈 문자열로 기록하고, 실행 실패 및 기록 누락은 채점에서 차단한다.
- 앞뒤 공백을 제거한 후 A~D 각각에 대해 `A`, `A.`, `(A)`, `답: A` 형식만 허용한다. 원문은 보존한다. `verdict`와 `format_error`는 불리언이고 형식 오류는 오답이며 F32 일치에서도 제외한다. 두 비율의 분모는 전체 문항 수다.
- 샘플 시험은 임시 폴더에서만 수행했다. 실제 평가 전 별도 예비 문항으로 8토큰 제한과 답안 형식을 확인하고 문항·설정·버전을 확정해야 한다. 실행 실패만 한 번 재시도한다.

## U5c 반복 측정

- `scripts.benchmark series` 기본 동작은 일정 미리보기다. 본 실행은 별도 승인과 설정 확정 후 진행한다. 초안의 미확정 스레드 수로는 시작하지 않는다.
- 정밀도별 사전 워밍업은 원자료만 남긴다. 각 측정은 새 프로세스에서 엔진 내장 워밍업을 유지해 프로세스 최대 작업 집합에 포함하고, 속도는 단계별 시간 로그에서 읽는다.
- 회차 사이 대기 초와 슬롯별 추가 시도 횟수는 각각 `--wait-s`, `--retries`로 지정하며 기본값은 모두 0이다. 재시도는 같은 회차·정밀도로 수행하고 실패·제외 행에 대체 실행 ID를 기록한다.
- `results/raw/<run_id>/`에 실행 근거를, `results/processed/<batch_id>/`에 설정 사본과 `measurements.csv`를 보존한다. U5c 검증은 임시 폴더에서만 수행했다.

## U5b Q8_0 예비 실행

- 원본 `results/raw/pilot-u5b-c0e0e8aa95df45788d3b2a39da7bc655/`에서 CPU 전용 4스레드 1회, 종료 코드 0. 모델·실행 파일·프롬프트·설정 해시 4개 일치. 4스레드는 예비 조건이다.
- 실측은 prefill 256토큰 / 620.69 ms, decode 127회 / 1609.04 ms, Windows 최대 작업 집합 652,886,016 B다. 재계산한 412.44 및 78.93 token/s가 로그와 일치했다. 생성 수는 384 − 256 = 128로 계산했다.
- `scripts/benchmark.py`와 `tests/test_benchmark.py`에 반영했다. `tests/fixtures/u5b_b13304_q8_0.txt`는 원본 stderr에서 발췌했고 파싱 결과가 원본과 일치했다. 전체 144개 통과.
- 명령의 seed는 42다. greedy 체인의 로그 값 4294967295는 b13304의 LLAMA_DEFAULT_SEED다. 로딩 중 토큰 128247의 제어 토큰 유형을 덮어쓴다는 경고가 있었다. 출력에 미친 영향은 미확인이다.

## U5a 더미 프로세스 검증

- 실측한 더미 최대 작업 집합은 추가 할당 0 B에서 20,439,040 B, 64 MiB에서 87,556,096 B였다. 두 실행의 차이는 67,117,056 B다. 모델 실측값에 포함하지 않는다.
- 64 MiB 실행에서 가상환경 실행기 PID는 16352, 더미 자체 보고 및 측정 대상 PID는 26028이었다. 더미가 보고한 최대 작업 집합과 외부 측정값은 일치했고 해제 후 RSS는 20,443,136 B였다.
- Windows의 `peak_wset`은 조회 시점까지의 최대값이다. 마지막 조회와 종료 사이의 증가분은 누락될 수 있다. `sampled_rss` 대체 방식은 조회 사이의 순간 피크도 놓칠 수 있다. 관측이 없으면 결측으로 처리한다.

## U4 문항 계약

- UTF-8 JSONL 한 줄에 `question_id`, `category`, `question`, `choices`, `correct_answer`, `rationale`을 기록한다. ID는 문자열, 선택지는 A~D를 키로 하는 문자열 객체, 정답은 문자 하나다.
- 기초 상식, 산술·수학, 논리 추론 각 10개가 최종 검사 대상이다. 산술·수학에만 `expression`을 추가한다. 200자 이내의 정수·소수와 괄호, 사칙연산을 사용하며 선택지는 단위 없는 정수·소수·분수로 쓴다. 질문과 수식의 대응은 사람이 검토한다.
- `schema.model_input`은 질문과 선택지만 반환한다. 선택 인자 `--inputs`로 이 두 필드만 담은 같은 순서의 JSONL을 대조한다. 실제 문항과 해시는 독립 풀이와 사용자 확인 전까지 확정하지 않는다.
- 최종 검사 명령은 `.\.venv\Scripts\python.exe -m scripts.run_logged -- .\.venv\Scripts\python.exe -m scripts.validate questions --jsonl data/questions.jsonl`이다.
