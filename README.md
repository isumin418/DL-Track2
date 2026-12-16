# 트랙 2 · Qwen2.5-0.5B-Instruct의 CPU 정밀도 비교

**2415070 이수민** · 실험 버전 v1-main · 필수 문항 2-1~2-4

보고서는 [report.pdf](report.pdf), 측정표는 [results/table.md](results/table.md), AI 검증 기록은 [ai_log.md](ai_log.md)에서 확인할 수 있다. ZIP을 짧은 경로에 풀고 이 README가 있는 폴더에서 Windows PowerShell을 연다. 모든 코드 블록은 같은 창에서 순서대로 실행한다. 별도 AI 도구는 필요 없다.

## 1. 기존 결과 확인

Windows 11 x64, Python 3.13 x64와 Python Launcher를 사용한다. 원 실험은 Python 3.13.12, Intel Core Ultra 5 226V, 설치 RAM 16 GiB, Windows 인식 15.57 GiB였다. 다른 운영체제에서는 실행 파일명과 피크 메모리 측정 방식이 달라 동일 환경 재현을 확인하지 않았다.

~~~powershell
$ErrorActionPreference = 'Stop'
py -3.13 -m venv .venv
if ($LASTEXITCODE) { throw 'Python 3.13 venv 생성 실패' }
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
function Invoke-TrackCommand {
    & $py -B -X utf8 -m scripts.run_logged -- @args
    if ($LASTEXITCODE) { throw "종료 코드 $LASTEXITCODE, results/failures 확인" }
}
Invoke-TrackCommand $py -m pip install -r requirements.txt
Invoke-TrackCommand $py -B -X utf8 -m scripts.validate questions --jsonl data/questions.jsonl
Invoke-TrackCommand $py -B -X utf8 -m scripts.validate perf --csv results/measurements.csv --config results/experiment.json
Get-Content results/table.md -Encoding utf8
Invoke-TrackCommand $py -B -X utf8 -m scripts.posthoc --input-dir results
~~~

제출본의 results 폴더에서 아래 파일을 확인한다. 위 검사는 모델을 실행하지 않는다. 문항의 MANUAL은 상식 출처와 모호성을 사람이 확인하는 항목이다. 문항 36개를 정답 없이 독립 풀이하고 사용자 검토 후 30개를 고정했다.

| 파일 | 확인할 내용 |
|---|---|
| measurements.csv | 정밀도별 5회, 입력 256토큰 및 생성 128토큰, 시간과 처리율, 최대 작업 집합 |
| predictions.csv | 30문항 × 3종의 원응답, 추출값, 정답, 형식 오류 |
| kv_cache.csv, kv_summary.csv | C의 실효 용량과 D의 실제 저장 길이, 로그상 예약량과 이론 사용량 |
| summary.json, summary.csv, transitions.csv, figures/ | 수치의 출처, 평균·표본편차, 정답 전환과 그래프 |
| raw/ | 본 실험의 실행 ID별 로그와 설정. 제출 사본의 작업 폴더는 상대 경로로 표시했다. |
| environment.json, power.json, thread_sweep.json | CPU 환경, 시작·종료 전원 상태, 스레드 예비 탐색 |

### 사후 분석 재현

주 지표는 사전 고정한 네 가지 형식의 엄격 채점이다. 위 posthoc 명령은 predictions.csv에서 앞 공백을 제거한 첫 글자가 대문자 A~D이면 그 글자만 정답과 대조한다. 이후 설명이나 잘림은 무시하므로 모호한 응답도 인정될 수 있다. 기존 CSV는 수정하지 않는다. 첫 글자로 판정 가능한 응답은 90건 모두였다. 30문항에 대한 균등 추측의 기대 정답률 25%는 엄격한 출력 형식을 지키는 경우의 기준이다.

- 비교 지표는 [results/posthoc.json](results/posthoc.json)에 기록했다. Q8_0과 Q4_K_M의 평균 생성 속도 차이는 독립 표본 가정의 Welch 검정과 동일 회차를 짝지은 대응 검정으로 비교했다. 두 검정 모두 양측이며 소표본의 탐색적 분석이다. 원자료의 반복 번호순 차이는 11.26, 7.81, 1.40, 4.78, 7.63 token/s다.
- 파일 크기와 생성 속도의 곱은 파일 전체를 토큰마다 한 번 읽는다는 가정에 따른 값이다. [Intel 226V 사양](https://www.intel.com/content/www/us/en/products/sku/240960/intel-core-ultra-5-processor-226v-8m-cache-up-to-4-50-ghz/specifications.html)과 [200V 데이터시트의 Integrated LPDDR5x 표](https://cdrdv2-public.intel.com/829568/829568-004.pdf#page=145)에서 최대 8,533 MT/s와 16비트 8채널을 확인했다. 실제 장치의 순간 전송률이나 대역폭 포화도는 측정하지 않았다. 전원 연결은 시작과 종료 시점에 확인했고 전원 모드 명칭은 기록하지 않았다.
- Q4_K_M GGUF의 token_embd.weight는 896 × 151,936, 자료형 코드 8(Q8_0)이다. 다음 텐서와의 오프셋 차이는 144,643,072 B다. 제출된 [헤더 발췌](results/gguf_layout.json)에 자료형별 텐서 수와 근거를 남겼다.

## 2. 본 실험 재현 준비

원본과 변환 파일만 약 3.9 GB다. 두 가상환경, 패키지 캐시, 임시 파일까지 고려해 여유 공간 10 GB 이상을 권장한다. 설치와 다운로드에 인터넷이 필요하다. 변환용 Python을 측정용 환경과 분리한다.

### 2.1 llama.cpp b13304와 CPU 바이너리

[공식 릴리스](https://github.com/ggml-org/llama.cpp/releases/tag/b13304)의 Windows CPU x64 배포본과 같은 태그의 소스를 사용한다. 압축 파일의 SHA-256을 원 실험 사본과 비교한다. 아래는 빈 bin 폴더를 기준으로 한다. 이미 준비했다면 해시와 경로를 확인하고 압축 해제를 건너뛴다.

~~~powershell
New-Item -ItemType Directory -Path bin -Force | Out-Null
$repo = 'https://github.com/ggml-org/llama.cpp'
Invoke-TrackCommand curl.exe -fL "$repo/releases/download/b13304/llama-b13304-bin-win-cpu-x64.zip" -o bin/llama.zip
Invoke-TrackCommand curl.exe -fL "$repo/archive/refs/tags/b13304.zip" -o bin/llama-src.zip
if ((Get-FileHash bin/llama.zip).Hash -ne '8faafd3b3c02daf102bfcfba21714a6299b1d71511fea34f28cf6c262e90dead') { throw 'CPU ZIP 확인 필요' }
if ((Get-FileHash bin/llama-src.zip).Hash -ne '48fb6bbfa329b03c0069909860850072e2fe2945abcb4e065e7ad509d0bfd6b2') { throw '소스 ZIP 확인 필요' }
Expand-Archive bin/llama.zip -DestinationPath bin/llama-b13304
Expand-Archive bin/llama-src.zip -DestinationPath bin/llama-src-b13304
~~~

bin/llama-b13304 바로 아래에 llama-completion.exe, llama-quantize.exe와 DLL이 있어야 한다. 소스는 bin/llama-src-b13304/llama.cpp-b13304 안에 둔다. 해시가 다르면 태그와 배포 파일을 다시 확인한다.

### 2.2 모델 원본과 변환

[Qwen 공식 원본](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)의 리비전은 config/experiment.json에 고정했다. 아래 명령은 별도 환경에서 CPU용 PyTorch를 사용한다. convert_env_freeze.txt는 실제 변환 환경의 동결 목록이다.

~~~powershell
Invoke-TrackCommand $py -m venv .venv-convert
$conv = (Resolve-Path .\.venv-convert\Scripts\python.exe).Path
Invoke-TrackCommand $conv -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
Invoke-TrackCommand $conv -m pip install -r results/convert_env_freeze.txt
Invoke-TrackCommand $conv -X utf8 -c "import json,pathlib,huggingface_hub as h; c=json.loads(pathlib.Path('config/experiment.json').read_text(encoding='utf8')); h.snapshot_download(c['model_id'],revision=c['model_revision'],local_dir='models/qwen2.5-0.5b-instruct-hf')"
if ((Get-FileHash models/qwen2.5-0.5b-instruct-hf/model.safetensors).Hash -ne 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe') { throw '원본 가중치 확인 필요' }
Invoke-TrackCommand $py -B -X utf8 run_all.py --stage convert --dry-run
Invoke-TrackCommand $py -B -X utf8 run_all.py --stage convert
Invoke-TrackCommand $py -B -X utf8 -m scripts.validate hash --manifest data/reproduction.sha256.json
~~~

F32에서 Q8_0과 Q4_K_M을 각각 생성한다. 원 실험의 변환 기록은 results/reference_conversion.json이다. 새로 만든 results/processed/convert_manifest.json은 실행기가 사용한다. 명령 경로 표기가 달라질 수 있어 재현 검사는 변환 기록 파일 자체보다 실제 GGUF 3개, 실행 엔진, 문항, 설정의 바이트를 대조한다. 기존 변환 기록이 있으면 실행기는 GGUF를 검증하고 재사용한다. 기록 없이 파일만 남은 경우 깨끗한 폴더에서 다시 시작한다.

### 2.3 기존 측정에서 집계표와 그림 다시 만들기

모델·엔진을 위와 같이 준비하면 추론 없이 원자료의 해시와 실행 로그를 대조하고 표를 다시 만들 수 있다. 새 출력 경로를 지정한다.

~~~powershell
$dest = 'results/processed/recheck-' + [guid]::NewGuid().ToString('N')
Invoke-TrackCommand $py -B -X utf8 -m scripts.analyze --input-dir results --output-dir $dest
Get-Content "$dest/table.md" -Encoding utf8
~~~

## 3. 새 CPU 측정

전원을 연결하고 다른 작업을 멈춘다. 모델 실행 중에는 다른 벤치마크를 병행하지 않는다. 미리보기의 NOT READY 항목을 먼저 해소한다. 미리보기 종료 코드가 0이어도 입력이 누락될 수 있다.

~~~powershell
Invoke-TrackCommand $py -B -X utf8 run_all.py --dry-run --wait-s 3
Invoke-TrackCommand $py -B -X utf8 -m scripts.pilot --threads 8 --execute
~~~

예비 실행의 results/raw 하위 run.json과 stderr.txt에서 CPU 사용과 8스레드, GPU 레이어 0개를 확인한다. 이후 아래 명령 하나로 환경 확인, GGUF 검증, 스레드 예비 실행, 성능, 정확도, KV 실험, 분석과 검사를 수행한다.

~~~powershell
Invoke-TrackCommand $py -B -X utf8 run_all.py --wait-s 3
~~~

- 실행 첫 줄의 results/processed/run-… 폴더에 새 결과가 저장된다. 실패하면 results/failures의 번호별 로그를 확인한다. 원본 결과를 덮어쓰지 않는다.
- 전체 실행은 1·2·4·8스레드 예비 실행을 각각 한 번 더 수행한다. 제출한 본 실험에서는 별도로 완료한 조건당 4회 탐색을 재사용했다. 두 경우 모두 본 측정은 8스레드로 고정한다. 예비 결과는 본 집계에 섞이지 않는다.
- 성능은 정밀도별 워밍업 1회 후 순환 5회, 회차 사이 3초 대기다. 첫 생성 토큰은 입력 처리에서 나오므로 생성 128토큰에 엔진의 Decode 계산은 127회다. 속도는 로그의 단계별 처리율을 평균한다. 최대 메모리는 5회 피크의 최댓값이다.
- 정확도는 정답과 근거를 제외한 질문과 선택지로 매번 새 프로세스를 시작한다. 네 허용 형식과 최대 8토큰을 유지한다. 엔진의 종료 표시만 분리하고 추가 설명이 있는 응답은 오답이다.
- KV 실험은 Q8_0, 단일 시퀀스, F16으로 수행한다. 128칸 요청의 실효 용량과 2,048토큰 목표의 실제 저장 길이는 로그에서 확인한다. 실제 점유량이 관측되지 않으면 이론값과 구분한다.
- 비교 기준은 성능 15행, 예측 90행, KV 8행이다. 실행 ID, 전원 상태, 메모리 피크와 처리 시간은 달라질 수 있다. 해시·토큰 수·실험 조건이 다르면 결과를 합치지 않는다.

보고서의 측정표는 results/table.md에서 확인한다. 보고서와 AI 기록은 제출 당시 측정에 해당한다. 선택 문항 2-5는 이번 제출 범위에서 제외했다.
