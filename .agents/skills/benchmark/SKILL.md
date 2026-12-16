---
name: benchmark
description: DL-Track2의 Qwen CPU 본 측정을 준비하고 실행별 근거를 검증한다. 사용자가 측정을 요청한 경우에만 추론한다.
---

# CPU 측정

프로젝트 루트에서 AGENTS.md와 PRD 4.5~4.6, 5절을 읽는다. 모든 명령은 PowerShell에서 다음과 같이 실행한다.

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.run_logged -- $py run_all.py --dry-run
~~~

1. 사용자 승인 범위와 전원 연결, CPU 유휴 상태, 여유 디스크, 새 출력 경로를 확인한다. 미리보기에서 NOT READY를 확인한다. 종료 코드 0만으로 준비 완료를 판단하지 않는다.
2. 위 명령의 두 번째 Python 뒤에 `-m scripts.validate questions --jsonl data/questions.jsonl`을 넣어 검사한다. 독립 풀이와 사용자 확정 기록을 확인한다. 확정 시점에 보관한 설정·문항·모델 해시 목록을 `-m scripts.validate hash --manifest <목록>`으로 대조한다. 경로 기준은 목록의 부모 폴더다. 변환 manifest의 files 배열은 별도 형식이므로 기존 manifest가 있는지 확인한 뒤 `run_all.py --stage convert`로 세 GGUF를 검증한다. 누락·불일치가 있으면 중단한다.
3. 설정의 CPU 전용 플래그, 리비전, 공통 스레드, 버전과 엔진 명령의 GPU 오프로딩 차단을 확인한다. CPU 예비 로그와 대조한다. GPU 사용, 조건 변경 또는 확인 불가 시 중단한다. 다른 버전의 결과를 섞지 않는다.
4. 승인된 단계만 실행한다. 성능은 `run_all.py --stage benchmark`로 정밀도별 워밍업 후 순환 측정한다. 전체 실행은 스레드 탐색까지 다시 하므로 범위를 확인한다. 측정 중에는 다른 작업을 하지 않는다.
5. 종료 후 새 실행 폴더의 measurements.csv와 experiment.json을 `-m scripts.validate perf --csv <CSV> --config <설정>`으로 검사한다. 실행별 run.json과 stderr.txt에서 CPU 사용, 토큰 수와 워밍업 제외를 대조한다. 실패·제외 이유와 대체 ID를 보존하고 원자료를 편집하지 않는다. 결과 경로와 미해결 항목을 보고한다. 원인 해석은 PRD 4.8에 따라 사용자 가설 기록 후 진행한다.
