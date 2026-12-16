---
name: verify-submission
description: DL-Track2 보고서 PDF, 측정표, AI 기록과 제출 ZIP을 과제 원문 및 PRD와 대조하여 제출 준비 여부를 점검한다.
---

# 제출 전 점검

AGENTS.md, ref/assignment.pdf와 PRD 4.5, 7, 9.1절을 읽는다. 검사 대상은 제출용 루트 폴더와 그 폴더를 압축한 ZIP이다. 원본을 수정하거나 외부에 제출하지 않는다.

1. 폴더 검사부터 실행한다. 집계 근거로 동일 버전의 U8 summary.json을 별도로 지정한다. 가산 실험을 포함했다면 --with-sd를 추가한다.

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.run_logged -- $py -m scripts.validate submission --folder $folder --summary $summary
~~~

2. 2-1의 CPU·RAM·README, 2-2의 세 정밀도와 평가 조건, 2-3의 KV 식·실측 대조·한계, 2-4의 질문·답변·확인·수정 및 실제 오류 또는 적용 곤란 사례 최소 2건을 확인한다. 가산 시 2-5의 해상도별 시간과 attention 비용을 확인한다. 정답·근거가 프롬프트로 들어가지 않았는지 확인한다.
3. 원자료 재집계와 표를 대조한다. 그림 포함 4쪽 이하, 문항 순서, 한글·표 잘림·축 단위를 렌더링해 확인한다. 텍스트 추출 실패나 수치 대응 불명은 사람이 대조한다.
4. 새 폴더에서 README 재현 증거를 확인한다. 실측 승인이 없으면 직접 실행하지 않고 미검증으로 기록한다. 위 검사에 --zip $archive를 추가해 압축본과 폴더를 대조한다. 개발용 설정·캐시·가중치·개인 경로·비밀값 노출을 확인한다.
5. 문항별 PASS / FAIL / MANUAL, 근거와 남은 조치를 보고한다. 종료 코드가 0이어도 필수 오류나 미확인 사항이 남으면 최종본으로 표시하지 않는다.
