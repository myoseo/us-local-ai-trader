# Ollama 0.40의 기존 Safetensors 등록 옵션 호환

Status: ready-for-agent
State: open
Date: 2026-11-01

15건 모델 비교 준비에서 `training.backend.import_model`이 사용하는 `ollama create ... -q q4_K_M` 형식을 현재 Ollama 0.40.13이 거부함을 확인했다. 실제 실패 로그는 `.scratch/dora-training/comparisons/20261101-170233-fifteen/ollama-create-unsupported-quantization.log`다. 원래 학습 결과나 모델 오류와 구별한다.

이번 사용자 지정 비교는 공식 llama.cpp b9012(commit 048a490f763708b84f186078559c0929ed3fcd9c)의 HF→GGUF 변환과 설치된 Ollama의 llama-quantize.exe로 Q4_K_M을 만든 뒤 비교 전용 이름으로 등록해 완료했다. Windows 양자화 도구에는 한국어 절대경로 대신 검증된 작업 폴더의 ASCII 상대 파일명을 전달했고 Modelfile의 줄바꿈을 LF로 고정해 운영 모델과 template가 바이트 단위로 같음을 확인했다.

일반 예약 경로의 `import_model`은 이번 비교 범위에서 수정하지 않았다. 향후 실제 후보 등록 전에 같은 버전의 CLI 호환 경로를 공통 구현하고, 기존의 평가 실패·어댑터/자료 해시·세 전담 비교·승격 관문을 보존하는 검증이 필요하다. 비교 전용 등록을 정식 승격 근거로 복사하지 않는다. 이번 후보 채택 판단과 별도의 유지보수 이슈다.
