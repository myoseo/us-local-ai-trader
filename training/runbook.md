# DoRA 학습 도구

운영 절차는 [학습 지침](../docs/agents/dora-training.md)을 따른다. 초기 일정은 한국시간 화요일~토요일 오후 10시이며 일요일·월요일은 예약 검토와 학습을 쉰다. 주 1회 전환에 임의의 통과 횟수를 적용하지 않는다.

## 설치와 범위

프로젝트 루트에서 PowerShell로 `training/setup.ps1`을 실행하면 별도 `.venv-dora`에 CUDA PyTorch·PEFT·bitsandbytes를 설치하고 작은 무작위 Qwen3로 실제 GPU 4비트 DoRA 학습·어댑터 갱신·병합을 확인한다. 거래 환경 `.venv`는 변경하지 않는다.

설정 원본은 [policy.toml](policy.toml)이다. Qwen3-8B·4비트 NF4·DoRA rank 8·q_proj/v_proj·배치 1·누적 4·최대 64 optimizer step 이내 자료 한 번 순회를 사용한다. 2026-11-01 사양에 맞춰 정한 상한은 **입력·정답 합계 3,072토큰**, 생성 **기본 512·긴 경우 최대 900토큰**이다. 채팅 템플릿·종료 토큰까지 실제 로컬 토크나이저로 센다. 현재 103건 중 99건은 원문 그대로 유지하고 긴 4건은 보류한다. 선정 자료의 실제 최대는 2,773토큰이다. 입력·정답을 잘라 쓰지 않으며 생성 한도보다 긴 정답도 보류한다. 생성 예산은 남은 전체 문맥 한도도 넘지 않는다. 생성이 한도에 걸려 잘리면 검사 실패다.

새 준비의 실제 길이·선정·보류 내역은 자료 폴더의 `training/token-budget.json`과 결과의 `token_summary`에서 확인한다. 이미 학습이 끝난 자료의 부분집합이면 다시 학습하지 않는다. `already_trained_data`가 기존 실행을 가리킬 때는 당시 `policy`와 새 `requested_policy`·`current_selection`을 구별한다. 기존 원본·정답·실행·모델은 보존하며 새 기준의 실측 GPU 속도·최고 메모리는 실제 실행 후 확인한다.

다음 회차는 호환되는 최신 완료 실행을 시작 어댑터로 고정한다. 이전 회차들에서 학습한 입력·정답 쌍을 빼고 나머지를 회차당 최대 학습 단계 안에서 처리한다. 이전 학습 입력을 제외한 시간순 평가 중 최근 최대 35건을 사용한다. 새 실행의 `manifest.json`과 `evaluation.json`에서 `parent`를 확인할 수 있다. 이어 학습의 기준 손실은 저장된 시작 어댑터로 계산한다. [이어 학습 결정](../docs/adr/0010-continue-dora-from-saved-adapter.md)

고정 원본의 embedding·출력층을 로드 당시 정밀도로 유지하고, 정답을 예측하는 위치에만 출력·손실을 계산한다. 평가 중 DoRA의 같은 행별 비율을 재사용하며 큰 행렬을 매 생성 토큰마다 다시 만들지 않는다. 작은 모델 검증과 실제 8B GPU 검증 범위는 [검증 기록](../.scratch/dora-training/verification.md)에 구별한다.

Flash Attention이 포함되지 않은 CUDA 환경에서는 KV를 확장한 뒤 fused efficient SDPA를 사용한다. attention 함수와 원래 causal·padding 마스크를 함께 등록해 수학적 GQA와 같은 동작을 유지한다. optimizer 갱신 사이에는 DoRA의 분모를 한 번 계산해 재사용하고 크기·방향 파라미터의 미분은 유지한다. 이 환경에서 효율 커널을 사용할 수 없으면 큰 math 커널로 조용히 전환하지 않고 오류로 확인한다.

## 명령

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m training.pipeline status
.\.venv\Scripts\python.exe -X utf8 -m training.pipeline prepare
.\.venv-dora\Scripts\python.exe -X utf8 -m training.pipeline self-test
.\.venv-dora\Scripts\python.exe -X utf8 -m training.pipeline train
.\.venv-dora\Scripts\python.exe -X utf8 -m training.pipeline evaluate --run-dir data/training/runs/<실행명>
.\.venv-dora\Scripts\python.exe -X utf8 -m training.pipeline import-model
.\.venv\Scripts\python.exe -X utf8 -m training.pipeline compare
.\.venv\Scripts\python.exe -X utf8 -m training.pipeline activate
~~~

기본 위치는 기존 `TRADER_DATA_DIR`를 사용한다. `--data-dir`로 별도 자료 위치, `--run-dir`로 기존 실행을 지정할 수 있다. `prepare`·`train`은 자료가 준비되지 않으면 대기 상태를 반환한다. `compare`는 모델 응답만 비교하며 매매 주기나 주문을 실행하지 않는다. `activate`는 메인 판정·세 전담 보고와 해시가 확인된 후보만 다음 프로그램 시작 모델로 선택한다.

이전 버전과 특정 피드백 묶음으로 수동 학습할 때는 `prepare --parent-run-dir <완료 실행 폴더> --review-report <검토 final.md>`로 시작 어댑터와 자료를 지정한다. 원본·피드백·검토 정답을 다시 검증한 뒤, 결과에 표시된 새 `--run-dir`로 학습한다.

입력 형식까지 바꾼 비교 실험은 실행에 `experiment`를 표시한다. 해당 가중치는 보존하고, 이어서 시험할 때 시작 어댑터를 명시적으로 지정한다.

## 결과

실행 중인 상태는 프로젝트 맨 위의 `학습 실시간 보기.cmd`를 열어 확인한다. 기준 평가·가중치 학습·학습 후 평가와 모델 선택 변경 기록을 약 5초마다 표시한다. 창을 닫아도 학습은 계속된다. 현재 실행처럼 평가 건별 로그가 없는 경우 사용 가능한 읽기 전용 프로파일러로 실제 건수를 확인하며, 확인할 수 없으면 세부 건수 미확인으로 표시한다. 이 창은 학습을 시작·중지·재시작하거나 모델을 바꾸지 않는다.

자료 폴더의 `training/targets/`는 검증한 정답, `training/runs/<해시>/`는 학습·평가 자료, 원본 revision, 어댑터, 평가와 모델 비교·채택 결과를 담는다. `latest.json`은 최근 준비 결과다. 준비 뒤 입력·원본·피드백·보고서가 바뀌면 이전 자료로 학습할 수 없다. 중복 실행은 락으로 막는다.

이번 회차에 학습할 새 정답이 없으면 `prepare`는 `already_trained_data`를 반환한다. 새로 준비한 실행의 시작 어댑터와 중단된 기존 실행의 체크포인트는 각각 보존한다.

`train`은 모델 파라미터를 학습한다. 기존 `us_trader feedback`은 다음 요청에 교훈을 전달한다. 두 경로를 병행할 수 있으며 기록에서 구별한다. 실제 자료가 없으면 현재 모델을 유지하며 자료를 모은다.

## 전원 종료 후 복구

프로젝트 맨 위의 `학습 이어하기.cmd`를 실행하면 마지막 실행의 저장된 복구 기록을 확인해 이어간다. 복구 기록이 없으면 새 학습을 임의로 시작하지 않는다. 이미 작업이 실행 중이면 중복 실행을 막는다.

`train --run-dir ...`은 해당 실행의 마지막 완료 optimizer 단계부터 재개한다. 매 단계 어댑터·optimizer·scaler·자료 순서·Python/PyTorch/CUDA 난수 상태를 저장한다. 단계 계산 중 꺼지면 마지막으로 저장한 단계 뒤의 계산만 다시 한다. 원본·정책·어댑터·체크포인트 해시가 다르면 재개를 거부한다. 완료된 학습 파일이 있으면 학습을 반복하지 않고 평가로 이어간다.

`evaluate --run-dir ...`은 저장된 학습 완료 어댑터의 평가만 실행한다. `recovery.json`에 보존한 손실 평가와 응답 생성 검사에서 완료한 건은 다시 계산하지 않는다. `evaluation.json`은 모든 검사가 끝난 뒤에만 생긴다. 부팅 후 명령 또는 예약 실행이 있어야 재개되며 PC 시작만으로 학습을 자동 실행하지 않는다.

종료한 PID가 남긴 락은 프로세스 종료가 확인된 경우에만 회수하고 살아 있는 프로세스의 락은 유지한다. 과거 버전에서 저장한 어댑터에 복구 근거가 없으면 재학습을 자동 시작하지 않는다. 현재 기존 실행의 저장 어댑터·21단계·학습 전후 NLL은 검증 후 보존했고 평가만 재개했다. 이 과거 학습 구간의 GPU 최고 메모리는 알 수 없으므로 재개된 평가의 최고치와 구별한다.

## 근거

- [PEFT DoRA](https://huggingface.co/docs/peft/package_reference/lora_variant_dora)
- [Windows CUDA bitsandbytes](https://huggingface.co/docs/bitsandbytes/installation)
- [Qwen3-8B 원본](https://huggingface.co/Qwen/Qwen3-8B)
- [Ollama 모델 가져오기](https://docs.ollama.com/import)
- [Codex 예약 작업](https://learn.chatgpt.com/docs/automations)
