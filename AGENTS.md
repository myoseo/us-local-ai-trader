## Agent skills

### Issue tracker
작업과 명세는 로컬 Markdown으로 관리한다. `docs/agents/issue-tracker.md`를 읽는다.

### Triage labels
작업 상태는 `docs/agents/triage-labels.md`를 따른다.

### Domain docs
용어와 결정 기록은 단일 프로젝트 구조를 사용한다. `docs/agents/domain.md`를 읽는다.

### Ollama 감독
Ollama 매수·매도·보유 이유를 검토하거나 피드백을 작성할 때는 `docs/agents/ollama-supervision.md`를 읽고 당시 근거·규칙 준수·실제 체결·사후 결과를 구별한다.

### 세 묶음 전담 감독팀
매매제안 검토·종목 판단·피드백 작성은 `docs/agents/three-bundle-supervision.md`를 따라 day-trader·AI Berkshire·TradingAgents 전담 보조 에이전트를 하나씩 호출하고 메인이 종합한다. 실제 판단기록의 검토는 피드백 작성·검증·반영까지 기본으로 수행한다. 전담으로 호출된 에이전트는 지정된 묶음의 평가를 반환하고 추가 에이전트를 생성하지 않는다.

### DoRA 학습
매일 학습·학습 정답 작성·새 모델 평가·주간 전환은 `docs/agents/dora-training.md`를 따른다. 원래 입력과 검증된 정답을 연결하고 학습·이후 평가·모델 선택을 구별한다.
