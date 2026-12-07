# 02: 세 전담을 프로젝트 TOML 역할로 등록

Status: ready-for-agent
State: closed
Completed: 2026-10-30
Blocked by: 01

## 요청

기존 지침을 유지하고 세 전담의 이름·역할·지침 경로를 `.codex/agents/*.toml`에 추가한다.

## 완료 기준

- [x] 프로젝트 역할 파일 3개에 필수 name·description·developer_instructions를 작성한다.
- [x] 각 파일이 기존 전담 지침과 공통 보고 양식을 참조하고 모델·권한을 재정의하지 않는다.
- [x] 메인 호출 안내와 결정 기록에서 등록 역할을 연결한다.
- [x] TOML 파싱·필수 필드·중복 이름·참조 경로·공백 검사를 통과한다.
- [x] 이번 형식 검증과 이전 실제 전담 호출 검증의 범위를 구별한다.

## Comments

독립 TOML 역할 정의는 [공식 문서](https://learn.chatgpt.com/docs/agent-configuration/subagents)에 맞춘다. 이번 변경은 등록과 기존 지침 연결이며 분석 방법을 복제하지 않는다.

2026-10-30 KST: 세 역할 파일과 지침 참조 9개·문서 링크 18개를 확인했다. 기존 세 전담 실행과 이번 등록 파일 검증의 범위 및 현재 호출 도구의 역할 선택 항목 부재는 [검증 기록](../verification.md)에 남겼다.
