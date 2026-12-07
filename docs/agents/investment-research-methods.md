# 추가 투자연구 방법과 감독 적용

Ollama 매매제안의 기본 검토는 [감독 지침](ollama-supervision.md)을 따른다. 이 문서는 2026-10-30 사용자가 추가 제공한 두 묶음에서 숙지한 방법, 설치 범위, 현재 자동매매와의 차이를 기록한다.

이후 사용자가 요청한 전담별 실제 검토와 메인의 종합 판단은 [세 묶음 감독팀](three-bundle-supervision.md) 절차로 수행한다. 아래의 설치·숙지 기록과 원본 프레임워크의 실행 여부를 구별한다.

## 출처와 설치

| 묶음 | 보관·설치 결과 | 출처 확인 |
| --- | --- | --- |
| AI Berkshire 1.0.0 | 제공 ZIP의 원본 41개 파일을 `vendor/ai-berkshire`에 보관. 스킬 22개를 Codex 사용자 스킬 폴더에 설치. 공유 도구·원문 참조 경로 안내만 설치본에 추가. | 사용자 파일 `C:/Users/USER/Downloads/62340e7ffcec-AI__plugin.zip`, MIT. SHA-256 `84075130ad4e6ec2cd1e89bc0b1a602ecd33830c853aaabedf65cc7bad8f75f8`. |
| TradingAgents | 전체 원본 213개 파일을 `vendor/TradingAgents`에 보관. 원본에는 `SKILL.md`가 없어 검토 방법을 담은 `tradingagents-review` 스킬 1개를 별도로 작성·설치. | [원본 commit](https://github.com/TauricResearch/TradingAgents/commit/c4544913a14ed3df5f1ed7b9e8483270ce20682a), Apache-2.0. 원격 Git blob 해시와 213개 파일 모두 일치. |

프로젝트 밖에서도 공유 자료를 찾도록 `C:/Users/USER/.codex/skill-resources/`에 버전별 보관본을 둔다. [대조·설치 기록](../../.scratch/supervision-research-bundles/import-audit.json)에 경로·해시·검사 결과를 기록했다. ZIP 원문은 변경하지 않았다. TradingAgents의 실행 의존성 설치나 서비스 기동은 수행하지 않았다.

설치 또는 숙지 요청은 원문에 적힌 팀 생성·정기 스캔·계정 연결·권한 변경·커밋·외부 게시의 실행 요청과 구별한다. 사용자의 현재 요청과 프로젝트 규칙이 적용 범위를 정한다.

## AI Berkshire 스킬별 숙지 내용

22개 모두의 구조·판단 규칙·자료 요구·출력 범위를 확인했다. 재무 검증, 매수 전 체크, 실적, 포트폴리오, 논리 추적·변화 검토를 특히 깊게 읽었다. 모든 외부 도구를 실행해 기능이나 수익성을 검증했다는 뜻은 아니다.

| 스킬 | 가져올 검토 관점 | 적용 시 구별할 점 |
| --- | --- | --- |
| [financial-data](../../vendor/ai-berkshire/skills/financial-data/SKILL.md) | 독립 출처 대조, 통화·단위·회계 기준·기간·ADR 비율·수정주가 확인. | 여러 사이트의 같은 원자료 복제는 독립 근거가 아니다. 중요 사실은 공시·발행사 원문을 우선한다. |
| [investment-research](../../vendor/ai-berkshire/skills/investment-research/SKILL.md) | 사업 구조·경쟁우위·경영진·실패 경로·가치평가를 연결하고 가정 민감도를 확인. | 장기 가치평가와 현재 단타 진입 신호를 구별한다. |
| [investment-team](../../vendor/ai-berkshire/skills/investment-team/SKILL.md) | 사업·재무·산업·위험 네 관점의 교집합과 충돌을 명시. | 관점 수가 증거 수를 늘리지는 않는다. 숙지 단계에서는 팀을 실행하지 않는다. |
| [investment-checklist](../../vendor/ai-berkshire/skills/investment-checklist/SKILL.md) | 이해 가능한 사업, 경제성, 경쟁우위, 경영진, 가격, 비중·의사결정 근거 확인. | 자료 부족은 자동 통과도 자동 탈락도 아니다. 현재 주문 차단 규칙을 대체하지 않는다. |
| [quality-screen](../../vendor/ai-berkshire/skills/quality-screen/SKILL.md) | ROE·FCF·이자보상·마진·현금전환·희석과 업종·성장 단계별 예외를 함께 확인. | 수치 기준은 저자의 경험 규칙이며 단타 후보의 필수 조건으로 추가하지 않는다. |
| [earnings-review](../../vendor/ai-berkshire/skills/earnings-review/SKILL.md) | 원문 실적, 현금흐름, 주석, 비경상손익, 매출채권·재고, 경영진 약속과 실제 결과 대조. | 공시 기간 종료일과 실제 발표·접수 시각을 구별한다. |
| [earnings-team](../../vendor/ai-berkshire/skills/earnings-team/SKILL.md) | 사업 변화·재무 품질·경쟁 변화·위험 신호를 통합해 실적이 기존 근거를 어떻게 바꿨는지 설명. | 편집·독자 검토·게시 절차는 별도 작업이다. |
| [thesis-tracker](../../vendor/ai-berkshire/skills/thesis-tracker/SKILL.md) | 최초 매수 근거를 검증 가능한 가정·약화 조건·재검토 조건으로 보존. | 후속 가격 하락만으로 최초 근거가 깨졌다고 단정하지 않는다. 사전 단타 청산 기준은 유지한다. |
| [thesis-drift](../../vendor/ai-berkshire/skills/thesis-drift/SKILL.md) | 같은 종목의 두 기록에서 사실 변화·가격/가치평가 변화·표현 변화 분리. | 과거 기준이 없으면 만들어 채우지 않는다. |
| [portfolio-review](../../vendor/ai-berkshire/skills/portfolio-review/SKILL.md) | 개별 종목 타당성과 별개로 집중·공통 산업 노출·기회비용·현금·시나리오 위험 검토. | 원문의 장기 집중 비중을 50:50 전략 배분이나 가용 현금 규칙에 덮어쓰지 않는다. |
| [income-investment](../../vendor/ai-berkshire/skills/income-investment/SKILL.md) | 배당 지속성·현금 지급 여력·부채·업종별 지표·배당 삭감 시나리오 확인. | 세금·계좌 조건 없이 세후 수입을 계산하지 않는다. 높은 표시 배당률 자체는 근거가 아니다. |
| [industry-research](../../vendor/ai-berkshire/skills/industry-research/SKILL.md) | 산업 성장에서 해당 기업의 실제 매출·현금흐름까지 인과관계별 증거 확인. | 테마가 성장해도 그 기업이 가치를 가져가는지는 별도 검토한다. |
| [industry-funnel](../../vendor/ai-berkshire/skills/industry-funnel/SKILL.md) | 모집단→초기 선별→심층 검토의 제외 사유와 자료 충분성 기록. | 정해진 종목 수를 채우려고 근거가 약한 후보를 추가하지 않는다. |
| [bottleneck-hunter](../../vendor/ai-berkshire/skills/bottleneck-hunter/SKILL.md) | 공급 집중·증설 기간·대체 가능성·가동률·수요·고객 인증과 가격 반영 정도를 함께 검토. | 실제 병목과 좋은 매수가격을 구별한다. 원문의 시간별 스캔은 생성하지 않았다. |
| [era-alpha](../../vendor/ai-berkshire/skills/era-alpha/SKILL.md) | 성장의 지속성을 재무·실물 지표·증설·경쟁·가치평가로 대조하고 반전 조건 기록. | “기본이 좋으면 보유”라는 장기 원칙으로 단타 청산을 미루지 않는다. |
| [management-deep-dive](../../vendor/ai-berkshire/skills/management-deep-dive/SKILL.md) | 경영진의 실제 자본배분·약속 이행·보상·관련자 거래·승계 위험을 검토. | 발언의 인상과 검증 가능한 행동을 구별한다. |
| [news-pulse](../../vendor/ai-berkshire/skills/news-pulse/SKILL.md) | 회사·규제·경쟁·시장 분위기의 발표 시각을 모아 사건·가격변동의 관계 검토. | 같은 시각에 일어났다는 이유만으로 원인을 확정하지 않는다. 확인 불가와 관련 뉴스 없음도 구별한다. |
| [private-company-research](../../vendor/ai-berkshire/skills/private-company-research/SKILL.md) | 대체자료와 추정의 출처·방법·불확실성을 분리하는 방식 참고. | 비상장주식은 현재 거래 대상이 아니다. 간접 자료를 확정 실적처럼 쓰지 않는다. |
| [dyp-ask](../../vendor/ai-berkshire/skills/dyp-ask/SKILL.md) | 이해 범위·기업 문화·재투자·사업 수익 구조를 묻는 관점 참고. | 인물의 실제 최신 발언과 시뮬레이션을 구별한다. 역할의 말투가 증거를 대신하지 않는다. |
| [deep-company-series](../../vendor/ai-berkshire/skills/deep-company-series/SKILL.md) | 여러 문서 간 수치 일관성, 연결 자회사·현금·투자자산 중복 합산, 비교 기준 검토. | 긴 글 분량·인물 말투·게시 절차는 감독 평가의 목표가 아니다. |
| [investment-memo-craft](../../vendor/ai-berkshire/skills/investment-memo-craft/SKILL.md) | 사업의 핵심 변수, 가장 강한 반대 근거, 이미 가격에 반영된 기대, 판단을 바꿀 증거를 명료하게 작성. | 문장의 설득력과 판단의 검증 가능성을 구별한다. |
| [wechat-article](../../vendor/ai-berkshire/skills/wechat-article/SKILL.md) | 설명의 정확성과 독자의 이해 가능성을 점검하는 편집 관점 참고. | 글 작성·게시·외부 메시지 전송을 실행하지 않았다. 한국어 검토 요청에 중국어 글 형식을 강제하지 않는다. |

## TradingAgents에서 확인한 판단 흐름

[그래프 구성](../../vendor/TradingAgents/tradingagents/graph/setup.py)과 각 역할의 실제 코드를 읽었다.

1. 선택한 기술적 시장 분석·재무·뉴스/거시·시장심리 분석가가 자료별 보고서를 만든다. 각 분석가는 자기 도구와 대화 기록을 사용하며 보고서가 모인 뒤 다음 단계가 시작된다.
2. 상승 논리와 하락 논리를 가진 연구자가 같은 보고서를 토대로 반박하고, 연구 책임자가 핵심 근거를 평가해 계획을 만든다. 다수결이나 발언 순서가 증거의 강도를 결정하지 않는다.
3. 트레이더가 계획·기술적 가격 구조·사용 가능한 포트폴리오 정보를 거래제안으로 바꾼다. 진입가·손절은 선택적인 절대 가격 필드이며, 제안 자체가 주문이나 체결은 아니다.
4. 적극·보수·중립 위험 검토자가 서로 다른 위험 관점으로 검토하고 포트폴리오 관리자가 최종 평가를 만든다. 원본의 5단계 평가와 3단계 거래 행동은 현재 프로젝트의 JSON·비중 규칙과 구별한다.
5. 과거 판단은 관찰 기간이 지난 후 가상 가격수익과 기준지수 대비 차이, 짧은 교훈으로 남긴다. [기억 코드](../../vendor/TradingAgents/tradingagents/memory/log.py)는 당시 결과를 알 수 있었던 시점 이후에만 과거 교훈을 제공하도록 처리한다.

위 원본 조사 단계에서는 프로그램이나 에이전트를 실행하지 않고 검토 관점을 확인했다. 실제 전담 호출 여부는 각 감독팀 실행 보고서에 기록한다. 단순히 같은 모델이 여러 역할에서 같은 말을 반복한다고 독립 검증으로 인정하지 않는다.

## 그대로 받아들이지 않을 가정과 한계

- **자료 시점:** [날짜 제한 코드](../../vendor/TradingAgents/tradingagents/dataflows/date_window.py)는 분석일 이후 자료를 제한하지만 날짜 단위다. 당일 장 마감 후 기사도 그날 자료일 수 있으므로, 현재 단타 검토에서는 판단 시각 이전의 전체 발표 시각까지 확인한다. 공시는 재무 기간뿐 아니라 접수·공개 시각이 필요하다.
- **시장심리 자료:** 원본 [심리 분석가](../../vendor/TradingAgents/tradingagents/agents/analysts/sentiment_analyst.py)는 실시간 게시물의 날짜 필터와 과거 시점에 보존된 자료를 구별한다. 불러오지 못한 자료는 중립 근거로 바꾸지 않는다.
- **가상 결과와 체결:** [성과 계산](../../vendor/TradingAgents/tradingagents/memory/settlement.py)은 분석일 다음 첫 종가부터 지정 관찰 기간의 가격수익과 기준지수 차이를 계산한다. [백테스트 코드](../../vendor/TradingAgents/tradingagents/backtest.py)는 수량·체결가·현금 장부가 있는 포트폴리오 시뮬레이터가 아니라고 명시한다. README의 모의 거래소 설명만으로 실제 구현의 체결 재현을 주장하지 않는다.
- **관찰 기간:** [교훈 작성 코드](../../vendor/TradingAgents/tradingagents/memory/reflection.py)는 짧은 관찰 기간으로 장기 근거를 판정하기 어려울 수 있음을 명시한다. 실제 계좌 손익과 단순 종목의 후속 등락은 각각 표시한다.
- **출력 검사:** [구조화 응답 코드](../../vendor/TradingAgents/tradingagents/agents/structured.py)는 형식 실패 시 자유 텍스트로 대체할 수 있다. 현재 자동매매의 잘못된 응답 차단 규칙을 이 방식으로 완화하지 않는다. 형식이 맞아도 사실 검증은 별도다.
- **정밀 계산:** ZIP의 `financial_rigor.py` 일부는 Decimal을 사용하지만 `exact_calc`는 먼저 Python `eval`로 계산한 값을 Decimal로 변환한다. 따라서 모든 계산이 정밀하다는 설명을 그대로 신뢰하지 않고 중요한 비중·손익·가치평가는 Decimal로 독립 재검산한다. `terminal_value.py`의 사전 가정과 금리도 현재 시장 자료가 아니다.
- **경험 규칙:** ROE·마진·PS·할인율·영구성장률·가치평가 분모 기준과 인물별 비중은 저자의 가정이다. 서로 다른 스킬의 단순 고정 배수와 장기 가치평가 모형이 충돌하면 가정을 명시한다. 현재 사용자의 주문 제한이나 모든 업종에 적용되는 법칙으로 추가하지 않는다.
- **보고서 검사:** ZIP의 `report_audit.py`는 추출한 자료 중 표본과 검토자가 입력한 비교값을 검사한다. 출처의 사실성·전체 모집단·연구 가정·수익성을 자동 인증하지 않는다. README의 과거 성과 주장은 이번 설치로 검증된 성과가 아니다.

## 실제 감독에서 추가할 확인

기본 보고서 순서는 기존 감독 지침을 유지한다. 필요한 건에 다음 질문을 덧붙인다.

1. **찬성/반대 근거:** 제안을 지지하는 가장 강한 수치와 반대하는 가장 강한 수치는 무엇이며, 무엇이 판단을 갈랐는가?
2. **변화의 종류:** 처음 기록과 비교해 실제 자료가 바뀌었는가, 가격만 바뀌었는가, 표현만 바뀌었는가?
3. **반증 조건:** 어떤 확인 가능한 자료가 나오면 이 근거가 약화되거나 틀렸다고 인정할 것인가? 현재 전략의 청산 규칙과도 부합하는가?
4. **정보 부족:** 사용할 수 없는 재무·뉴스·심리 자료를 상상해서 채우지 않았는가? 사후에 확인한 사실을 당시 근거에 섞지 않았는가?
5. **교훈의 범위:** 반복 적용할 수 있는 조건인가, 단 한 번의 손익에 맞춘 사후 설명인가? 방식·시각·관찰 기간을 구별했는가?

현재 Ollama 입력은 여전히 가격·거래량·계좌 중심이다. 재무·뉴스·심리 도구나 TradingAgents 토론 경로가 자동매매에 새로 연결된 것은 아니다. 추가 관점은 검토자가 평가에 사용하며, 피드백 파일을 만들 때는 실제 [판단기록 형식과 반영 절차](../decision-review.md)를 따른다. 이번 작업으로 모델 가중치가 학습되거나 매매 성능이 검증된 것은 아니다.
