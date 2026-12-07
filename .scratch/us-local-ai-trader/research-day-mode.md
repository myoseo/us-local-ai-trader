# 단타 모드 사실 조사

확인일: 2026-10-29 (Asia/Seoul). 계좌·인증·주문 API를 호출하거나 외부 스크립트를 실행하지 않고 공개 공식 명세와 지정된 소스만 읽었다.

기준: 캐시 `reference/openapi.json` 및 공개 최신 토스 명세는 모두 v1.2.28이다. 이번에 확인한 candles/cancel/commissions/sellable-quantity 경로와 Candle/OrderOperationResponse/Commission/SellableQuantityResponse 스키마는 두 자료가 동일했다. 과거 전체 버전과의 호환성을 검증한 것은 아니다. [공식 OpenAPI](https://openapi.tossinvest.com/openapi-docs/latest/openapi.json)

## 1. Toss 분봉 수집과 시각

- `GET /api/v1/candles`는 `interval=1m|1d`, `count` 최대 200이며 **최신순**이다. `before`는 ISO8601의 **포함 상한**이고 다음 요청에는 `nextBefore`를 그대로 전달한다. 오프셋 `+`는 URL에서 `%2B`로 인코딩한다. `nextBefore=null`은 마지막 페이지다. [공식 candles 명세](https://openapi.tossinvest.com/openapi-docs/latest/openapi.json#/paths/~1api~1v1~1candles)
- Toss 1분봉 `timestamp`는 **봉 종료 시각**, 집계 구간은 `[timestamp - 1분, timestamp)`다. 5분봉을 직접 제공하는 interval은 없다. [공식 Candle 모델](https://openapi.tossinvest.com/openapi-docs/latest/api-reference/Models/Candle.md)
- 진행 중인 봉은 조회 시점에 따라 달라질 수 있다. 미국 1분봉은 무체결 분을 만들지 않는다. 미국 1분봉 과거 제공은 2021-12-01 이후이며 늦게 보고된 체결로 과거 값도 바뀔 수 있다. 따라서 시간상 마감된 봉도 영구 불변이라고 간주할 수 없다. [공식 FAQ](https://openapi.tossinvest.com/openapi-docs/faq.md)

다음은 위 계약에서 도출한 **구현 방침**이다. 공식 서버의 추가 동작 보장이 아니다.

1. 미국 정규장 start/end를 달력 API로 얻고 상한을 `min(현재시각, 정규장 종료)`로 제한한다. 종료 timestamp 기준 정규장 봉은 `start < timestamp <= end`로 고른다. [공식 미국 장 운영 조회](https://openapi.tossinvest.com/openapi-docs/latest/api-reference/Apis/MarketInfoApi.md#getUsMarketCalendar)
2. 390분 정규장 전체는 단일 200봉 요청에 들어가지 않는다. 개장 시각까지 페이지를 거슬러 수집한다. 2페이지는 조밀한 데이터의 대략적인 규모이며 페이지 수를 고정하는 종료 조건으로 쓰지 않는다. 휴장·조기종료·무체결 분도 별도로 처리한다.
3. 포함 상한 때문에 페이지 경계 timestamp가 겹칠 수 있다. `(symbol, timestamp)`로 중복을 제거하고, cursor 반복·새로운 과거 시각이 없는 페이지를 감지해 중단/오류 처리한다. 응답 배열 순서 그대로 지표를 계산하지 말고 병합 후 **오름차순** 정렬한다.
4. 5분봉은 정규장 시작에 맞춰 1분봉 5개를 묶는다. 예: 09:31~09:35 종료 봉이 09:30~09:35 구간이다. 완료된 구간만 신호에 사용하고, 빠진 분을 임의의 0거래량 봉으로 채워 ORB 신호를 만드는 정책은 도입하지 않는다.
5. OR 15분은 09:30~09:45의 고가/저가다. 5분봉 종가 돌파 전략의 최초 판단 가능 시각은 09:45~09:50 봉 종료인 09:50이다. source의 Yahoo 시작시각 규칙을 Toss 종료시각에 그대로 적용하면 한 봉 이상 밀린다.

## 2. 취소, 최종 상태, 부분체결

- 일반 주문 취소 응답 `result.orderId`는 **원주문과 다른 새 주문 식별자**다. 원주문 ID를 덮어쓰지 말고 요청 대상 ID와 응답 ID를 둘 다 보존해야 한다. [공식 OrderOperationResponse](https://openapi.tossinvest.com/openapi-docs/latest/api-reference/Models/OrderOperationResponse.md)
- `PENDING_CANCEL`은 취소 접수 후 대기이고, `CANCELED`가 취소 완료다. `CANCEL_REJECTED`는 별도 레코드로 생성되며 원주문은 이전 상태로 복귀한다. 취소 HTTP 200 하나만으로 원주문이 더는 체결될 수 없다고 처리할 근거는 부족하다. 이미 체결된 주문은 취소할 수 없다. [공식 주문/상태 스키마](https://openapi.tossinvest.com/openapi-docs/latest/openapi.json#/components/schemas/OrderStatus)
- 일부 체결 후 취소한 주문은 체결수량을 유지한 채 CLOSED 목록에 남는다. 체결결과는 주문별 누적 수량/평균가이며 개별 체결 로그가 아니다. [공식 주문 FAQ](https://openapi.tossinvest.com/openapi-docs/faq.md)
- **불명:** 취소 응답의 새 ID와 원주문의 최종 상태가 갱신되는 순서, 취소 후 매도가능수량이 반환되는 정확한 시각, 조회 API 사이의 동시 일관성은 명시되어 있지 않다. 보호매도를 취소한 직후 같은 수량을 새 매도로 제출해도 된다고 단정하지 않는다.
- 도출 방침: 원주문·취소 응답을 재조회하고 보유/체결/판매가능수량을 다시 동기화한 다음 새 주문을 판단한다. 부분체결분을 0으로 초기화하거나 취소 접수만으로 수량이 풀렸다고 가정하지 않는다. 판매가능수량이 부족하면 재시도/보류할 상태로 남긴다.

## 3. 수수료·판매가능수량 wire 형식

- `GET /api/v1/commissions`는 계좌 헤더를 받으며 `result`가 **배열**이다. 각 항목은 `marketCountry`, 문자열 decimal `commissionRate`, nullable `startDate/endDate`. US 행을 골라 사용하며, 비율 0.00015는 0.015%다. 예시 수수료율을 계좌의 실제 수수료로 고정하지 않는다. [공식 OrderInfo API](https://openapi.tossinvest.com/openapi-docs/latest/api-reference/Apis/OrderInfoApi.md#getCommissions), [공식 Commission 모델](https://openapi.tossinvest.com/openapi-docs/latest/api-reference/Models/Commission.md)
- `GET /api/v1/sellable-quantity?symbol=...`는 계좌 헤더를 받으며 `result`가 **객체**, `sellableQuantity`가 문자열 decimal이다. US는 소수점 수량일 수 있다. 보유수량과 판매가능수량을 같은 값으로 가정하지 않는다. [공식 OrderInfo API](https://openapi.tossinvest.com/openapi-docs/latest/api-reference/Apis/OrderInfoApi.md#getSellableQuantity), [공식 JSON 스키마](https://openapi.tossinvest.com/openapi-docs/latest/openapi.json#/components/schemas/SellableQuantityResponse)

## 4. 지정 소스 버전의 실제 전략 구현

대상 revision: `3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd`. 아래는 소스를 읽어 확인한 내용이며 해당 외부 프로그램을 실행하지 않았다.

- **entry.py ORB 구현 있음:** 기본 OR=15분, 기본 5분봉. Yahoo timestamp를 **시작시각**으로 취급하고 `시작+interval <= now`인 봉을 후보로 삼는다. live 데이터는 last-trade 시각/후속 봉/60초 유예 중 하나로 추가 확인한다. OR 이후 처음으로 **종가가 OR 고가보다 엄격히 큰** 완료 봉에서 신호가 난다. 꼬리 고가 돌파나 종가 동일은 신호가 아니다. 거래량 배수 필터는 선택형이다. [entry.py L408–524](https://github.com/Jakeschincariol/day-trader-skill/blob/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd/trader-entry/entry.py#L408-L524)
- **중요한 구현 차이:** entry.py는 OR 종료 시각 경과 및 OR 봉이 하나 이상 존재하는지를 확인하지만, OR 전체 슬롯이 모두 있는지는 강제하지 않는다. 반면 scanner의 `usable()`은 개장부터 cutoff까지 매 슬롯의 완전성을 확인한다. Toss 무체결 분을 고려해 이 차이를 그대로 복제하지 말고 프로젝트의 결측 정책을 명시해야 한다. [entry.py L482–496](https://github.com/Jakeschincariol/day-trader-skill/blob/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd/trader-entry/entry.py#L482-L496), [scan.py L584–619](https://github.com/Jakeschincariol/day-trader-skill/blob/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd/trader-scanner/scan.py#L584-L619)
- **scanner ORB 구현 있음:** 5분 그리드의 완료 봉만 정규장에서 고른다. 1차 종가 기반 선별 뒤 실제 OR 고가·저가로 확인하며 최종 조건은 종가 > OR 고가다. 기본 OR은 15분이고 첫 확인 가능 봉 종료는 09:50이다. [scan.py L622–675](https://github.com/Jakeschincariol/day-trader-skill/blob/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd/trader-scanner/scan.py#L622-L675), [기본 인자 L1060–1066](https://github.com/Jakeschincariol/day-trader-skill/blob/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd/trader-scanner/scan.py#L1060-L1066)
- **20일 closing breakout 구현 있음:** 미완료 당일 일봉을 제외하고, 최신 완료 종가를 그 이전 20개 종가의 최댓값과 비교한다. 엄격한 초과만 `breakout_20d` 태그다. OHLC의 20일 최고가를 돌파하는 규칙과는 다르다. scanner는 후보를 기록하며 이 조건 자체가 주문을 제출하지 않는다. [scan.py L498–529](https://github.com/Jakeschincariol/day-trader-skill/blob/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd/trader-scanner/scan.py#L498-L529), [후보 출력 L542–575](https://github.com/Jakeschincariol/day-trader-skill/blob/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd/trader-scanner/scan.py#L542-L575)

초기 단타 이식 범위는 봉 수집·정규장 시간 정렬·완료 봉 기반 ORB/일봉 후보 규칙으로 한정할 수 있다. 외부 프로그램의 수익성, 시장 전체 데이터 완전성, 취소 직후 수량 반환까지 검증된 것으로 확대 해석하지 않는다.
