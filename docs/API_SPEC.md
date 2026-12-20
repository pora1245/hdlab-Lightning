# 엔진 OpenAI API 출구 및 게이트웨이 계약 명세 (API Spec)

본 문서는 `hdlab-lightning` 엔진이 앞단 게이트웨이 및 OpenAI 호환 클라이언트에 제공해야 하는 **엔진 측 API 마감 기준**이다.
라우팅·과금·키별 제한·재시도/우회·모델 별칭·외부 보안 정책은 앞단 게이트웨이 영역이며, 엔진은 아래 4개 영역을 정확하고 누락 없이 책임진다.

---

## 1. OpenAI API 본체 호환성 (`/v1/chat/completions`, `/v1/completions`)
- **관대 파싱(Forward-Compatible Request Parsing)**: 표준 클라이언트·SDK가 보내는 미지원 선택 필드(`parallel_tool_calls`, `store`, `reasoning_effort`, `metadata`, `service_tier` 등) 때문에 `400`으로 거절하지 않고 무시한다(`deny_unknown_fields` 제거).
- **전 역할 배열형 메시지 지원**: `user`뿐 아니라 `system`·`developer`·`assistant`·`tool` 역할에서도 문자열과 배열형 `content`를 공통 수용한다.
- **추론(`reasoning_content`) 자동 분리**: 스트리밍(`delta.reasoning_content`)·비스트리밍(`message.reasoning_content`) 모두 `<think>...</think>` 사고 구간과 본문 `content`를 분리해 반환한다.
- **정식 멀티 툴 콜링**: `tools` 다수 전달 및 `tool_choice: "auto"` 시 첫 번째 툴 강제 호출을 금지하고, 모델의 자율 선택(일반 답변 vs 툴 선택 · 병렬 툴 호출)과 스트리밍 `delta.tool_calls` 조립을 지원한다.
- **라이브 비전 입력 연결**: 라이브 모델에서 `/v1/chat/completions` 이미지(`image_url`) 입력이 실제 비전 인코더와 연결되어 동작해야 한다.
- **범용 채팅 템플릿 렌더링**: 특정 템플릿(ChatML 등)에 고정하지 않고 모델 토크나이저의 `chat_template.jinja`를 공통 렌더링해 모든 모델이 동일 출구로 서빙되게 한다.
- **요청 크기 상한 설정화 & CORS**: 요청 본문 크기 상한을 설정 가능하게 열어 두고, 브라우저 클라이언트 연동을 위한 기본 CORS(`OPTIONS` 포함)를 지원한다.

---

## 2. 매 요청 응답 메타정보 (집계 · 관측 · 재시도 판단용)
- **정확한 토큰 수 4종 (`usage`, 스트리밍 `stream_options.include_usage` 포함)**:
  - `prompt_tokens` (전체 입력 토큰)
  - `prompt_tokens_details.cached_tokens` (KV 프리픽스 캐시 히트 토큰)
  - `completion_tokens` (전체 출력 토큰)
  - `completion_tokens_details.reasoning_tokens` (추론 `<think>` 토큰)
- **정확한 종료 사유 (`finish_reason`)**: `stop` · `length` · `tool_calls` · `abort` · `error`를 정확히 구분한다.
- **요청별 실측 성능 정보 (응답 필드 `timings` 또는 응답 헤더)**: 해당 요청의 `TTFT`, 프리필/디코드 속도(`tok/s`), 드래프터 제안·수락 토큰 수를 함께 제공한다.
- **읽을 수 있는 표준 문자열 에러명**: HTTP 상태 코드(`400`/`401`/`429`/`503`)는 HTTP 헤더에 두고, JSON 본문의 `error.code`에는 숫자 대신 **누구나 바로 해석 가능한 문자열 에러명**(`context_length_exceeded`, `model_not_found`, `capacity_exhausted`, `worker_unavailable`, `invalid_request`, `unsupported_modality` 등)과 구체적 수치/원인(`error.message`)을 반환한다.

---

## 3. 실시간 상태 · 수용 여력 · 모델 스펙 출구
- **상태 & 실시간 수용 여력 (`/health`, `/metrics`)**:
  - `ready` 여부 (모델 로딩/봉인 완료 전 트래픽 유입 차단)
  - 실시간 여력 3숫자: ① 남은 동시 슬롯 수, ② 남은 KV 캐시 여유율(%), ③ 현재 대기 요청 수
  - 생존 신호: 워커 세대 번호(`generation`) + 마지막 정상 처리 시각
- **모델 스펙 (`/v1/models`)**: 정확한 모델 ID, **최대 컨텍스트 길이(`max_model_len`)**, **최대 동시 슬롯 수**, 지원 기능(`vision`, `tools`, `reasoning`)을 반환해 게이트웨이가 설정 중복 없이 사전 검증·매칭할 수 있게 한다.

---

## 4. 게이트웨이 연동용 최소 제어 출구 2가지
- **진행 중 요청 즉시 취소**: HTTP 연결 중단(Cancel/Disconnect) 시 엔진이 즉시 해당 생성을 중단하고 슬롯과 KV를 반환한다.
- **안전 종료 (Drain)**: 모델 교체·재시작 시 신규 요청만 막고 진행 중인 요청을 완료한 뒤 VRAM을 깨끗하게 반납한다.
