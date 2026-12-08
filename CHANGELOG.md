# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Calendar Versioning](https://calver.org/) with the format `YYYY.Minor.Patch`.

## [Unreleased] - yyyy-mm-dd

## [2.4.15] - 2026-12-08

### Fixed
- 전처리기 플러그인 code 가 `lig-yoloe` 일 때도 yoloe 와 같은 방식으로 요청을 만듭니다. 데이터의 XML 박스를 visual prompt(`prompt_info`)로 넣습니다. LIG 서버는 LIG yoloe 를 `lig-yoloe` 로 따로 등록하는데, 종전에는 이 code 를 모르는 code 로 보고 `prompt_info` 없이 보내 전처리기가 입력 검증에서 거부했습니다.

## [2.4.14] - 2026-12-03

### Changed
- `synapse-sdk` 의존성 `2026.2.44` → `2026.2.49`. 모델을 아직 올리지 않은 전처리기(Serve 앱)는 요청 하나로 모델을 올린 뒤 나머지를 보냅니다. 종전에는 첫 요청이 모델을 올리는 동안(paddleocr-vl 약 3분) 보낸 작업이 15초 만에 `inference_timeout` 으로 실패했습니다(staging project 605: 26건 중 16건). 동시 처리 한도가 1인 전처리기(yoloe)가 쉬고 있어도 "다른 요청을 처리 중"으로 300초 기다리다 실패하던 문제도 SDK 쪽에서 고쳐졌습니다(전처리기를 2026.2.49 로 다시 배포하면 적용, staging project 660). plugin 자체 코드는 무변경입니다(SYN-7680, synapse-sdk #523).

## [2.4.13] - 2026-12-02

### Changed
- `synapse-sdk` 의존성 `2026.2.42` → `2026.2.44`. Roboflow 처럼 0번 카테고리에 데이터셋 이름을 넣고 image·annotation id 를 0부터 매긴 COCO 정답(`schema_to_convert=coco`)이 등록됩니다. 종전에는 SDK COCO 모델이 id 0 을 거부해 전부 실패했습니다(SYN-8285, staging GT-001). plugin 자체 코드는 무변경입니다.

## [2.4.12] - 2026-12-01

### Changed
- `synapse-sdk` 의존성 `2026.2.41` → `2026.2.42`. worker-head 재시작 뒤 서빙 앱 복구가 앱이 뜨는 동안 기다리고, 응답하지 않는 앱을 복구된 것으로 보지 않습니다(SYN-7680). plugin 자체 코드는 무변경입니다.

## [2.4.11] - 2026-12-01

### Changed
- `synapse-sdk` 의존성 `2026.2.40` → `2026.2.41`. worker-head 재시작 같은 실제 상황에서 서빙 앱 복구가 동작합니다. health 에 응답한 적 있는 앱이 응답하지 않으면 사라진 것으로 보고 다시 배포하고, 클러스터 일시 장애는 작업을 실패시키지 않고 기다립니다(SYN-7680). plugin 자체 코드는 무변경입니다.

## [2.4.10] - 2026-12-01

### Changed
- `synapse-sdk` 의존성 `2026.2.39` → `2026.2.40`. 실행 중 서빙 앱이 사라지면(예: worker-head 재시작) 한 번 다시 배포하고 남은 작업을 이어서 처리하며, 다시 배포하지 못하면 남은 작업을 건너뛰고 `[serve_unavailable:app_unavailable]` 로 작업을 실패 처리합니다. 배포 실패 기준은 15분, 5분이 지나면 지연 안내를 남깁니다(SYN-7680). plugin 자체 코드는 무변경입니다.

## [2.4.9] - 2026-11-30

### Changed
- `synapse-sdk` 의존성 `2026.2.38` → `2026.2.39`. 요청한 서빙 앱 버전이 에이전트에 배포되어 있지 않으면 task 마다 실패하지 않고 상태 확인 단계에서 한 번에 `[serve_unavailable]` 로 실패하며, 배포 후 다시 시도하라는 안내(ko/en)를 남깁니다(SYN-7680). plugin 자체 코드는 무변경입니다.

## [2.4.8] - 2026-11-30

### Changed
- `synapse-sdk` 의존성 `2026.2.35` → `2026.2.38`. to_task 가 서빙 앱 상태를 60초 기준으로 다시 확인하고(2026.2.37), 에이전트 연결이 끊긴 서빙 앱을 '바쁨'으로 오래 기다리지 않고 바로 '연결 끊김' 메시지(ko/en)로 알립니다(2026.2.38, SYN-7680). plugin 자체 코드는 무변경입니다.
  - 확인: `pytest` 59 passed, `ruff` 통과(SDK 2026.2.38 설치 기준).

## [2.4.7] - 2026-11-30

### Changed
- `synapse-sdk` 의존성 `2026.2.32` → `2026.2.35`. to_task 가 추론 Serve App 을 호출하기 전에 health 를 확인하고, 앱이 배포 중이거나 포화 상태이면 기다리거나 재시도한 뒤 배포 문제와 추론 실패를 구분해 한국어/영어 메시지로 알립니다(SYN-7680, synapse-sdk #493). 이전 핀(`2026.2.32`)에는 이 동작이 없어 `Backend connection error` 로만 실패했습니다. plugin 자체 코드는 무변경입니다.
  - 확인: `pytest` 59 passed, `ruff` 통과(SDK 2026.2.35 설치 기준).

## [2.4.6] - 2026-11-29

### Fixed
- 2.4.5 의 staging 발행본(release 1019)이 잘못 패키징돼 실행 즉시 실패했다. 발행 CLI 가 작업 폴더의 `.venv` 안 SDK 예제 action 을 찾아 `config.yaml` 에 써 넣어 to_task 진입점이 `.venv...ToTaskAction` 으로 바뀌었다. 코드와 의존성(`synapse-sdk==2026.2.32`)은 2.4.5 와 같고, `.venv` 없는 깨끗한 checkout 에서 다시 발행한다.

## [2.4.5] - 2026-11-29

### Changed
- `synapse-sdk` 의존성 `2026.2.24` → `2026.2.32`. to_task 초기화가 파일 방식일 때만 데이터 컬렉션을 조회해, 연결 컬렉션에 역할이 없는 매니저의 AI 추론 등록이 initialize 에서 404/403 으로 실패하지 않는다(SYN-7681, synapse-sdk #486). plugin 자체 코드는 무변경.

## [2.4.4] - 2026-11-24

### Changed

- `synapse-sdk` 의존성 `2026.1.131` → `2026.2.24` (`requirements.txt`·`pyproject.toml`·`uv.lock`). agent 2026.3.x(Ray 2.59.1)와 같은 SDK 기준입니다. 플러그인 코드 변경은 없습니다.
  - 확인(staging, 11-24): `pytest` 59 passed, to_task inference(default_yolo 2.1.9) 와 file(yolo) 결과가 2.4.0 과 같음.

## [2.4.3] - 2026-11-24

### Changed

- 2.4.1·2.4.2(synapse-sdk 2026.2.24 업그레이드)를 되돌립니다. 코드·의존성은 **2.4.0 과 같습니다**(`synapse-sdk==2026.1.131`). staging 의 최신 버전이 2.4.2 로 올라가 있어, 2.4.0 내용을 더 높은 번호로 다시 publish 합니다.

## [2.4.0] - 2026-07-28

### Added

- [SYN-7346](https://datamaker.atlassian.net/browse/SYN-7346) `to_task` 의 `schema_to_convert` 라디오에 **`ke`(KE Timeseries / 시계열) 옵션** 추가 — Korean Air AIPilot 시계열 라벨 JSON(`{"labels":[{"class":..., "start_row":..., "end_row":...}]}`)을 DM schema v1 로 변환해 등록한다. **동작** — 신규 `plugin/converters/ke_converter.py` `KEConverter`(`ConverterRegistry` 에 `ke` 키로 등록)가 (1) 데이터 파일(KE 라벨 JSON)을 다운로드하고, (2) primary CSV 를 임시 파일로 받아 `timestamp` 컬럼으로 행→시각 인덱스를 만든 뒤(`build_timestamp_index`), (3) `convert_ke_to_v1` 로 `data_1` 키의 `time_range` v1 문서를 생성한다. 변환 본체는 SDK(`synapse_sdk.utils.converters.dm.ke`, 2026.1.131)에 있으며 플러그인은 파일 URL 배선만 담당한다. 선택적 `pre_processor_params` — `timestamp_column`(기본 `timestamp`), `media_key`(기본 `data_1`). 기존 스키마(yolo/coco/pascal/dm_schema_ver_1/dm_schema_ver_2/sonar/any) 경로는 무변경. **관계** — SYN-7340 `any`(검증 스킵 pass-through) 우회의 정식 대체: 본 옵션으로 KE 시계열도 DM v1 변환 + backend DM 검증 경로를 무손실로 탄다(SDK 의 v1↔v2 `time_range` 지원 [synapse-sdk#356](https://github.com/datamaker-kr/synapse-sdk/pull/356)·KE↔v1 컨버터 [#357](https://github.com/datamaker-kr/synapse-sdk/pull/357) 짝). 회귀 테스트 추가(`tests/converters/test_ke_converter.py` + `tests/test_registry.py` KE 등록 케이스).

### Changed

- `synapse-sdk` 의존성 `2026.1.130` → `2026.1.131` 업그레이드 (`requirements.txt` + `pyproject.toml`) — KE 시계열 라벨 ↔ DM v1 양방향 컨버터(`convert_ke_to_v1` / `convert_v1_to_ke` / `build_timestamp_index`, [synapse-sdk#357](https://github.com/datamaker-kr/synapse-sdk/pull/357), SYN-7346)가 포함된 릴리즈. `ke` 옵션 동작에 필수.
- `pyproject.toml` 의 `version` drift (`2.2.10`) 을 실제 릴리즈 버전 `2.4.0` 으로 정정.

## [2.3.1] - 2026-07-28

### Changed

- `synapse-sdk` 의존성 `2026.1.129` → `2026.1.130` 업그레이드 (`requirements.txt` + `pyproject.toml`) — DM v1↔v2 컨버터에 시계열(`time_range` / `data_N` 미디어) 지원이 추가된 릴리즈([SYN-7346](https://datamaker.atlassian.net/browse/SYN-7346), 에픽 SYN-6806). `to_task` 를 `schema_to_convert=dm_schema_ver_1`(또는 기본 검증 경로)로 실행해도 시계열 라벨(media key `data_1`, `tool: "time_range"`)이 `ValueError: Unknown media type: data_1` 없이 v2 로 변환·등록된다 — `any` 우회 없이 `dm_schema_v1` 경로로 시계열 처리 가능. 플러그인 코드 무변경(SDK 핀만 상향).

## [2.3.0] - 2026-07-22

### Added

- [SYN-7340](https://datamaker.atlassian.net/browse/SYN-7340) `to_task` 의 `schema_to_convert` ui_schema 라디오에 **`any` 옵션** 추가 — dm-schema-v1 로 표현되지 않는 임의 구조(예: 대한항공 AIPilot 시계열 라벨 `{"labels":[{"class":..., "start_row":..., "end_row":...}]}`, `annotations` 키 부재) 데이터를 등록 가능하게 한다. **동작**: (1) `create_context` 가 `pre_processor_params['schema_to_convert'] == 'any'` 를 top-level `context.params['schema'] = 'any'` 로 매핑 → SDK `AnnotateTaskDataStep` 이 backend 에 `?schema=any` 로 제출해 DM 스키마 검증을 스킵. (2) `convert_data_from_file` 가 `any` 인 경우 `ConverterRegistry` 를 거치지 않고 원본 데이터 파일 JSON 을 그대로 반환(pass-through — DM 변환/정규화 없음). 기존 스키마(yolo/coco/pascal/dm_schema_ver_1/dm_schema_ver_2) 경로는 무변경. 회귀 테스트 추가(`tests/test_schema_any.py` — create_context 매핑 2종 + pass-through 1종). 짝 변경: backend Task.schema 필드 + `?schema=` 분기(SYN-7340, synapse-backend #1731/#1732), sdk `to_task` `?schema=` 전송(synapse-sdk #354, `2026.1.129`).

### Changed

- `synapse-sdk` 의존성 `2026.1.125` → `2026.1.129` 업그레이드 (`requirements.txt` + `pyproject.toml`) — `to_task` 가 `?schema=` 쿼리 파라미터를 backend 에 전송하는 로직(SYN-7340)이 포함된 릴리즈. `any` 옵션이 실제로 backend DM 검증을 스킵하려면 본 SDK 버전이 필수다.

## [2.2.10] - 2026-07-14

### Changed
- `synapse-sdk` 의존성 `2026.1.120` → `2026.1.125` 업그레이드 — production 배포 대비 export/to_task 전 플러그인 SDK pin 일괄 정렬. plugin 자체 동작 / 입출력 무변경.
- `pyproject.toml` 의 SDK pin (`2026.1.118`) 을 requirements.txt 와 동일한 `2026.1.125` 로 정렬 (기존 drift 정정).
- `pyproject.toml` 의 `version` drift (`2.1.1`) 을 실제 릴리즈 버전 `2.2.10` 으로 정정.

## [2.2.9] - 2026-07-06

### Added

- `to_task` 추론 payload 빌더에 `audio` data_type 대응 **복원** — `data_type == "audio"` 인 pre-processor(STT: `stt-vibevoice`/`stt-whisper`, 추론 입력 필드 `audio_path`)에 대해 `{"audio_path": <primary_file_url>}` payload 를 생성한다. 기존 2.2.8 은 `image` 만 처리하고 그 외 data_type 은 `ValueError: Unsupported data_type` 을 던져 STT 프리어노테이션→task 흐름이 입력 단계에서 실패했다. 이 분기는 test 게시본 2.0.0~2.0.2 및 2.2.2 에 존재했으나 정본(canonical) repo 에는 머지된 적이 없고 2.2.3 이후 게시본에서 소실된 상태였다(orphaned). 정본 기준으로 재적용. 출력측은 SDK `DMV2ToV1Converter` 가 audio segmentation(`{"audios": [{"segmentation": [...]}]}`)을 제네릭 처리하고 default inference-params builder 는 pass-through 이므로, 입력 payload 분기 복원만으로 audio 전 경로가 성립한다. 회귀 방지 단위 테스트 추가(`tests/test_build_json_payload.py`).

## [2.2.8] - 2026-07-03

### Changed

- `synapse-sdk` 버전 업데이트 (`2026.1.118` → `2026.1.120`). 소스 변경 없음 — SDK pin 갱신 재릴리즈.

## [2.2.7] - 2026-07-01

### Fixed

- 재릴리즈(소스 변경 없음, 2.2.6 과 동일 소스). test env 의 2.2.6 release(id=342) 가 손상된 상태로 게시된 것을 복구하기 위한 버전 bump. 원인: 플러그인 디렉터리에 로컬 `.venv`(uv 테스트 산출물)가 있으면 `synapse plugin publish` 의 discovery 가 이를 스캔해 `config.yaml` 의 `actions` 를 `.venv` 내 SDK sample action(`to_task` → SDK base `ToTaskAction`, `download/convert/train/export` 주입)으로 덮어써 업로드한다(`.synapseignore`/`.gitignore` 는 archive 만 제외, discovery scan 은 무시 — SDK publish 버그). 동일버전 재게시가 400 이고 release DELETE 가 405(불가)라 2.2.7 로 bump. 게시 전 `.venv` 제거 + `--dry-run` 후 `config.yaml` 무변경 확인으로 재발 방지.

## [2.2.6] - 2026-07-01

### Added

- SAM3-SONAR inference params builder 추가 (`code: sam3-sonar`). SAM3-SONAR 은 exemplar(visual prompt) 검출로 YOLOE 와 입력 스키마(`prompt_info` visual)가 동일하여, `Sam3SonarInferenceParamsBuilder` 가 `YOLOEInferenceParamsBuilder` 를 상속해 XML GT bbox → visual prompt_info 구성 로직을 그대로 재사용한다. `InferenceParamsBuilderRegistry` 에 `sam3-sonar` 키로 등록.

### Changed

- `synapse-sdk` 버전 업데이트 (`2026.1.114` → `2026.1.118`).

## [2.2.5] - 2026-06-30

### Changed

- `synapse-sdk` 버전 업데이트 (`2026.1.112` → `2026.1.114`). to_task action 호환성 확인(플러그인 테스트 44 passed). 2026.1.114 는 to_task pre-processor 배포 feasibility 사전 검증·지연 진단 메시지(SYN-7244) 등 포함.

## [2.2.4] - 2026-06-30

### Changed

- 고정 batch_size(`_FIXED_BATCH_SIZE`=10)를 **FILE 방식에만** 적용한다. INFERENCE 방식은 더 이상 플러그인 고정값을 사용하지 않고, **pre-processor 의 `serve_options.batch.max_batch_size`(모델 serve capacity)** 를 따른다. `create_context` 가 `method == file` 일 때만 `batch_size` 를 주입하므로, INFERENCE 는 SDK `PrepareStep` 이 pre-processor config 로 배치 크기를 결정한다(미선언 시 순차).

## [2.2.3] - 2026-06-26

### Changed

- `synapse-sdk` 버전 업데이트 (`2026.1.105` → `2026.1.112`, 최신 안정). to_task action 호환성 확인(플러그인 테스트 42 passed). 중간 변경은 주로 export 관련(SYN-7228/7229 등)으로 to_task 동작에는 영향 없음.

## [2.2.2] - 2026-06-19

### Fixed

- 추론(INFERENCE) 실패 시 빈 결과로 작업 업데이트하여 발생하던 400 오류 수정 (SYN-7201). `convert_data_from_inference` 가 변환 결과의 `annotations` 가 비어있으면(추론 결과 없음) 예외를 발생시켜, 해당 작업을 추론 실패로 기록하고 task update(submit)를 건너뛴다. 기존엔 빈 annotations 를 그대로 submit 하여 백엔드가 `annotations.image_1` 을 필수로 요구해 400("이 필드는 필수 항목입니다.")이 발생했다. 메시지는 한/영 병기.

### Changed

- `synapse-sdk` 버전 업데이트 (`2026.1.104` → `2026.1.105`) — 추론(INFERENCE) 방식 명시적 `batch_size` 반영(추론 배치 미동작 수정) + 전처리기 빈/실패 응답 시 en/ko 메시지 실패 처리 (SYN-7201, [synapse-sdk#316](https://github.com/datamaker-kr/synapse-sdk/pull/316)) 포함.

## [2.2.1] - 2026-06-19

### Changed

- `to_task` 의 `batch_size` 를 **사용자에게 노출하지 않고 코드로 `10` 고정**한다 (SYN-7198). `config.yaml` ui_schema 에서 `batch_size` 필드를 제거하고, `ToTask.create_context()` 에서 `context.params['batch_size'] = 10` 으로 주입한다. SDK `PrepareStep` 이 이를 읽어 FILE 배치 윈도우(크기 10)를 활성화한다. frontend 의 hidden 필드 제출 여부에 의존하지 않는다.
- `synapse-sdk` 버전 업데이트 (`2026.1.103` → `2026.1.104`) — `to_task` 처리 방식(배치/순차)·처리 계획 message log (SYN-7198, [synapse-sdk#315](https://github.com/datamaker-kr/synapse-sdk/pull/315)) 포함.

## [2.2.0] - 2026-06-18

### Added

- `to_task` 액션에 `batch_size` UI 필드 추가 — `> 1` 이면 파일 변환을 배치 윈도우 단위로 병렬 처리한다(순수 FILE 변환 잡 배치화, 기본 `1` 순차). 값은 `pre_processor_params.batch_size` 로 전달되어 SDK `PrepareStep` 이 `context.batch_size` 로 반영한다. synapse-sdk 의 FILE 모드 명시적 `batch_size` 레버(SYN-7006 후속, [synapse-sdk#314](https://github.com/datamaker-kr/synapse-sdk/pull/314)) 와 연동.

### Changed

- `synapse-sdk` 버전 업데이트 (`2026.1.101` → `2026.1.103`) — FILE 모드 명시적 `batch_size` 레버 포함.

## [2.1.1] - 2026-06-16

### Changed

- `synapse-sdk` 버전 업데이트 (`2026.1.100` → `2026.1.101`)

## [2.1.0] - 2026-06-16

### Added

- YOLOE inference params builder 추가 — `data_files` XML 파싱을 통한 visual prompt_info 구성 (`code: yoloe`)
- `BaseInferenceParamsBuilder`에 `file_manager` 의존성 주입 (BaseConverter 패턴 일관성)
- `InferenceParamsBuilderRegistry`에 `file_manager` 전달 지원
- inference params builder 다국어 로그 메시지 추가 (`INFERENCE_UNSUPPORTED_DATA_TYPE`, `INFERENCE_MISSING_REQUIRED_PARAMS`)
- `setup_inference_params` 2단계 payload 구성: data_type 레이어 + code 레이어 (Strategy Pattern)

### Changed

- `synapse-sdk` 버전 업데이트 (`2026.1.42` → `2026.1.100`)
