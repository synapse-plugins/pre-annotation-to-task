# Agent Instructions

This document provides guidelines for AI agents working on this codebase.

## Version Management

The plugin version is defined in two files that **must be kept in sync**:

| File | Field | Example |
|------|-------|---------|
| `pyproject.toml` | `version` | `version = "2.0.0"` |
| `config.yaml` | `version` | `version: 2.0.0` |

### When Updating Version

1. Update both `pyproject.toml` and `config.yaml` simultaneously
2. Use semantic versioning (MAJOR.MINOR.PATCH)
3. Verify both files have matching versions before committing

### Version Check Command

```bash
grep -E "^version" pyproject.toml config.yaml
```

Expected output should show matching versions:
```
pyproject.toml:version = "2.0.0"
config.yaml:version: 2.0.0
```

## Project Structure

```
plugin/
├── to_task.py                    # Main ToTask action (do not modify class name, parent, or method signatures)
├── registry.py                   # Converter registry
├── inference_params_registry.py  # Inference params builder registry
├── converters/                   # Format-specific converters
│   ├── base.py                   # BaseConverter ABC
│   ├── yolo_converter.py
│   ├── coco_converter.py
│   ├── pascal_converter.py
│   ├── dm_v1_loader.py
│   └── dm_v2_converter.py
├── inference_params/             # Plugin code-specific inference params builders
│   ├── base.py                   # BaseInferenceParamsBuilder ABC
│   ├── default_builder.py        # DefaultInferenceParamsBuilder (pass-through)
│   └── yoloe_builder.py          # YOLOEInferenceParamsBuilder (visual prompt from XML)
└── utils/                        # Shared utilities
    ├── file_manager.py
    └── dm_v1_normalizer.py
```

## Constraints

The following elements in `to_task.py` are part of the Synapse SDK plugin template and **must not be modified**:

- Class name: `ToTask`
- Parent class: `ToTaskAction`
- Attribute: `action_name = "to_task"`
- Method signature: `convert_data_from_file()`
- Method signature: `convert_data_from_inference()`

## Log Messages (다국어)

로그 메시지는 `plugin/log_messages.py`에서 en/ko 다국어로 관리한다.

### 새 로그 메시지 추가 절차

1. `PreAnnotationLogMessageCode`에 enum 멤버 추가 (코드, LogLevel)
2. `register_log_messages()`에 `{'en': ..., 'ko': ...}` 메시지 등록
3. 코드에서 `self.ctx.log("code_lowercase", {data})` 호출

### 예시

```python
# 1. log_messages.py - enum 추가
INFERENCE_UNSUPPORTED_DATA_TYPE = ('INFERENCE_UNSUPPORTED_DATA_TYPE', LogLevel.ERROR)

# 2. log_messages.py - 메시지 등록
PreAnnotationLogMessageCode.INFERENCE_UNSUPPORTED_DATA_TYPE: {
    'en': 'Unsupported data_type: {data_type}',
    'ko': '지원하지 않는 data_type: {data_type}',
},

# 3. to_task.py - 호출
self.ctx.log("inference_unsupported_data_type", {"data_type": data_type})
```

### 주의사항

- `self.ctx.log()` 호출 시 코드는 **소문자 snake_case** 문자열 사용
- 메시지 내 `{변수명}`은 `self.ctx.log()` 두 번째 인자 dict 키와 일치해야 함

## Adding New Converters

1. Create converter class extending `BaseConverter` in `plugin/converters/`
2. Register in `plugin/registry.py`
3. Add UI option in `config.yaml` under `to_task.ui_schema`

## Adding New Inference Params Builders

플러그인 code별 커스텀 inference params를 구성하려면:

1. `plugin/inference_params/`에 `BaseInferenceParamsBuilder`를 상속하는 builder 클래스 생성
2. `build(base_payload, primary_file_url, primary_file_name, data_files, *, ...)` 메서드 구현
3. `plugin/inference_params/__init__.py`에 export 추가
4. `plugin/inference_params_registry.py`의 `_builders` dict에 code → builder class 등록

### 예시

```python
# 1. plugin/inference_params/my_builder.py
class MyInferenceParamsBuilder(BaseInferenceParamsBuilder):
    def build(self, base_payload, primary_file_url, primary_file_name,
              data_files, *, pre_processor_params=None,
              pre_processor_config=None, task_data=None):
        # 플러그인 전용 커스터마이징
        return base_payload

# 2. plugin/inference_params_registry.py
_builders: dict[str, Type[BaseInferenceParamsBuilder]] = {
    "my_code": MyInferenceParamsBuilder,
}
```

### 동작 방식

- `setup_inference_params`에서 `data_type` 기본 payload 구성 후, `code` 기반 builder로 커스터마이징
- 미등록 code → `DefaultInferenceParamsBuilder` 폴백 (base_payload 그대로 반환)
