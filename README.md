# pre-annotation-to-task-v2

A Synapse plugin that converts pre-annotation data from various formats (YOLO, COCO, Pascal VOC, DM Schema v1/v2) into task objects for human annotation workflows.

## Category

pre_annotation

## Architecture

### Project Structure

```
plugin/
├── to_task.py              # Main ToTask action class
├── registry.py             # Converter registry (schema → converter mapping)
├── converters/
│   ├── base.py             # BaseConverter abstract class
│   ├── yolo_converter.py   # YOLO format converter
│   ├── coco_converter.py   # COCO format converter
│   ├── pascal_converter.py # Pascal VOC format converter
│   ├── dm_v1_loader.py     # DM Schema v1 loader
│   └── dm_v2_converter.py  # DM Schema v2 converter
└── utils/
    ├── file_manager.py     # File download and temp directory management
    └── dm_v1_normalizer.py # DM v1 key normalization utilities
```

### Conversion Flow

```mermaid
flowchart TD
    Request[ToTask.convert_data_from_file] --> Params[Get schema_to_convert param]
    Params --> Registry[ConverterRegistry]
    Registry --> Decision{Schema Type}
    Decision -->|yolo| YOLO[YOLOConverter]
    Decision -->|coco| COCO[COCOConverter]
    Decision -->|pascal| Pascal[PascalConverter]
    Decision -->|dm_schema_ver_1| DMV1[DMV1Loader]
    Decision -->|dm_schema_ver_2| DMV2[DMV2Converter]

    YOLO --> FileManager[FileManager]
    COCO --> FileManager
    Pascal --> FileManager
    DMV1 --> Normalizer[DMV1Normalizer]
    DMV2 --> SDKConverter[DMV2ToV1Converter]

    FileManager --> Download[Download Files]
    Download --> SDKConvert[SDK Converter]
    SDKConvert --> SDKConverter
    Normalizer --> Output[DM v1 Format]
    SDKConverter --> Output

    style Request fill:#3b82f6,stroke:#1e40af,color:#ffffff
    style Params fill:#3b82f6,stroke:#1e40af,color:#ffffff
    style Registry fill:#8b5cf6,stroke:#7c3aed,color:#ffffff
    style Decision fill:#f59e0b,stroke:#d97706,color:#ffffff
    style YOLO fill:#06b6d4,stroke:#0891b2,color:#ffffff
    style COCO fill:#06b6d4,stroke:#0891b2,color:#ffffff
    style Pascal fill:#06b6d4,stroke:#0891b2,color:#ffffff
    style DMV1 fill:#06b6d4,stroke:#0891b2,color:#ffffff
    style DMV2 fill:#06b6d4,stroke:#0891b2,color:#ffffff
    style FileManager fill:#8b5cf6,stroke:#7c3aed,color:#ffffff
    style Normalizer fill:#8b5cf6,stroke:#7c3aed,color:#ffffff
    style Download fill:#3b82f6,stroke:#1e40af,color:#ffffff
    style SDKConvert fill:#3b82f6,stroke:#1e40af,color:#ffffff
    style SDKConverter fill:#3b82f6,stroke:#1e40af,color:#ffffff
    style Output fill:#10b981,stroke:#059669,color:#ffffff
```

### Class Diagram

```mermaid
classDiagram
    class ToTaskAction {
        <<abstract>>
        +action_name: str
        +context: ToTaskContext
        +convert_data_from_file()* dict
        +convert_data_from_inference()* dict
    }

    class ToTask {
        +action_name = "to_task"
        -_file_manager: FileManager
        +convert_data_from_file() dict
        +convert_data_from_inference() dict
    }

    class BaseConverter {
        <<abstract>>
        +file_manager: FileManager
        +convert()* dict
    }

    class YOLOConverter {
        +convert() dict
        -_parse_class_names() list
    }

    class COCOConverter {
        +convert() dict
    }

    class PascalConverter {
        +convert() dict
    }

    class DMV1Loader {
        +convert() dict
    }

    class DMV2Converter {
        +convert() dict
    }

    class ConverterRegistry {
        -_converters: dict
        +get_converter()$ BaseConverter
        +supported_schemas()$ list
    }

    class FileManager {
        +temp_context() Generator
        +download() Path
        +download_text() str
        +download_text_lines() list
        +download_json() Any
        -_cleanup() None
    }

    class DMV1Normalizer {
        +TARGET_KEYS: frozenset
        +normalize() dict
        -_normalize_keys() dict
    }

    ToTaskAction <|-- ToTask
    BaseConverter <|-- YOLOConverter
    BaseConverter <|-- COCOConverter
    BaseConverter <|-- PascalConverter
    BaseConverter <|-- DMV1Loader
    BaseConverter <|-- DMV2Converter

    ToTask --> ConverterRegistry : uses
    ToTask --> FileManager : owns
    ConverterRegistry --> BaseConverter : creates
    BaseConverter --> FileManager : uses
    DMV1Loader --> DMV1Normalizer : uses
```

## Supported Formats

| Format | Schema Key | Description |
|--------|------------|-------------|
| YOLO | `yolo` | YOLO annotation format (requires `yolo_class_names` param) |
| COCO | `coco` | COCO JSON annotation format |
| Pascal VOC | `pascal` | Pascal VOC XML annotation format |
| DM Schema v1 | `dm_schema_ver_1` | Direct load with key normalization |
| DM Schema v2 | `dm_schema_ver_2` | Converts to DM v1 format |

## Installation

```bash
uv sync
```

## Development

```bash
# Run locally
synapse run <action_name>
```

## Publishing

```bash
synapse plugin publish
```

## Extending

To add a new annotation format:

1. Create a new converter in `plugin/converters/`:

```python
from .base import BaseConverter

class NewFormatConverter(BaseConverter):
    def convert(self, primary_file_url, primary_file_original_name,
                data_file_url, data_file_original_name, params) -> dict:
        # Implementation here
        pass
```

2. Register it in `plugin/registry.py`:

```python
from .converters.new_format_converter import NewFormatConverter

class ConverterRegistry:
    _converters = {
        # ... existing converters
        "new_format": NewFormatConverter,
    }
```

3. Update `config.yaml` to add the new format option to the UI schema.
