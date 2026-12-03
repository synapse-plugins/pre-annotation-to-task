"""Log message codes for pre-annotation-to-task plugin."""

from __future__ import annotations

from synapse_sdk.plugins.log_messages import LogMessageCode, register_log_messages
from synapse_sdk.plugins.models.logger import LogLevel


class PreAnnotationLogMessageCode(LogMessageCode):
    """Log message codes for pre-annotation conversion workflows."""

    # Conversion - File method
    CONVERSION_FILE_STARTED = ('CONVERSION_FILE_STARTED', LogLevel.INFO)
    CONVERSION_FILE_SCHEMA_DETECTED = ('CONVERSION_FILE_SCHEMA_DETECTED', LogLevel.INFO)
    CONVERSION_FILE_COMPLETED = ('CONVERSION_FILE_COMPLETED', LogLevel.SUCCESS)
    CONVERSION_FILE_FAILED = ('CONVERSION_FILE_FAILED', LogLevel.ERROR)

    # Conversion - Inference method
    CONVERSION_INFERENCE_STARTED = ('CONVERSION_INFERENCE_STARTED', LogLevel.INFO)
    CONVERSION_INFERENCE_COMPLETED = ('CONVERSION_INFERENCE_COMPLETED', LogLevel.SUCCESS)
    CONVERSION_INFERENCE_FAILED = ('CONVERSION_INFERENCE_FAILED', LogLevel.ERROR)

    # Schema specific
    CONVERSION_YOLO_PROCESSING = ('CONVERSION_YOLO_PROCESSING', LogLevel.INFO)
    CONVERSION_COCO_PROCESSING = ('CONVERSION_COCO_PROCESSING', LogLevel.INFO)
    CONVERSION_PASCAL_PROCESSING = ('CONVERSION_PASCAL_PROCESSING', LogLevel.INFO)
    CONVERSION_DM_V1_PROCESSING = ('CONVERSION_DM_V1_PROCESSING', LogLevel.INFO)
    CONVERSION_DM_V2_PROCESSING = ('CONVERSION_DM_V2_PROCESSING', LogLevel.INFO)
    CONVERSION_SONAR_PROCESSING = ('CONVERSION_SONAR_PROCESSING', LogLevel.INFO)
    CONVERSION_KE_PROCESSING = ('CONVERSION_KE_PROCESSING', LogLevel.INFO)

    # Error handling
    CONVERSION_UNSUPPORTED_SCHEMA = ('CONVERSION_UNSUPPORTED_SCHEMA', LogLevel.ERROR)
    INFERENCE_UNSUPPORTED_DATA_TYPE = ('INFERENCE_UNSUPPORTED_DATA_TYPE', LogLevel.ERROR)
    INFERENCE_MISSING_REQUIRED_PARAMS = ('INFERENCE_MISSING_REQUIRED_PARAMS', LogLevel.ERROR)


register_log_messages({
    # Conversion - File method
    PreAnnotationLogMessageCode.CONVERSION_FILE_STARTED: {
        'en': 'Starting file-based annotation conversion',
        'ko': '파일 기반 어노테이션 변환 시작',
    },
    PreAnnotationLogMessageCode.CONVERSION_FILE_SCHEMA_DETECTED: {
        'en': 'Schema detected: {schema}',
        'ko': '스키마 감지됨: {schema}',
    },
    PreAnnotationLogMessageCode.CONVERSION_FILE_COMPLETED: {
        'en': 'File conversion completed successfully',
        'ko': '파일 변환이 성공적으로 완료되었습니다',
    },
    PreAnnotationLogMessageCode.CONVERSION_FILE_FAILED: {
        'en': 'File conversion failed: {error}',
        'ko': '파일 변환 실패: {error}',
    },
    # Conversion - Inference method
    PreAnnotationLogMessageCode.CONVERSION_INFERENCE_STARTED: {
        'en': 'Starting inference result conversion',
        'ko': '추론 결과 변환 시작',
    },
    PreAnnotationLogMessageCode.CONVERSION_INFERENCE_COMPLETED: {
        'en': 'Inference result conversion completed',
        'ko': '추론 결과 변환 완료',
    },
    PreAnnotationLogMessageCode.CONVERSION_INFERENCE_FAILED: {
        'en': 'Inference conversion failed: {error}',
        'ko': '추론 변환 실패: {error}',
    },
    # Schema specific
    PreAnnotationLogMessageCode.CONVERSION_YOLO_PROCESSING: {
        'en': 'Converting YOLO format annotations',
        'ko': 'YOLO 형식 어노테이션 변환 중',
    },
    PreAnnotationLogMessageCode.CONVERSION_COCO_PROCESSING: {
        'en': 'Converting COCO format annotations',
        'ko': 'COCO 형식 어노테이션 변환 중',
    },
    PreAnnotationLogMessageCode.CONVERSION_PASCAL_PROCESSING: {
        'en': 'Converting Pascal VOC format annotations',
        'ko': 'Pascal VOC 형식 어노테이션 변환 중',
    },
    PreAnnotationLogMessageCode.CONVERSION_DM_V1_PROCESSING: {
        'en': 'Loading DM Schema v1 annotations',
        'ko': 'DM 스키마 v1 어노테이션 로드 중',
    },
    PreAnnotationLogMessageCode.CONVERSION_DM_V2_PROCESSING: {
        'en': 'Converting DM Schema v2 to v1 format',
        'ko': 'DM 스키마 v2에서 v1 형식으로 변환 중',
    },
    PreAnnotationLogMessageCode.CONVERSION_SONAR_PROCESSING: {
        'en': 'Converting Sonar Boundingbox format annotations',
        'ko': 'Sonar Boundingbox 형식 어노테이션 변환 중',
    },
    PreAnnotationLogMessageCode.CONVERSION_KE_PROCESSING: {
        'en': 'Converting Korean Air time-series label annotations',
        'ko': 'Korean Air 시계열 라벨 어노테이션 변환 중',
    },
    # Error handling
    PreAnnotationLogMessageCode.CONVERSION_UNSUPPORTED_SCHEMA: {
        'en': 'Unsupported schema type: {schema}',
        'ko': '지원되지 않는 스키마 유형: {schema}',
    },
    PreAnnotationLogMessageCode.INFERENCE_UNSUPPORTED_DATA_TYPE: {
        'en': 'Unsupported data_type: {data_type}',
        'ko': '지원하지 않는 data_type: {data_type}',
    },
    PreAnnotationLogMessageCode.INFERENCE_MISSING_REQUIRED_PARAMS: {
        'en': 'Missing required parameters for {builder}: {missing}',
        'ko': '{builder}에 필요한 파라미터가 누락되었습니다: {missing}',
    },
})


__all__ = ['PreAnnotationLogMessageCode']
