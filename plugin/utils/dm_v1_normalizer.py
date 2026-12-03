"""DM Schema v1 key normalization utilities."""

from __future__ import annotations

import copy
import re
from collections import defaultdict


class DMV1Normalizer:
    """Normalizes DM Schema v1 dictionary keys.

    Handles a specific issue where DM Schema v1 files may have inconsistent key
    naming in nested dictionaries. This normalizer ensures all keys have
    sequential numeric suffixes.
    """

    TARGET_KEYS = frozenset(
        {"extra", "relations", "annotations", "annotationsData", "annotationGroups"}
    )

    def normalize(self, data: dict) -> dict:
        """Normalize nested dictionary keys with incremental numbers.

        For target keys (extra, relations, annotations, annotationsData,
        annotationGroups), ensures all nested keys have sequential _N suffixes.

        Args:
            data: The data dictionary to normalize.

        Returns:
            dict: A new dictionary with normalized keys.
        """
        normalized = copy.deepcopy(data)

        for key in self.TARGET_KEYS:
            if key in normalized and isinstance(normalized[key], dict):
                normalized[key] = self._normalize_keys(normalized[key])

        return normalized

    def _normalize_keys(self, nested_dict: dict) -> dict:
        """Add sequential numbers to dictionary keys.

        Converts keys like "keyName" or "keyName_5" to sequential format:
        "keyName_1", "keyName_2", etc.

        Args:
            nested_dict: The nested dictionary to normalize.

        Returns:
            dict: A new dictionary with normalized keys.
        """
        if not isinstance(nested_dict, dict):
            return nested_dict

        # Group keys by their base name (without _N suffix)
        base_key_groups: dict[str, list[str]] = defaultdict(list)
        for key in nested_dict.keys():
            base_key = re.sub(r"_\d+$", "", key)
            base_key_groups[base_key].append(key)

        # Assign sequential numbers to each group
        result = {}
        for base_key, original_keys in base_key_groups.items():
            for i, original_key in enumerate(original_keys, 1):
                result[f"{base_key}_{i}"] = nested_dict[original_key]

        return result
