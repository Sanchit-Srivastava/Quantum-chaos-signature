"""
Enhanced configuration loading system with validation and schemas.

This module provides a comprehensive configuration management system that:
- Validates configurations against schemas
- Supports inheritance and composition
- Provides type checking and conversion
- Handles environment variable substitution
- Supports both JSON and YAML formats
"""

from __future__ import annotations

import os
import json
import copy
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Type, TypeVar, Callable
from dataclasses import dataclass, field, fields, is_dataclass, MISSING
from datetime import datetime
import re

try:
    import yaml

    HAS_YAML = True
except ImportError:
    yaml = None  # type: ignore
    HAS_YAML = False

T = TypeVar("T")


class ConfigError(Exception):
    """Base exception for configuration errors."""

    pass


class ValidationError(ConfigError):
    """Raised when configuration validation fails."""

    pass


class SchemaError(ConfigError):
    """Raised when schema definition is invalid."""

    pass


@dataclass
class ConfigSchema:
    """Schema definition for configuration validation."""

    # Field definitions: name -> (type, required, default, validator)
    fields: Dict[str, tuple[type, bool, Any, Optional[Callable]]] = field(
        default_factory=dict
    )

    # Allowed extra fields (if False, extra fields cause validation error)
    allow_extra: bool = False

    # Parent schema for inheritance
    parent: Optional[ConfigSchema] = None

    # Description for documentation
    description: str = ""

    def add_field(
        self,
        name: str,
        field_type: type,
        required: bool = False,
        default: Any = MISSING,
        validator: Optional[Callable] = None,
        description: str = "",
    ) -> None:
        """Add a field to the schema."""
        self.fields[name] = (field_type, required, default, validator)

    def validate(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate configuration against schema."""
        validated = {}

        # Inherit from parent if present
        if self.parent:
            validated = self.parent.validate(config)

        # Check required fields
        for field_name, (
            field_type,
            required,
            default,
            validator,
        ) in self.fields.items():
            if field_name in config:
                value = config[field_name]

                # Type checking and conversion
                try:
                    if field_type in (int, float, str, bool):
                        value = field_type(value)
                    elif field_type == list and not isinstance(value, list):
                        raise ValidationError(f"Field '{field_name}' must be a list")
                    elif field_type == dict and not isinstance(value, dict):
                        raise ValidationError(f"Field '{field_name}' must be a dict")
                except (ValueError, TypeError) as e:
                    raise ValidationError(f"Field '{field_name}': {e}")

                # Custom validation
                if validator:
                    try:
                        if not validator(value):
                            raise ValidationError(
                                f"Field '{field_name}' failed validation"
                            )
                    except Exception as e:
                        raise ValidationError(
                            f"Field '{field_name}' validation error: {e}"
                        )

                validated[field_name] = value
            elif required:
                raise ValidationError(f"Required field '{field_name}' is missing")
            elif default is not MISSING:
                validated[field_name] = default

        # Check for extra fields
        if not self.allow_extra:
            extra_fields = set(config.keys()) - set(self.fields.keys())
            if self.parent:
                extra_fields -= set(self.parent.fields.keys())
            if extra_fields:
                raise ValidationError(f"Unknown fields: {extra_fields}")
        else:
            # Include extra fields in validated config
            for key, value in config.items():
                if key not in validated:
                    validated[key] = value

        return validated


class ConfigLoader:
    """Enhanced configuration loader with validation and preprocessing."""

    def __init__(self):
        self.schemas: Dict[str, ConfigSchema] = {}
        self._init_default_schemas()

    def _init_default_schemas(self):
        """Initialize default schemas for known experiment types."""

        # Base experiment schema
        base_schema = ConfigSchema(description="Base experiment configuration")
        base_schema.add_field("experiment", str, required=True)
        base_schema.add_field("seed", int, default=0)
        base_schema.add_field("output", str, default="results/run")
        base_schema.add_field("workers", int, default=None)
        base_schema.add_field("verbose", bool, default=False)
        base_schema.allow_extra = True  # Allow params
        self.schemas["base"] = base_schema

        # KCBS scan schema
        kcbs_schema = ConfigSchema(
            parent=base_schema, description="KCBS scan configuration"
        )
        kcbs_schema.add_field("n_points", int, default=10)
        kcbs_schema.add_field("n_trials", int, default=3)
        self.schemas["kcbs_scan"] = kcbs_schema

        # Average contour schema
        contour_schema = ConfigSchema(
            parent=base_schema, description="Average contour configuration"
        )
        contour_schema.add_field("resolution", int, default=30)
        contour_schema.add_field("n_iterations", int, default=100)
        contour_schema.add_field("beta_range", list, default=[0.1, 10.0])
        contour_schema.add_field("gamma_range", list, default=[0.1, 1.0])
        self.schemas["average_contour"] = contour_schema

    def register_schema(self, name: str, schema: ConfigSchema):
        """Register a custom schema."""
        self.schemas[name] = schema

    def load(
        self,
        path: Union[str, Path],
        schema: Optional[str] = None,
        validate: bool = True,
        substitute_env: bool = True,
    ) -> Dict[str, Any]:
        """
        Load configuration from file with optional validation.

        Args:
            path: Path to configuration file (JSON or YAML)
            schema: Name of schema to validate against (auto-detect if None)
            validate: Whether to validate configuration
            substitute_env: Whether to substitute environment variables

        Returns:
            Loaded and validated configuration dictionary
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        # Load raw configuration
        config = self._load_file(path)

        # Handle includes/inheritance
        config = self._process_includes(config, path.parent)

        # Substitute environment variables
        if substitute_env:
            config = self._substitute_env_vars(config)

        # Validate if requested
        if validate:
            if schema is None:
                # Auto-detect schema based on experiment type
                if "experiment" in config:
                    schema = config["experiment"]

            if schema and schema in self.schemas:
                config = self.schemas[schema].validate(config)
            elif schema:
                warnings.warn(f"Unknown schema '{schema}', skipping validation")

        return config

    def load_multiple(
        self, paths: List[Union[str, Path]], merge: bool = True
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Load multiple configuration files.

        Args:
            paths: List of configuration file paths
            merge: If True, merge configs; if False, return list

        Returns:
            Merged configuration or list of configurations
        """
        configs = []
        for path in paths:
            configs.append(self.load(path))

        if merge:
            return self._merge_configs(configs)
        return configs

    def _load_file(self, path: Path) -> Dict[str, Any]:
        """Load configuration from JSON or YAML file."""
        suffix = path.suffix.lower()
        text = path.read_text(encoding="utf-8")

        if suffix == ".json":
            try:
                return json.loads(text)
            except json.JSONDecodeError as e:
                raise ConfigError(f"Invalid JSON in {path}: {e}")
        elif suffix in {".yml", ".yaml"}:
            if not HAS_YAML:
                raise ConfigError(
                    "YAML support requires PyYAML. Install with: pip install pyyaml"
                )
            try:
                return yaml.safe_load(text)  # type: ignore
            except Exception as e:
                raise ConfigError(f"Invalid YAML in {path}: {e}")
        else:
            raise ConfigError(f"Unsupported file format: {suffix}")

    def _process_includes(
        self, config: Dict[str, Any], base_dir: Path
    ) -> Dict[str, Any]:
        """Process include directives and inheritance."""
        if "include" in config:
            include_path = base_dir / config.pop("include")
            base_config = self.load(include_path, validate=False)
            config = self._merge_configs([base_config, config])

        if "extends" in config:
            extends_path = base_dir / config.pop("extends")
            parent_config = self.load(extends_path, validate=False)
            config = self._merge_configs([parent_config, config])

        return config

    def _substitute_env_vars(self, config: Any) -> Any:
        """Recursively substitute environment variables in configuration."""
        if isinstance(config, dict):
            return {k: self._substitute_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._substitute_env_vars(v) for v in config]
        elif isinstance(config, str):
            # Replace ${VAR} or $VAR with environment variable value
            pattern = re.compile(r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)")

            def replacer(match):
                var_name = match.group(1) or match.group(2)
                # Support default values: ${VAR:-default}
                if ":-" in var_name:
                    var_name, default = var_name.split(":-", 1)
                    return os.environ.get(var_name, default)
                return os.environ.get(var_name, match.group(0))

            return pattern.sub(replacer, config)
        else:
            return config

    def _merge_configs(self, configs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Deep merge multiple configurations."""
        if not configs:
            return {}

        result = copy.deepcopy(configs[0])
        for config in configs[1:]:
            self._deep_merge(result, config)
        return result

    def _deep_merge(self, base: Dict[str, Any], override: Dict[str, Any]) -> None:
        """Deep merge override into base dictionary."""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = copy.deepcopy(value)

    def save(
        self,
        config: Dict[str, Any],
        path: Union[str, Path],
        format: Optional[str] = None,
        pretty: bool = True,
    ) -> None:
        """
        Save configuration to file.

        Args:
            config: Configuration dictionary
            path: Output file path
            format: Output format ('json' or 'yaml', auto-detect if None)
            pretty: Pretty-print output
        """
        path = Path(path)

        if format is None:
            format = path.suffix.lower().lstrip(".")
            if format == "yml":
                format = "yaml"

        if format == "json":
            with open(path, "w") as f:
                if pretty:
                    json.dump(config, f, indent=2, sort_keys=True)
                else:
                    json.dump(config, f)
        elif format == "yaml":
            if not HAS_YAML:
                raise ConfigError(
                    "YAML support requires PyYAML. Install with: pip install pyyaml"
                )
            with open(path, "w") as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=True)  # type: ignore
        else:
            raise ConfigError(f"Unsupported output format: {format}")


class ConfigBuilder:
    """Builder pattern for creating configurations programmatically."""

    def __init__(self, experiment: Optional[str] = None):
        self.config: Dict[str, Any] = {}
        if experiment:
            self.config["experiment"] = experiment

    def set(self, key: str, value: Any) -> ConfigBuilder:
        """Set a configuration value."""
        self.config[key] = value
        return self

    def set_params(self, **params) -> ConfigBuilder:
        """Set multiple parameters."""
        if "params" not in self.config:
            self.config["params"] = {}
        self.config["params"].update(params)
        return self

    def from_dict(self, data: Dict[str, Any]) -> ConfigBuilder:
        """Load from dictionary."""
        self.config.update(data)
        return self

    def from_file(self, path: Union[str, Path]) -> ConfigBuilder:
        """Load from file."""
        loader = ConfigLoader()
        self.config = loader.load(path, validate=False)
        return self

    def validate(self, schema: Optional[str] = None) -> ConfigBuilder:
        """Validate configuration."""
        loader = ConfigLoader()
        if schema is None and "experiment" in self.config:
            schema = self.config["experiment"]

        if schema and schema in loader.schemas:
            self.config = loader.schemas[schema].validate(self.config)
        return self

    def build(self) -> Dict[str, Any]:
        """Build and return the configuration."""
        return copy.deepcopy(self.config)

    def save(self, path: Union[str, Path], format: Optional[str] = None) -> None:
        """Save configuration to file."""
        loader = ConfigLoader()
        loader.save(self.config, path, format)


def load_config(path: Union[str, Path], **kwargs) -> Dict[str, Any]:
    """Convenience function to load configuration."""
    loader = ConfigLoader()
    return loader.load(path, **kwargs)


def save_config(config: Dict[str, Any], path: Union[str, Path], **kwargs) -> None:
    """Convenience function to save configuration."""
    loader = ConfigLoader()
    loader.save(config, path, **kwargs)


def validate_config(config: Dict[str, Any], schema: str) -> Dict[str, Any]:
    """Convenience function to validate configuration."""
    loader = ConfigLoader()
    if schema in loader.schemas:
        return loader.schemas[schema].validate(config)
    raise SchemaError(f"Unknown schema: {schema}")


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """Convenience function to merge multiple configurations."""
    loader = ConfigLoader()
    return loader._merge_configs(list(configs))
