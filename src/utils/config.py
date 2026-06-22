"""配置加载模块 —— 统一 YAML 配置解析"""
from __future__ import annotations
import yaml
from pathlib import Path
from typing import Any
from pydantic import BaseModel


def load_config(config_path: str | Path) -> dict:
    """加载 YAML 配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        解析后的配置字典

    Example:
        config = load_config("configs/llama3_8b_lora.yaml")
        print(config["model"]["name"])
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 解析环境变量（${VAR_NAME} 格式）
    config = _resolve_env_vars(config)

    return config


def _resolve_env_vars(obj: Any) -> Any:
    """递归解析配置中的环境变量占位符"""
    import os
    import re

    if isinstance(obj, str):
        pattern = r"\$\{([^}]+)\}"
        matches = re.findall(pattern, obj)
        for match in matches:
            env_val = os.environ.get(match, "")
            obj = obj.replace(f"${{{match}}}", env_val)
        return obj
    elif isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(item) for item in obj]
    return obj


def merge_configs(base: dict, override: dict) -> dict:
    """深度合并配置（override 覆盖 base）

    Args:
        base: 基础配置
        override: 覆盖配置

    Returns:
        合并后的配置
    """
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    return merged


def config_to_dict(config: Any) -> dict:
    """将 Pydantic 模型或其他配置对象转换为普通字典"""
    if isinstance(config, BaseModel):
        return config.model_dump()
    if isinstance(config, dict):
        return config
    return dict(config)
