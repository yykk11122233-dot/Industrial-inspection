# coding:utf-8
"""
日志配置模块
提供统一的日志管理功能
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from .paths import LOGS_DIR

#创建同时输出到控制台和日志文件的 logger。
def setup_logger(
    name: str = "DefectDetection",
    log_dir: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    配置并返回日志记录器

    Args:
        name: 日志记录器名称
        log_dir: 日志文件保存目录，默认使用 artifacts/logs
        level: 日志级别

    Returns:
        配置好的日志记录器
    """
    # 默认日志目录来自 `paths.LOGS_DIR`，即 `artifacts/logs`。
    log_path = Path(log_dir) if log_dir is not None else LOGS_DIR
    log_path.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    #如果同名 logger 已经有 handler，则直接返回，避免重复添加 handler 导致一条日志打印多次。
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    log_file = log_path / f"{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


default_logger = setup_logger()
