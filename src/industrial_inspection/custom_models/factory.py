# coding:utf-8
from pathlib import Path
from typing import Optional, Union
from .ultralytics_adapter import register_custom_yolo_modules

PathLike = Union[str, Path]

"""
`create_yolo(model_source, task="detect")`：
  - 先调用 `register_custom_yolo_modules()` 注册自定义模块。
  - 再导入并实例化 `ultralytics.YOLO`。
  - 如果指定 `task`，则传给 YOLO。
"""
def create_yolo(model_source: PathLike, task: Optional[str] = "detect"):
    register_custom_yolo_modules()
    from ultralytics import YOLO

    kwargs = {}
    if task is not None:
        kwargs["task"] = task
    return YOLO(str(model_source), **kwargs)

"""
- `create_train_model(model_source, pretrained_weights=None)`：
  - 先按模型 YAML 创建检测模型。
  - 如果提供预训练权重，则调用 `model.load()` 加载。
加载模型，都走这里，而不是直接调用 `YOLO()`。这可以保证自定义模块在加载模型前已经注册。
"""
def create_train_model(model_source: PathLike, pretrained_weights: Optional[PathLike] = None):
    model = create_yolo(model_source=model_source, task="detect")
    if pretrained_weights:
        model = model.load(str(pretrained_weights))
    return model
