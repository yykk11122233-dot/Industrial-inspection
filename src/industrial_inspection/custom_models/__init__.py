# coding:utf-8
import sys

from . import factory as _factory
from . import modules as _modules
from . import ultralytics_adapter as _ultralytics_adapter


# Backward compatibility for legacy checkpoints serialized with `custom_models.*`.
sys.modules.setdefault("custom_models", sys.modules[__name__])
sys.modules.setdefault("custom_models.factory", _factory)
sys.modules.setdefault("custom_models.modules", _modules)
sys.modules.setdefault("custom_models.ultralytics_adapter", _ultralytics_adapter)

create_yolo = _factory.create_yolo
create_train_model = _factory.create_train_model
register_custom_yolo_modules = _factory.register_custom_yolo_modules

__all__ = [
    "create_yolo",
    "create_train_model",
    "register_custom_yolo_modules",
]
