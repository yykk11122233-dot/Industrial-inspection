from _bootstrap import PROJECT_ROOT  # noqa: F401
from industrial_inspection.training.train import main
#单模型训练入口。它调用 `industrial_inspection.training.train.main()`。
#真实训练参数解析、模型创建、权重加载和 `model.train()` 调用都在包内 `training/train.py`。

if __name__ == "__main__":
    main()
