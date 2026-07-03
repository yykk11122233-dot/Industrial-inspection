# coding:utf-8
"""
单个模型训练的主模块。它负责解析参数、寻找默认数据和权重、
解析数据集路径、创建自定义 YOLO 模型，并调用 Ultralytics 的训练 API。
"""
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import yaml

from industrial_inspection.custom_models import create_train_model, create_yolo
from industrial_inspection.paths import (
    CHECKPOINTS_DIR,
    CONFIGS_DIR,
    DEFAULT_PRETRAINED_MODEL_PATH,
    LOGS_DIR,
    PREPARED_DATA_DIR,
    PROJECT_ROOT,
    TRAINING_ARCHIVE_DIR,
)

#默认使用 `yolov8n_neu_bifpn_attention.yaml`。
DEFAULT_MODEL_CONFIG = CONFIGS_DIR / "models" / "yolov8n_neu_bifpn_attention.yaml"
#默认训练结果保存到 `artifacts/training/钢材表面缺陷模型`。
DEFAULT_TRAIN_PROJECT_NAME = "钢材表面缺陷模型"
DEFAULT_TRAIN_PROJECT = TRAINING_ARCHIVE_DIR / DEFAULT_TRAIN_PROJECT_NAME

##在训练归档目录中找最新的 `weights/best.pt`。
def resolve_latest_archived_best() -> Optional[Path]:
    if not DEFAULT_TRAIN_PROJECT.exists():
        return None

    candidates = [path for path in DEFAULT_TRAIN_PROJECT.glob("*/weights/best.pt") if path.is_file()]
    legacy_candidate = DEFAULT_TRAIN_PROJECT / "weights" / "best.pt"
    if legacy_candidate.exists():
        candidates.append(legacy_candidate)
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)

#优先使用 `data/prepared/neu_det.yaml`，否则使用 `configs/datasets/neu_det.yaml`。
def resolve_default_data_config() -> Path:
    candidates = [
        PREPARED_DATA_DIR / "neu_det.yaml",
        CONFIGS_DIR / "datasets" / "neu_det.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]

#优先选择默认检测权重、最新归档 best、预训练 yolov8n，按存在情况返回。
def resolve_default_pretrained() -> Path:
    latest_archived_best = resolve_latest_archived_best()
    candidates = [
        CHECKPOINTS_DIR / "best.pt",
        DEFAULT_PRETRAINED_MODEL_PATH,
    ]
    if latest_archived_best is not None:
        candidates.insert(1, latest_archived_best)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]
"""
这些函数让训练脚本在“已训练过”和“第一次训练”两种状态下都能自动找到合理默认值。
"""

DEFAULT_PRETRAINED = resolve_default_pretrained()
DEFAULT_DATA_CONFIG = resolve_default_data_config()

#如果用户传了 `--device` 就用用户值，否则 CUDA 可用时用 GPU 0，不可用时用 CPU。
def resolve_training_device(device: Optional[str]) -> str:
    if device and str(device).strip():
        return str(device).strip()
    return "0" if torch.cuda.is_available() else "cpu"

#读取 YAML 后，把 `path`、`train`、`val`、`test` 都解析成绝对路径，
# 并把解析后的 YAML 写到 `artifacts/logs/*.resolved.yaml`。
#原因是 Ultralytics 对相对路径的解释可能受当前工作目录影响。
# 写出 resolved YAML 可以减少训练时找不到数据集的风险。
def resolve_dataset_config(data_config: Path) -> Path:
    with data_config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    base_path = config.get("path")
    if base_path:
        base_path = Path(base_path)
        if not base_path.is_absolute():
            project_candidate = (PROJECT_ROOT / base_path).resolve()
            base_path = project_candidate if project_candidate.exists() else (data_config.parent / base_path).resolve()
        config["path"] = str(base_path)

    for split in ("train", "val", "test"):
        split_value = config.get(split)
        if not split_value:
            continue
        split_path = Path(split_value)
        if split_path.is_absolute():
            resolved = split_path
        elif base_path:
            resolved = (base_path / split_path).resolve()
        else:
            project_candidate = (PROJECT_ROOT / split_path).resolve()
            resolved = project_candidate if project_candidate.exists() else (data_config.parent / split_path).resolve()
        config[split] = str(resolved)

    resolved_path = LOGS_DIR / f"{data_config.stem}.resolved.yaml"
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
    return resolved_path

#把 CLI 传入的相对路径转换为项目根目录下的绝对路径。
def resolve_cli_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()

#用模型名和时间戳生成运行目录名。
def generate_auto_run_name(model_config: Path) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{model_config.stem}_{timestamp}"

#确定训练输出的 project 和 name。
def resolve_output_target(model_config: Path, project: Optional[str], name: Optional[str]) -> tuple[Path, str]:
    output_project = resolve_cli_path(project) if project else DEFAULT_TRAIN_PROJECT
    output_name = name or generate_auto_run_name(model_config)
    return output_project, output_name

"""
核心的训练函数。
它接收大量训练参数，包括：
- 模型配置、数据配置、预训练权重。
- epochs、batch、imgsz、patience、workers、device。
- 输出目录 project、name。
- 验证、绘图、保存周期、数据比例。
- 优化器、学习率、权重衰减、warmup、cos_lr。
- Mosaic、HSV、MixUp、CopyPaste、旋转、平移、缩放、翻转等增强参数。
- `cls`、`dfl` 损失权重。
- `resume_checkpoint` 断点恢复。
"""
def train_model(
    model_config: Path,
    data_config: Path,
    pretrained_weights: Optional[Path],
    epochs: int,
    batch: int,
    imgsz: int,
    patience: int,
    workers: int,
    device: Optional[str],
    project: Optional[str],
    name: Optional[str],
    save_period: Optional[int],
    fraction: float,
    run_validation: bool,
    plots: bool,
    exist_ok: bool,
    optimizer: Optional[str],
    lr0: Optional[float],
    lrf: Optional[float],
    momentum: Optional[float],
    weight_decay: Optional[float],
    warmup_epochs: Optional[float],
    close_mosaic: Optional[int],
    mosaic: Optional[float],
    conf: Optional[float],
    hsv: Optional[float],
    hsv_h: Optional[float],
    hsv_s: Optional[float],
    hsv_v: Optional[float],
    mixup: Optional[float],
    copy_paste: Optional[float],
    degrees: Optional[float],
    translate: Optional[float],
    scale: Optional[float],
    flipud: Optional[float],
    fliplr: Optional[float],
    cls: Optional[float] = None,
    dfl: Optional[float] = None,
    resume_checkpoint: Optional[Path] = None,
    cos_lr: bool = True,
):
    
    """
    流程：
    1. 如果有 `resume_checkpoint`，直接从 checkpoint 创建模型。
    2. 否则从模型 YAML 创建训练模型，并可加载预训练权重。
    3. 解析数据集 YAML 为绝对路径版本。
    4. 解析输出目录和训练设备。
    5. 将必填参数写入 `train_kwargs`。
    6. 只把非 `None` 的可选参数加入 `train_kwargs`，避免覆盖 Ultralytics 默认行为。
    7. 如果是恢复训练，加入 `resume`。
    8. 调用 `model.train(**train_kwargs)`。
    """
    if resume_checkpoint is not None:
        model = create_yolo(model_source=resume_checkpoint, task="detect")
    else:
        model = create_train_model(model_source=model_config, pretrained_weights=pretrained_weights)
    resolved_data_config = resolve_dataset_config(data_config)
    output_project, output_name = resolve_output_target(model_config=model_config, project=project, name=name)
    resolved_device = resolve_training_device(device)
    if hsv is not None:
        if hsv_s is None:
            hsv_s = hsv
        if hsv_v is None:
            hsv_v = hsv
    train_kwargs = {
        "data": str(resolved_data_config),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "patience": patience,
        "save_period": save_period if save_period is not None else -1,
        "workers": workers,
        "fraction": fraction,
        "val": run_validation,
        "plots": plots,
        "exist_ok": exist_ok,
        "device": resolved_device,
    }
    optional_train_kwargs = {
        "optimizer": optimizer,
        "lr0": lr0,
        "lrf": lrf,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "warmup_epochs": warmup_epochs,
        "close_mosaic": close_mosaic,
        "mosaic": mosaic,
        "conf": conf,
        "hsv_h": hsv_h,
        "hsv_s": hsv_s,
        "hsv_v": hsv_v,
        "mixup": mixup,
        "copy_paste": copy_paste,
        "degrees": degrees,
        "translate": translate,
        "scale": scale,
        "flipud": flipud,
        "fliplr": fliplr,
        "cls": cls,
        "dfl": dfl,
    }
    for key, value in optional_train_kwargs.items():
        if value is not None:
            train_kwargs[key] = value
    if resume_checkpoint is not None:
        train_kwargs["resume"] = str(resume_checkpoint)
    train_kwargs["cos_lr"] = cos_lr
    train_kwargs["project"] = str(output_project)
    train_kwargs["name"] = output_name
    return model.train(**train_kwargs)

#`parse_args()` 定义了完整命令行参数，`main()` 做路径检查并调用 `train_model()`。
#目标是：既能用默认参数一键训练，也能通过 CLI 精细控制训练策略。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 models for NEU-DET experiments.")
    parser.add_argument("--model-config", default=str(DEFAULT_MODEL_CONFIG), help="Path to the model YAML config.")
    parser.add_argument("--data-config", default=str(DEFAULT_DATA_CONFIG), help="Path to the dataset YAML config.")
    parser.add_argument("--pretrained", default=str(DEFAULT_PRETRAINED), help="Pretrained weights to transfer from.")
    parser.add_argument("--epochs", type=int, default=140, help="Training epochs.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=8, help="Data loader workers.")
    parser.add_argument("--device", default=None, help="Training device, e.g. cpu, 0, or 0,1. Default: use GPU 0 if CUDA is available, else CPU.")
    parser.add_argument(
        "--project",
        default=None,
        help=f"Output project directory. Default is the training archive directory: {DEFAULT_TRAIN_PROJECT}",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Run name. Default is auto-generated from the model name and current timestamp.",
    )
    parser.add_argument("--save-period", type=int, default=None, help="Save checkpoint every N epochs. Use 1 to save every epoch.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction for quick verification.")
    parser.add_argument(
        "--optimizer",
        default=None,
        help="Optimizer name, e.g. auto, SGD, AdamW. If omitted, Ultralytics default behavior is used.",
    )
    parser.add_argument("--lr0", type=float, default=0.003, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=None, help="Final learning rate factor.")
    parser.add_argument("--momentum", type=float, default=None, help="Optimizer momentum.")
    parser.add_argument("--weight-decay", type=float, default=0.0007, help="Weight decay.")
    parser.add_argument("--warmup-epochs", type=float, default=5.0, help="Warmup epochs.")
    parser.add_argument("--close-mosaic", type=int, default=20, help="Epochs before disabling mosaic.")
    parser.add_argument("--mosaic", type=float, default=0.4, help="Mosaic augmentation probability.")
    parser.add_argument("--conf", type=float, default=None, help="Validation/inference confidence threshold.")
    parser.add_argument(
        "--hsv",
        type=float,
        default=None,
        help="Convenience HSV strength. If set, it applies to both hsv_s and hsv_v unless they are explicitly provided.",
    )
    parser.add_argument("--hsv-h", type=float, default=None, help="HSV hue augmentation gain.")
    parser.add_argument("--hsv-s", type=float, default=0.2, help="HSV saturation augmentation gain.")
    parser.add_argument("--hsv-v", type=float, default=0.2, help="HSV value augmentation gain.")
    parser.add_argument("--mixup", type=float, default=None, help="MixUp augmentation probability.")
    parser.add_argument("--copy-paste", type=float, default=None, help="Copy-paste augmentation probability.")
    parser.add_argument("--degrees", type=float, default=None, help="Random rotation degrees.")
    parser.add_argument("--translate", type=float, default=0.05, help="Random translation factor.")
    parser.add_argument("--scale", type=float, default=0.3, help="Random scaling factor.")
    parser.add_argument("--flipud", type=float, default=None, help="Vertical flip probability.")
    parser.add_argument("--fliplr", type=float, default=None, help="Horizontal flip probability.")
    parser.add_argument("--cls", type=float, default=None, help="Classification loss gain.")
    parser.add_argument("--dfl", type=float, default=None, help="Distribution focal loss gain.")
    parser.add_argument("--cos-lr", dest="cos_lr", action="store_true", default=True, help="Enable cosine LR schedule.")
    parser.add_argument("--no-cos-lr", dest="cos_lr", action="store_false", help="Disable cosine LR schedule.")
    parser.add_argument("--no-val", action="store_true", help="Disable validation during training.")
    parser.add_argument("--no-plots", action="store_true", help="Disable plot generation.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow reusing an existing output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config = resolve_cli_path(args.model_config)
    data_config = resolve_cli_path(args.data_config)
    pretrained = resolve_cli_path(args.pretrained) if args.pretrained else None

    if not model_config.exists():
        raise FileNotFoundError(f"未找到模型配置: {model_config}")
    if not data_config.exists():
        raise FileNotFoundError(f"未找到数据集配置: {data_config}")
    if pretrained and not pretrained.exists():
        raise FileNotFoundError(f"未找到预训练权重: {pretrained}")

    train_model(
        model_config=model_config,
        data_config=data_config,
        pretrained_weights=pretrained,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        save_period=args.save_period,
        fraction=args.fraction,
        run_validation=not args.no_val,
        plots=not args.no_plots,
        exist_ok=args.exist_ok,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        close_mosaic=args.close_mosaic,
        mosaic=args.mosaic,
        conf=args.conf,
        hsv=args.hsv,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        flipud=args.flipud,
        fliplr=args.fliplr,
        cls=args.cls,
        dfl=args.dfl,
        cos_lr=args.cos_lr,
    )


if __name__ == "__main__":
    main()
