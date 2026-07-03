# coding:utf-8
import argparse
import csv
from pathlib import Path
from typing import Optional, Tuple

from industrial_inspection.paths import CONFIGS_DIR, PROJECT_ROOT, RUNS_DIR
from industrial_inspection.training.train import DEFAULT_DATA_CONFIG, DEFAULT_PRETRAINED, train_model

#定义四个实验
EXPERIMENTS = {
    
    "baseline": CONFIGS_DIR / "models" / "yolov8n_neu_baseline.yaml",
    "attention": CONFIGS_DIR / "models" / "yolov8n_neu_attention.yaml",
    "bifpn": CONFIGS_DIR / "models" / "yolov8n_neu_bifpn.yaml",
    "bifpn_attention": CONFIGS_DIR / "models" / "yolov8n_neu_bifpn_attention.yaml",
}

#定义消融实验参数，例如 epochs、batch、imgsz、project、prefix、dry-run。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ablation studies for NEU-DET model variants.")
    parser.add_argument("--data-config", default=str(DEFAULT_DATA_CONFIG), help="Path to the dataset YAML config.")
    parser.add_argument("--pretrained", default=str(DEFAULT_PRETRAINED), help="Pretrained weights path.")
    parser.add_argument("--epochs", type=int, default=140, help="Training epochs for each experiment.")
    parser.add_argument("--batch", type=int, default=4, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--cls", type=float, default=None, help="Classification loss gain.")
    parser.add_argument("--dfl", type=float, default=None, help="Distribution focal loss gain.")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=8, help="Data loader workers.")
    parser.add_argument("--device", default=None, help="Training device, e.g. cpu, 0, or 0,1. Default: use GPU 0 if CUDA is available, else CPU.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction.")
    parser.add_argument("--project", default=str(RUNS_DIR / "ablation"), help="Output project directory.")
    parser.add_argument("--prefix", default="neu_det", help="Run name prefix.")
    parser.add_argument("--no-val", action="store_true", help="Disable validation.")
    parser.add_argument("--no-plots", action="store_true", help="Disable plots.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow reusing output directories.")
    parser.add_argument("--dry-run", action="store_true", help="Only print the planned experiments.")
    return parser.parse_args()


def collect_metrics(results_csv: Path) -> dict:
    if not results_csv.exists():
        return {}
    with results_csv.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return {}
    return {str(key).strip(): value for key, value in rows[-1].items()}

#从 `results.csv` 读取已完成 epoch。
def read_completed_epochs(results_csv: Path) -> int:
    metrics = collect_metrics(results_csv)
    epoch_value = metrics.get("epoch")
    if epoch_value in (None, ""):
        return 0
    return int(float(epoch_value))

#判断某个实验是已完成、可恢复还是需要新开始。
def resolve_experiment_status(run_dir: Path, target_epochs: int) -> Tuple[str, Optional[Path], int]:
    results_csv = run_dir / "results.csv"
    completed_epochs = read_completed_epochs(results_csv)
    last_checkpoint = run_dir / "weights" / "last.pt"

    if completed_epochs >= target_epochs:
        return "completed", None, completed_epochs
    if last_checkpoint.exists():
        return "resume", last_checkpoint, completed_epochs
    return "start", None, completed_epochs

#读取所有实验指标，准备汇总行。
def build_summary_rows(project_dir: Path, prefix: str) -> list[dict]:
    summary_rows = []
    for experiment_name in EXPERIMENTS:
        run_name = f"{prefix}_{experiment_name}"
        metrics = collect_metrics(project_dir / run_name / "results.csv")
        if metrics:
            summary_rows.append({"experiment": run_name, **metrics})
    return summary_rows

#输出汇总 CSV。
def write_summary(summary_rows: list[dict], summary_path: Path) -> None:
    fieldnames = []
    for row in summary_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Ablation summary saved to: {summary_path}")

"""
main
1. 解析数据路径、预训练权重和输出目录。
2. 遍历四个实验，判断状态。
3. `--dry-run` 时只打印计划。
4. 已完成则跳过。
5. 未完成但有 `last.pt` 则恢复训练。
6. 调用 `train_model()` 执行训练。
7. 收集指标并写入 summary。
这个模块解决的是实验可复现和断点续训问题。
它把四组模型使用同一数据、同一训练超参数运行，便于论文中对比 BiFPN 和 CBAM 的贡献。
"""
def main() -> None:
    args = parse_args()
    data_config = Path(args.data_config)
    if not data_config.is_absolute():
        data_config = (PROJECT_ROOT / data_config).resolve()
    else:
        data_config = data_config.resolve()

    pretrained = Path(args.pretrained) if args.pretrained else None
    if pretrained is not None:
        pretrained = pretrained.resolve() if pretrained.is_absolute() else (PROJECT_ROOT / pretrained).resolve()

    project_dir = Path(args.project)
    if not project_dir.is_absolute():
        project_dir = (PROJECT_ROOT / project_dir).resolve()
    else:
        project_dir = project_dir.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    experiment_runs = []
    for experiment_name, model_config in EXPERIMENTS.items():
        run_name = f"{args.prefix}_{experiment_name}"
        run_dir = project_dir / run_name
        status, resume_checkpoint, completed_epochs = resolve_experiment_status(run_dir=run_dir, target_epochs=args.epochs)
        experiment_runs.append((experiment_name, model_config, run_name, run_dir, status, resume_checkpoint, completed_epochs))
        if args.dry_run:
            if status == "completed":
                print(f"[DRY-RUN][SKIP] {run_name}: already completed ({completed_epochs}/{args.epochs})")
            elif status == "resume":
                print(f"[DRY-RUN][RESUME] {run_name}: resume from epoch {completed_epochs + 1}/{args.epochs}")
            else:
                print(f"[DRY-RUN][START] {run_name}: model={model_config} data={data_config}")

    if args.dry_run:
        return

    if experiment_runs and all(status == "completed" for _, _, _, _, status, _, _ in experiment_runs):
        summary_rows = build_summary_rows(project_dir=project_dir, prefix=args.prefix)
        if summary_rows:
            write_summary(summary_rows=summary_rows, summary_path=project_dir / f"{args.prefix}_summary.csv")
        return

    summary_rows = []
    for experiment_name, model_config, run_name, run_dir, status, resume_checkpoint, completed_epochs in experiment_runs:

        if status == "completed":
            print(f"[SKIP] {run_name}: already completed ({completed_epochs}/{args.epochs})")
            metrics = collect_metrics(run_dir / "results.csv")
            summary_rows.append({"experiment": run_name, **metrics})
            continue

        if status == "resume":
            print(f"[RESUME] {run_name}: resume from epoch {completed_epochs + 1}/{args.epochs}")

        train_model(
            model_config=model_config.resolve(),
            data_config=data_config,
            pretrained_weights=pretrained,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            workers=args.workers,
            device=args.device,
            project=str(project_dir),
            name=run_name,
            fraction=args.fraction,
            run_validation=not args.no_val,
            plots=not args.no_plots,
            exist_ok=args.exist_ok,
            save_period=None,
            optimizer=None,
            lr0=0.003,
            lrf=None,
            momentum=None,
            weight_decay=0.0007,
            warmup_epochs=5.0,
            close_mosaic=20,
            mosaic=0.5,
            conf=None,
            hsv=None,
            hsv_h=None,
            hsv_s=0.3,
            hsv_v=0.2,
            mixup=None,
            copy_paste=None,
            degrees=None,
            translate=0.05,
            scale=0.3,
            flipud=None,
            fliplr=None,
            cls=args.cls,
            dfl=args.dfl,
            resume_checkpoint=resume_checkpoint,
        )

        metrics = collect_metrics(project_dir / run_name / "results.csv")
        summary_rows.append({"experiment": run_name, **metrics})

    if summary_rows:
        write_summary(summary_rows=summary_rows, summary_path=project_dir / f"{args.prefix}_summary.csv")


if __name__ == "__main__":
    main()
