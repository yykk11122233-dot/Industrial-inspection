# 项目清单

更新时间：2025-12-26  

## 项目定位

这是一个基于 `PyQt5 + Ultralytics YOLOv8` 的钢材表面缺陷检测项目，包含：

- 桌面端检测界面
- 数据集整理脚本
- 自定义模型注册逻辑
- 模型训练与消融实验脚本
- 训练权重、日志和检测输出归档

## 标准化后的目录结构

```text
Industrial_inspection/
├─ src/industrial_inspection/
│  ├─ app/                  # Qt 主程序
│  ├─ custom_models/        # 自定义 YOLO 模块与适配器
│  ├─ data/                 # 数据整理逻辑
│  ├─ training/             # 训练与消融实验逻辑
│  ├─ ui/                   # Qt UI 文件、QSS、资源
│  ├─ config.py             # 项目配置中心
│  ├─ detect_tools.py       # 推理辅助工具
│  ├─ deploy_check.py       # 部署检查
│  └─ paths.py              # 统一路径定义
├─ scripts/                 # 标准 CLI 入口
├─ configs/                 # 数据与模型 YAML 配置
├─ assets/                  # 字体、预训练模型等静态资源
├─ data/                    # 原始数据、整理后数据、背景图池
├─ artifacts/               # 日志、训练输出、检测结果、权重归档
├─ docs/                    # 项目文档
├─ *.py                     # 根目录兼容入口
├─ pyproject.toml           # Python 项目元数据
└─ requirements.txt         # 依赖清单
```

## 关键目录说明

### `src/industrial_inspection/`

- `app/main_program.py`
  - PyQt 主界面入口。
- `config.py`
  - 项目配置中心，统一保存模型、输出、字体和 UI 路径。
- `detect_tools.py`
  - 图像读写、框绘制、Qt/OpenCV 图像转换。
- `deploy_check.py`
  - 环境与目录结构检查。

### `src/industrial_inspection/training/`

- `train.py`
  - 模型训练入口逻辑。
- `ablation_study.py`
  - baseline / attention / bifpn / bifpn_attention 消融实验。

### `src/industrial_inspection/data/`

- `dataset_prepare.py`
  - 数据集重整、过采样、背景图注入、抽检样本导出。

### `src/industrial_inspection/ui/`

- `UiMain.ui`
  - Qt Designer 原始界面文件。
- `UiMain.py`
  - 自动生成的界面代码。
- `style.css`
  - 界面样式表。
- `ui_sources.qrc` / `ui_sources_rc.py`
  - Qt 资源索引与编译产物。

## 数据与产物目录

### `data/raw/`

- 原始钢材缺陷数据集。
- 对应 `configs/datasets/neu_det.yaml`。

### `data/prepared/`

- `dataset_prepare.py` 输出的数据集。
- 包含：
  - `train/valid/test`
  - `neu_det.yaml`
  - `reports/`
  - `qa/`

### `data/background_pool/`

- 背景图池，供数据整理脚本注入训练集。

### `assets/`

- `fonts/platech.ttf`
  - UI 和标注绘制字体。
- `models/pretrained/yolov8n.pt`
  - YOLOv8n 预训练权重。

### `artifacts/`

- `checkpoints/`
  - 当前默认推理权重。
- `exports/`
  - UI 检测结果导出目录。
- `logs/`
  - 训练与诊断日志。
- `runs/`
  - 各类实验运行输出。
- `training/`
  - 历史训练归档。

## 主线入口

### 推理 / UI

1. `conda activate py39` 后执行 `python scripts/fix_and_run.py`
2. `fix_and_run.py`
3. `src/industrial_inspection/app/main_program.py`
4. `src/industrial_inspection/custom_models/`
5. `Ultralytics`

### 训练

1. `python scripts/dataset_prepare.py`
2. `python scripts/train.py`
3. `python scripts/ablation_study.py`

## 兼容入口

为避免旧用法立即失效，根目录仍保留这些兼容脚本：

- `fix_and_run.py`
- `train.py`
- `dataset_prepare.py`
- `ablation_study.py`
- `deploy_check.py`

它们会转发到新的 `scripts/` / `src/` 结构。
