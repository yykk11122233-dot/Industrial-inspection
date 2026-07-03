from pathlib import Path
#这是全项目路径中心。项目中很多模块都从这里导入路径常
#项目根目录。
PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
PROJECT_ROOT = SRC_ROOT.parent
#模型和数据集 YAML 配置目录。
CONFIGS_DIR = PROJECT_ROOT / "configs"
DOCS_DIR = PROJECT_ROOT / "docs"
#字体、预训练权重等资源目录。
ASSETS_DIR = PROJECT_ROOT / "assets"             
FONTS_DIR = ASSETS_DIR / "fonts"
PRETRAINED_MODELS_DIR = ASSETS_DIR / "models" / "pretrained"
#数据集根目录。
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PREPARED_DATA_DIR = DATA_DIR / "prepared"
BACKGROUND_POOL_DIR = DATA_DIR / "background_pool"
#训练产物、日志、导出结果目录。
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
#默认检测权重目录。
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
#检测图片和 CSV 报表导出目录。
EXPORTS_DIR = ARTIFACTS_DIR / "exports"
LOGS_DIR = ARTIFACTS_DIR / "logs"
#消融实验运行结果目录。
RUNS_DIR = ARTIFACTS_DIR / "runs"
#普通训练归档目录。
TRAINING_ARCHIVE_DIR = ARTIFACTS_DIR / "training"
#Qt 资源清单和编译后的 Python 资源模块。
UI_DIR = PACKAGE_ROOT / "ui"
UI_QSS_PATH = UI_DIR / "style.css"
UI_QRC_PATH = UI_DIR / "ui_sources.qrc"
UI_QRC_OUTPUT_PATH = UI_DIR / "ui_sources_rc.py"
#中文绘制字体。
DEFAULT_FONT_PATH = FONTS_DIR / "platech.ttf"
DEFAULT_MODEL_PATH = CHECKPOINTS_DIR / "best.pt"                 #默认检测模型 `artifacts/checkpoints/best.pt`。
DEFAULT_PRETRAINED_MODEL_PATH = PRETRAINED_MODELS_DIR / "yolov8n.pt"   #默认 YOLOv8n 预训练权重。

#创建运行期必须存在的目录。启动器和训练脚本依赖它减少目录不存在导致的错误。
def ensure_runtime_dirs() -> None:
    for path in (
        CHECKPOINTS_DIR,         #项目根目录。
        EXPORTS_DIR,             #模型和数据集 YAML 配置目录。
        LOGS_DIR,                #日志目录。
        RUNS_DIR,                #消融实验运行结果目录。
        TRAINING_ARCHIVE_DIR,    #普通训练归档目录。
    ):
        path.mkdir(parents=True, exist_ok=True)
