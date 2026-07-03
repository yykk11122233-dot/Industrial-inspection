# coding:utf-8
from .paths import DEFAULT_FONT_PATH, DEFAULT_MODEL_PATH, EXPORTS_DIR, LOGS_DIR, PROJECT_ROOT, RUNS_DIR, UI_QSS_PATH
#这是应用配置文件，连接路径、模型、类别、界面和日志设置。
#桌面程序主要通过这里获得模型路径、类别名称、中文字体和保存目录。
ROOT = PROJECT_ROOT

SAVE_PATH = EXPORTS_DIR
SAVE_PATH.mkdir(parents=True, exist_ok=True)

MODEL_PATH = DEFAULT_MODEL_PATH

#尝试导入 `torch`，如果 CUDA 可用则返回 `cuda`，否则返回 `cpu`。
def _detect_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

#默认推理阈值配置，包括置信度阈值、IoU 阈值、最大检测数和设备。
MODEL_CONFIG = {
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "max_det": 1000,
    "device": _detect_device(),
}
#桌面端模型下拉框的候选权重路径，对应四组消融模型。
MODEL_CHOICES = {
    "BiFPN + Attention": RUNS_DIR / "ablation" / "neu_det_bifpn_attention" / "weights" / "best.pt",
    "Baseline": RUNS_DIR / "ablation" / "neu_det_baseline" / "weights" / "best.pt",
    "Attention": RUNS_DIR / "ablation" / "neu_det_attention" / "weights" / "best.pt",
    "BiFPN": RUNS_DIR / "ablation" / "neu_det_bifpn" / "weights" / "best.pt",
}
#类别 id 到英文名的映射。
DEFECT_NAMES = {
    0: "crazing",
    1: "inclusion",
    2: "patches",
    3: "pitted_surface",
    4: "rolled_in_scale",
    5: "scratches",
}
#类别 id 到中文名的映射。
DEFECT_NAMES_CN = {
    0: "龟裂",
    1: "夹杂",
    2: "斑块",
    3: "点蚀表面",
    4: "压入氧化皮",
    5: "划痕",
}
#按 id 顺序排列的中文类别列表，方便界面绘制。
names = DEFECT_NAMES
CH_names = [DEFECT_NAMES_CN[i] for i in range(len(DEFECT_NAMES_CN))]
save_path = str(SAVE_PATH)
model_path = str(MODEL_PATH)
#窗口标题、显示尺寸、字体路径、字体大小和 QSS 样式路径。
UI_CONFIG = {
    "window_title": "工业产品缺陷检测系统",
    "show_width": 770,
    "show_height": 470,
    "font_path": str(DEFAULT_FONT_PATH),
    "font_size": 25,
    "style_path": str(UI_QSS_PATH),
}
#日志目录、等级和格式。
LOG_CONFIG = {
    "log_dir": LOGS_DIR,
    "log_level": "INFO",
    "log_format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
}
