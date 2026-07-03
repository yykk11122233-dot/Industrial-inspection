# 项目代码文件详细讲解

## 一、整体运行链路

这个项目由三条主线组成：

1. 桌面检测系统：`fix_and_run.py` 启动 PyQt5 桌面程序，加载 YOLO 权重，对单张图片或图片文件夹进行缺陷检测，展示结果并导出 CSV 报表。
2. 模型训练与消融实验：`training/train.py` 负责训练单个模型，`training/ablation_study.py` 负责批量训练 Baseline、Attention、BiFPN、BiFPN + Attention 四组模型。
3. 数据集准备：`data/dataset_prepare.py` 负责重新划分数据集、过采样少数类、添加背景负样本、挖掘困难负样本，并生成训练用 `neu_det.yaml`。

项目采用 `src` 布局，核心 Python 包位于 `src/industrial_inspection`。根目录和 `scripts` 目录中的脚本大多只是入口封装，真正业务逻辑在包内部。

## 二、根目录配置与启动文件

### `pyproject.toml`

这是 Python 项目的打包与命令入口配置文件。它声明项目名为 `industrial-inspection`，要求 Python 版本为 `>=3.9,<3.13`，并使用 `setuptools` 作为构建后端。

关键点：

- `[build-system]` 指定构建工具依赖，表示项目可按标准 Python 包方式安装。
- `[project]` 声明包名、版本、描述、README 和 Python 版本要求。
- `dynamic = ["dependencies"]` 表示依赖不直接写在 `pyproject.toml`，而是从 `requirements.txt` 读取。
- `[project.scripts]` 定义安装后的命令行入口：
  - `industrial-inspection-check` 调用部署检查。
  - `industrial-inspection-train` 调用训练脚本。
  - `industrial-inspection-prepare-data` 调用数据准备脚本。
  - `industrial-inspection-ablation` 调用消融实验脚本。
- `[tool.setuptools]` 和 `[tool.setuptools.packages.find]` 说明源码包从 `src` 目录查找。

它的作用不是直接参与检测推理，而是把项目整理成一个可安装、可复用的 Python 包。

### `requirements.txt`

这是运行和训练环境的依赖锁定文件。项目同时依赖桌面界面、图像处理、深度学习训练和 YOLO 框架。

主要依赖类别：

- 图形界面：`PyQt5`、`pyqt5-tools`。
- 图像处理：`opencv-python`、`Pillow`、`numpy`。
- 深度学习与目标检测：`torch`、`ultralytics`、`thop`。
- 训练可视化与数据分析：`matplotlib`、`seaborn`、`scipy`、`pyyaml`。
- 通用工具：`requests`、`tqdm`、`psutil` 等。

需要注意的是，`pyproject.toml` 也会读取这个文件作为安装依赖来源。因此修改依赖版本会同时影响开发环境和打包安装环境。


## 四、核心包基础文件

### `src/industrial_inspection/__init__.py`

这是包初始化文件。它导入并导出 `config`，使外部可以通过：

```python
from industrial_inspection import config
```

访问项目配置。

它没有复杂逻辑，作用是标识 `industrial_inspection` 是一个 Python 包，并提供最基础的公开接口。

### `src/industrial_inspection/logger_config.py`

这是统一日志配置模块。`setup_logger()` 会创建同时输出到控制台和日志文件的 logger。

关键设计：

- 默认日志目录来自 `paths.LOGS_DIR`，即 `artifacts/logs`。
- 日志文件按日期命名，例如 `20260529.log`。
- 如果同名 logger 已经有 handler，则直接返回，避免重复添加 handler 导致一条日志打印多次。
- `default_logger = setup_logger()` 会在模块导入时创建默认 logger。

这个模块适合给后续训练、部署检查或工具函数复用，但当前部分代码仍直接使用标准 `logging.getLogger(__name__)`。


## 五、桌面应用代码

### `src/industrial_inspection/app/__init__.py`

这个文件导出 `MainWindow`，使外部可以写：

```python
from industrial_inspection.app import MainWindow
```

它只是包级接口整理，没有独立业务逻辑。

### `src/industrial_inspection/app/main_program.py`

这是 PyQt5 桌面检测系统的主程序，负责界面初始化、模型加载、单图检测、批量检测、结果表格、类别筛选、图片显示和报表导出。

#### 1. 模块导入与资源初始化

文件先导入 OpenCV、NumPy、PIL、PyQt5 组件，以及项目内配置、工具函数和自定义 YOLO 创建函数。

调用 `ensure_qt_resources()` 后再导入 `Ui_MainWindow`，这样如果 `ui_sources.qrc` 或图片资源更新，资源模块可以先自动重新生成。

#### 2. `FixedPopupComboBox`

这是对 `QComboBox` 的小封装。它重写 `showPopup()`，让下拉列表宽度和控件自身宽度一致，避免模型名称过长时弹出层尺寸异常。

#### 3. `MainWindow.__init__()`

构造函数完成三件事：

- 创建并设置 UI：`self.ui = Ui_MainWindow()`，然后 `self.ui.setupUi(self)`。
- 调用 `initMain()` 初始化状态、模型、字体、表格。
- 调用 `signalconnect()` 绑定按钮和控件事件。

最后读取 `style.css` 并应用到窗口。

#### 4. `signalconnect()`

这个函数把界面动作和业务函数连接起来：

- 打开图片按钮连接 `open_img()`。
- 类别下拉框连接 `combox_change()`。
- 模型下拉框连接 `switch_detection_model()`。
- 表格点击连接 `table_row_click()`。
- 保存按钮连接 `save_detect_result()`。
- 退出按钮连接 `QCoreApplication.quit()`。
- 文件夹按钮连接 `detact_batch_imgs()`。

因此，用户在界面上的所有主要操作都从这里进入业务逻辑。


#### 10. `open_img()`

这是单张图片检测流程：

1. 弹出文件选择框。
2. 读取图片并清空旧检测记录。
3. 调用当前模型检测图片。
4. 记录推理耗时。
5. 从 `results.boxes` 中提取坐标、类别和置信度。
6. 使用 `results.plot()` 得到绘制后的图像。
7. 显示图像，更新路径输入框。
8. 追加检测记录并刷新类别筛选和表格。

这是桌面应用最核心的用户路径。

#### 11. `detact_batch_imgs()`

这是文件夹批量图片检测流程。函数名里 `detact` 是拼写错误，但不影响运行。

它会：

- 弹出文件夹选择框。
- 遍历文件夹下 jpg、png、jpeg、bmp 图片。
- 对每张图片调用模型检测。
- 把检测结果累积到 `self.all_detections`。
- 每处理一张图就刷新显示区，并调用 `QApplication.processEvents()` 让界面及时响应。
- 最后刷新类别筛选和表格。

批量检测不会在每张图后立即写文件，保存动作由 `save_detect_result()` 统一处理。

#### 12. `draw_rect_and_tabel()`

这个函数手动读取 `results.boxes`，使用 `tools.drawRectBox()` 绘制中文标签，并更新界面中的目标数量、置信度和坐标。

当前主流程更多使用 `results.plot()` 和新的检测记录体系，因此这个函数更像是早期实现遗留或备用函数。

#### 13. `save_detect_result()`

保存逻辑根据当前输入是单张图片还是文件夹分两种：

- 单张图片：
  - 保存当前绘制后的检测图。
  - 导出只包含该图片记录的 CSV 报表。
- 文件夹：
  - 重新遍历所有图片并调用模型检测。
  - 保存每张图片的检测结果图。
  - 汇总所有图片的检测记录，导出一个批量 CSV 报表。

这个函数会检查是否有输入路径、是否已有检测图，并通过消息框提示保存结果。

#### 14. 主入口

文件末尾创建 `QApplication`，实例化 `MainWindow`，显示窗口并进入 Qt 事件循环。

因此，如果直接运行：

```bash
python -m industrial_inspection.app.main_program
```

也可以启动桌面端，只是少了根目录启动器的 Conda 和 Qt 环境兜底。

## 六、UI 资源与界面文件

### `src/industrial_inspection/ui/__init__.py`

这是空的包初始化文件，用于标识 `ui` 是 Python 子包。没有业务逻辑。

### `src/industrial_inspection/ui/QssLoader.py`

这是一个极简 QSS 读取工具。`QSSLoader.read_qss_file()` 接收样式文件路径，按 UTF-8 读取并返回字符串。

主窗口中调用它读取 `style.css`，再通过 `self.setStyleSheet()` 应用到 PyQt 界面。

### `src/industrial_inspection/ui/resource_sync.py`

这个文件负责自动同步 Qt 资源文件。

核心函数 `ensure_qt_resources()` 的逻辑：

1. 如果 `ui_sources.qrc` 不存在，直接返回 `False`。
2. 解析 qrc XML，找出所有被引用的图片资源。
3. 比较 qrc 和图片资源的最新修改时间，以及编译产物 `ui_sources_rc.py` 的修改时间。
4. 如果编译产物已经是最新的，返回 `False`。
5. 如果资源更新了，则运行：

```bash
python -m PyQt5.pyrcc_main ui_sources.qrc -o ui_sources_rc.py
```

6. 编译失败时抛出异常，成功时返回 `True`。

这个设计让开发者替换图标或修改 qrc 后，不必手动执行 pyrcc 命令。

### `src/industrial_inspection/ui/UiMain.py`

这是由 Qt Designer 的 `.ui` 文件生成的 Python 界面代码。文件顶部也明确提示：手动修改会在重新生成时丢失。

主要内容：

- `Ui_MainWindow.setupUi()` 创建所有控件、设置位置、大小、字体、图标和对象名。
- 主窗口固定为 `1250×830`。
- 左侧区域：
  - `label_show` 用于显示待检测图片和检测结果图。
  - `tableWidget` 用于显示检测结果明细，包括序号、文件路径、类别、置信度、坐标。
- 右侧区域：
  - `PiclineEdit` 显示当前图片或文件夹路径。
  - `PicBtn` 选择图片。
  - `FilesBtn` 选择文件夹。
  - `comboBox` 用于按目标类别筛选。
  - `label_nums`、`time_lb`、`label_conf` 显示目标数、耗时、置信度。
  - `label_xmin`、`label_ymin`、`label_xmax`、`label_ymax` 显示检测框坐标。
  - `SaveBtn` 和 `ExitBtn` 负责保存和退出。
- `retranslateUi()` 设置窗口标题、分组标题、表头和按钮文本。
- 末尾导入 `ui_sources_rc`，让 `:/icons/...` 形式的 Qt 资源路径可用。

业务逻辑不应该写在这个文件里。真正的事件绑定和检测逻辑在 `app/main_program.py`。

### `src/industrial_inspection/ui/UiMain.ui`

这是 Qt Designer 原始 UI XML 文件。它描述控件层级、几何位置、字体、标题、图标和资源引用。

它和 `UiMain.py` 的关系是：

- `UiMain.ui` 是源文件，适合用 Qt Designer 可视化编辑。
- `UiMain.py` 是从 `.ui` 生成的 Python 文件，供程序运行时导入。

如果要调整布局，推荐修改 `.ui` 后重新生成 `UiMain.py`，而不是直接手改生成文件。

### `src/industrial_inspection/ui/style.css`

这是 PyQt 的 QSS 样式表，不是浏览器 CSS，但语法很像。

当前样式主要做了：

- 给 `QGroupBox` 设置边框。
- 给 `groupBox`、`groupBox_2`、`groupBox_4` 设置浅色背景、边框和圆角。
- 给 `SaveBtn`、`ExitBtn` 设置按钮背景和圆角。
- 给 `#MainWindow` 设置浅蓝背景。

主程序通过 `QSSLoader.read_qss_file()` 读取它，并应用到整个主窗口。

### `src/industrial_inspection/ui/ui_sources.qrc`

这是 Qt 资源清单文件。它把图片资源注册到 Qt 的虚拟资源路径中。

- `ui_imgs/2.png`
- `ui_imgs/icons/目标检测.png`
- `ui_imgs/icons/保存.png`
- `ui_imgs/icons/退出.png`
- `ui_imgs/icons/folder.png`
- `ui_imgs/icons/img.png`

注册后，UI 代码就可以用 `:/icons/ui_imgs/icons/img.png` 这种路径引用图标，而不必依赖运行时的相对文件路径。

### `src/industrial_inspection/ui/ui_sources_rc.py`

这是由 `ui_sources.qrc` 编译生成的 Python 资源模块。里面包含大量二进制图片数据，以及资源树结构。

关键函数：

- `qInitResources()`：向 Qt 注册资源数据。
- `qCleanupResources()`：从 Qt 注销资源数据。

文件末尾自动调用 `qInitResources()`，所以只要导入该模块，资源就能在 Qt 中使用。

这个文件很长且不可读是正常现象，因为图片被编码进了 Python 字节串。不要手动维护它，应通过 `resource_sync.py` 或 `pyrcc5` 重新生成。


## 七、自定义模型模块

### `src/industrial_inspection/custom_models/__init__.py`

这是自定义模型子包的公开接口文件，同时处理旧权重兼容问题。

主要逻辑：

- 导入 `factory`、`modules`、`ultralytics_adapter`。
- 使用 `sys.modules.setdefault()` 把当前包别名注册为 `custom_models`。

为什么要这样做：

有些旧 checkpoint 可能在保存时记录了模块路径 `custom_models.modules.BiFPNAdd2`，而当前项目真实路径是 `industrial_inspection.custom_models.modules.BiFPNAdd2`。加载这类权重时，PyTorch 反序列化会按旧路径找类。这里设置别名，可以让旧权重继续加载。

最后导出：

- `create_yolo`
- `create_train_model`
- `register_custom_yolo_modules`

### `src/industrial_inspection/custom_models/modules.py`

这个文件定义项目新增的 BiFPN 特征融合模块。

核心类是 `_BiFPNAdd`：

- 继承 `torch.nn.Module`。
- `weights` 是可学习参数，长度等于输入特征图数量。
- `_normalize_weights()` 先用 `relu` 保证权重非负，再除以权重和加 `eps`，得到归一化融合权重。
- `forward()` 接收多个特征图，检查输入数量是否正确，然后按权重加权求和，最后经过 `SiLU` 激活。

派生类：

- `BiFPNAdd2`：固定接收 2 个输入特征图。
- `BiFPNAdd3`：固定接收 3 个输入特征图。

这两个类对应模型 YAML 中的 `BiFPNAdd2` 和 `BiFPNAdd3`。它们的作用是替代简单 `Concat`，让模型自己学习不同尺度特征的贡献比例。

### `src/industrial_inspection/custom_models/ultralytics_adapter.py`

这是自定义模型能被 Ultralytics 识别的关键文件。默认 Ultralytics 的 `parse_model()` 不认识 `BiFPNAdd2`、`BiFPNAdd3`，也不一定把项目需要的 CBAM 名称暴露在 `tasks` 命名空间中，所以这里进行了适配。

核心函数 `_custom_parse_model(d, ch, verbose=True)`：

- 接收 YOLO 模型 YAML 解析后的字典 `d` 和输入通道 `ch`。
- 读取 `nc`、`activation`、`scales`、`depth_multiple`、`width_multiple` 等配置。
- 逐层遍历 `backbone + head`。
- 根据 YAML 中的模块名找到对应 Python 类。
- 按 Ultralytics 规则处理深度倍率、宽度倍率、重复层数、输入输出通道。
- 对常规模块如 `Conv`、`C2f`、`SPPF`、`Concat`、`Detect` 使用原 YOLO 解析逻辑。
- 对 `CBAM`、`ChannelAttention`、`SpatialAttention` 进行单独参数适配。
- 对 `BiFPNAdd2` 和 `BiFPNAdd3` 做特别处理：
  - 检查输入必须是列表。
  - 检查输入数量必须分别为 2 或 3。
  - 检查所有输入特征图通道数必须相同。
  - 把通道数作为构造参数传入模块。
- 给每一层记录索引、来源层、模块类型和参数量。
- 返回 `nn.Sequential(*layers)` 和需要保存的中间层索引。

`register_custom_yolo_modules()`：

- 防止重复 patch。
- 把 `CBAM`、`ChannelAttention`、`SpatialAttention`、`BiFPNAdd2`、`BiFPNAdd3` 注册到 `ultralytics.nn.tasks`。
- 保存原始 `tasks.parse_model`。
- 用 `_custom_parse_model` 替换 `tasks.parse_model`。

这是一种 monkey patch。好处是能继续使用 Ultralytics 的 `YOLO()`、`model.train()`、`model.predict()` 等生态；代价是它依赖 Ultralytics 内部 API，升级 Ultralytics 版本时需要重点回归测试。

### `src/industrial_inspection/custom_models/factory.py`

这是创建 YOLO 模型的统一工厂。

函数：

- `create_yolo(model_source, task="detect")`：
  - 先调用 `register_custom_yolo_modules()` 注册自定义模块。
  - 再导入并实例化 `ultralytics.YOLO`。
  - 如果指定 `task`，则传给 YOLO。
- `create_train_model(model_source, pretrained_weights=None)`：
  - 先按模型 YAML 创建检测模型。
  - 如果提供预训练权重，则调用 `model.load()` 加载。

项目中凡是加载模型，都应该走这里，而不是直接调用 `YOLO()`。这样可以保证自定义模块在加载模型前已经注册。

## 八、训练代码

### `src/industrial_inspection/training/__init__.py`

它把 `train.main` 导出为 `train_main`，便于其他代码从训练包导入训练入口。

### `src/industrial_inspection/training/train.py`

这是单个模型训练的主模块。它负责解析参数、寻找默认数据和权重、解析数据集路径、创建自定义 YOLO 模型，并调用 Ultralytics 的训练 API。

#### 默认路径与配置

- `DEFAULT_MODEL_CONFIG`：默认使用 `yolov8n_neu_bifpn_attention.yaml`。
- `DEFAULT_TRAIN_PROJECT`：默认训练结果保存到 `artifacts/training/钢材表面缺陷模型`。
- `resolve_latest_archived_best()`：在训练归档目录中找最新的 `weights/best.pt`。
- `resolve_default_data_config()`：优先使用 `data/prepared/neu_det.yaml`，否则使用 `configs/datasets/neu_det.yaml`。
- `resolve_default_pretrained()`：优先选择默认检测权重、最新归档 best、预训练 yolov8n，按存在情况返回。

这些函数让训练脚本在“已训练过”和“第一次训练”两种状态下都能自动找到合理默认值。

#### 数据配置解析

`resolve_dataset_config(data_config)` 读取 YAML 后，把 `path`、`train`、`val`、`test` 都解析成绝对路径，并把解析后的 YAML 写到 `artifacts/logs/*.resolved.yaml`。

原因是 Ultralytics 对相对路径的解释可能受当前工作目录影响。写出 resolved YAML 可以减少训练时找不到数据集的风险。

#### 训练设备与输出路径

- `resolve_training_device()`：如果用户传了 `--device` 就用用户值，否则 CUDA 可用时用 GPU 0，不可用时用 CPU。
- `resolve_cli_path()`：把 CLI 传入的相对路径转换为项目根目录下的绝对路径。
- `generate_auto_run_name()`：用模型名和时间戳生成运行目录名。
- `resolve_output_target()`：确定训练输出的 project 和 name。

#### `train_model()`

这是最核心的训练函数。

它接收大量训练参数，包括：

- 模型配置、数据配置、预训练权重。
- epochs、batch、imgsz、patience、workers、device。
- 输出目录 project、name。
- 验证、绘图、保存周期、数据比例。
- 优化器、学习率、权重衰减、warmup、cos_lr。
- Mosaic、HSV、MixUp、CopyPaste、旋转、平移、缩放、翻转等增强参数。
- `cls`、`dfl` 损失权重。
- `resume_checkpoint` 断点恢复。

流程：
1. 如果有 `resume_checkpoint`，直接从 checkpoint 创建模型。
2. 否则从模型 YAML 创建训练模型，并可加载预训练权重。
3. 解析数据集 YAML 为绝对路径版本。
4. 解析输出目录和训练设备。
5. 将必填参数写入 `train_kwargs`。
6. 只把非 `None` 的可选参数加入 `train_kwargs`，避免覆盖 Ultralytics 默认行为。
7. 如果是恢复训练，加入 `resume`。
8. 调用 `model.train(**train_kwargs)`。

#### CLI 入口

`parse_args()` 定义了完整命令行参数，`main()` 做路径检查并调用 `train_model()`。

这个文件的设计目标是：既能用默认参数一键训练，也能通过 CLI 精细控制训练策略。

### `src/industrial_inspection/training/ablation_study.py`

这是消融实验编排模块，用于训练和汇总四组模型。

`EXPERIMENTS` 定义四个实验：

- `baseline`：原始 YOLOv8n。
- `attention`：加入 CBAM。
- `bifpn`：加入 BiFPN。
- `bifpn_attention`：同时加入 BiFPN 和 CBAM。

主要函数：

- `parse_args()`：定义消融实验参数，例如 epochs、batch、imgsz、project、prefix、dry-run。
- `collect_metrics(results_csv)`：读取 Ultralytics 训练输出的 `results.csv`，返回最后一行指标。
- `read_completed_epochs()`：从 `results.csv` 读取已完成 epoch。
- `resolve_experiment_status()`：判断某个实验是已完成、可恢复还是需要新开始。
- `build_summary_rows()`：读取所有实验指标，准备汇总行。
- `write_summary()`：输出汇总 CSV。
- `main()`：
  1. 解析数据路径、预训练权重和输出目录。
  2. 遍历四个实验，判断状态。
  3. `--dry-run` 时只打印计划。
  4. 已完成则跳过。
  5. 未完成但有 `last.pt` 则恢复训练。
  6. 调用 `train_model()` 执行训练。
  7. 收集指标并写入 summary。

这个模块解决的是实验可复现和断点续训问题。它把四组模型使用同一数据、同一训练超参数运行，便于论文中对比 BiFPN 和 CBAM 的贡献。

## 九、数据准备代码

### `src/industrial_inspection/data/__init__.py`

它导出 `dataset_prepare.main`，使外部可以从 `industrial_inspection.data` 调用数据准备入口。

### `src/industrial_inspection/data/dataset_prepare.py`

这是项目中逻辑最密集的数据处理模块。它负责从原始 NEU-DET YOLO 数据集生成更适合训练的准备版数据集。

#### 1. 基础常量和数据结构

- `IMAGE_EXTS`：支持的图片后缀。
- `SPLITS`：固定为 `train`、`val`、`test`。
- `OUTPUT_SPLIT_DIR`：输出时把 `val` 映射为 `valid`，符合项目数据目录习惯。

数据类：

- `Box`：表示一条 YOLO 标注框，包含类别、中心点、宽高。提供：
  - `area`：归一化面积。
  - `aspect_ratio`：长宽比。
  - `near_edge()`：判断框是否靠近图像边缘。
  - `is_valid()`：判断框是否在 0 到 1 范围内且宽高有效。
  - `to_xyxy()`：转为左上右下坐标。
- `Record`：表示原始数据中的一张图及其标签、来源 split、类别集合和框列表。
- `OutputRecord`：表示输出数据集中的样本，额外记录输出 split 和样本来源，如 base、background、oversample、hard_negative。

#### 2. 读取原始数据集

- `resolve_dataset_config()`：读取数据集 YAML，将 `path`、`train`、`val`、`test` 解析成绝对路径。
- `parse_label_file()`：读取 YOLO txt 标签，转换成 `Box` 列表。
- `load_records()`：读取某个 split 的图片目录，找到对应 `labels` 目录和同名 txt 标签，生成 `Record`。

这里要求每张图片必须有对应标签文件。如果缺失会直接抛出异常，避免训练集不完整。

#### 3. 分层划分

项目不是简单随机划分，而是尽量保持各类别在 train、val、test 中都有合理分布。

相关函数：

- `allocate_counts()`：按比例分配数量，并处理四舍五入后的余数。
- `class_image_counts()`：统计每类出现在多少张图片里。
- `select_split_for_record()`：根据当前 split 尺寸缺口和类别缺口，给某条样本选择最合适的 split。
- `move_record_between_splits()`：在修复类别缺失时移动样本。
- `repair_missing_classes()`：如果某个 split 缺某类样本，就从其他 split 挪一张过来。
- `stratified_split()`：完整分层划分流程。

`stratified_split()` 会优先处理类别更复杂、稀有类别权重更高的样本，降低少数类集中在某一个 split 的风险。

#### 4. 输出基础数据集

- `count_distribution()`：统计某个记录集合中每类图片数和框数。
- `build_output_dirs()`：创建输出目录，如 `train/images`、`train/labels`。
- `unique_dest_path()`：如果目标文件重名，就自动加后缀，避免覆盖。
- `export_base_dataset()`：把划分后的图片和标签复制到输出目录，并生成 `OutputRecord`。

#### 5. 背景负样本

负样本用于降低误检。

- `add_background_images()`：从指定背景图目录中随机复制一定比例的背景图到训练集，并创建空标签文件。
- `generate_background_pool_from_dataset()`：从已有有缺陷图片中随机裁剪不与真实框相交的 patch，生成伪背景池。
- `normalized_box_to_pixels()` 和 `rect_intersects()` 用于判断裁剪区域是否避开真实缺陷框。

这部分的目标是让模型见到更多“没有缺陷但纹理复杂”的图，从而降低把背景误判为缺陷的概率。

#### 6. 少数类过采样

`oversample_classes()` 会对指定类别重复复制训练样本。默认过采样 `pitted_surface` 和 `scratches`。

流程：

1. 找出训练集中包含目标类别的样本。
2. 根据 `oversample_factor` 计算希望达到的样本数量。
3. 随机选择已有样本复制图片和标签。
4. 输出文件名加入 `__os_类别名_编号`，并把来源记录为 `oversample:类别名`。

它不改变标签内容，只通过重复样本提高少数类在训练中的出现频率。

#### 7. 训练 YAML 和统计报告

- `write_dataset_yaml()`：写出训练用 `neu_det.yaml`，包含 train、val、test 图片路径、类别数和类别名。
- `write_distribution_report()`：写出训练用 `neu_det.yaml`，包含 train、val、test 图片路径、类别数和类别名。
- `write_audit_sample()`：抽取重点类别样本生成审查 CSV，并可复制图片和标签到 `qa/samples`。

这些报告用于训练前质量检查和论文统计。

#### 8. 标注质量检查

- `box_iou()`：计算两个归一化框的 IoU。
- `count_duplicate_pairs()`：统计同类框之间 IoU 过高的重复框。
- `write_label_review_candidates()`：筛选可疑标注样本。

可疑原因包括：
- 空标签。
- 无效框。
- 面积极小框。
- 靠边框。
- 过长或过扁框。
- 重复框。
- 命中重点审查类别。

函数会生成 `qa/label_review_candidates.csv`，并可复制排名靠前的样本供人工复核。

#### 9. 困难负样本挖掘

`mine_hard_negatives()` 用已有模型去检测背景图，如果模型在背景图上预测出了缺陷，那么这些背景图就是“容易误检”的困难负样本。

流程：

1. 遍历困难负样本源目录。
2. 加载指定模型权重。
3. 对每张背景图执行预测。
4. 如果有预测框，则记录最大置信度、平均置信度、预测类别。
5. 按置信度排序，选择前 N 张加入训练集。
6. 为这些图片创建空标签。
7. 写出 `qa/hard_negative_candidates.csv`。

这是一种主动降低误检的训练数据增强策略。

#### 10. CLI 和主流程

`parse_args()` 定义大量命令行参数，包括划分比例、过采样类别、背景图比例、伪背景生成、困难负样本挖掘、审查样本数量等。

`main()` 主流程：

1. 读取并归一化 train、val、test 比例。
2. 读取数据集配置和类别名。
3. 加载所有原始 split 的记录。
4. 执行分层重新划分。
5. 如果是 `--dry-run`，只打印划分统计。
6. 删除并重建输出目录。
7. 复制基础数据集。
8. 执行少数类过采样。
9. 可选生成伪背景池。
10. 添加背景负样本。
11. 可选挖掘困难负样本。
12. 生成审查样本和可疑标注报告。
13. 写训练 YAML 和分布统计报告。
14. 打印最终统计。

需要特别注意：非 dry-run 模式下，如果 `output_root` 已存在，脚本会用 `shutil.rmtree(output_root)` 删除后重建。因此运行前要确认输出目录确实是准备数据集目录。

## 十、模型和数据 YAML 配置

### `configs/datasets/neu_det.yaml`

这是原始数据集配置文件，供训练或数据准备脚本读取。

内容说明：

- `path: data/raw`：数据集根目录。
- `train: train/images`：训练图片目录。
- `val: valid/images`：验证图片目录。
- `test: test/images`：测试图片目录。
- `nc: 6`：类别数为 6。
- `names`：类别名称列表，顺序必须和标签中的类别 id 一致。

类别顺序是：

0. `crazing`
1. `inclusion`
2. `patches`
3. `pitted_surface`
4. `rolled_in_scale`
5. `scratches`

这个顺序会影响训练、推理显示、报表统计和中文名称映射，不能随意调整。

### `configs/models/yolov8n_neu_baseline.yaml`

这是基线 YOLOv8n 模型配置。

结构特点：

- `nc: 6` 表示检测 6 类缺陷。
- `scales` 保留 YOLOv8 的 n、s、m、l、x 缩放配置，但训练默认使用 n 级轻量模型。
- `backbone` 使用标准 YOLOv8n 风格：
  - 多层 `Conv` 下采样。
  - 多个 `C2f` 特征提取模块。
  - 末端 `SPPF` 聚合多尺度上下文。
- `head` 是标准 PAN-FPN 思路：
  - 上采样高层特征。
  - 与浅层特征 `Concat`。
  - 再通过 `C2f` 融合。
  - 最后在 3 个尺度上接 `Detect`。

它是论文和消融实验中的对照组，用来衡量 CBAM 和 BiFPN 的增益。

### `configs/models/yolov8n_neu_attention.yaml`

这是只加入 CBAM 注意力的模型配置。

相比 baseline 的变化：

- 在 backbone 的若干关键位置加入 `CBAM`。
- 在 head 的融合输出后也加入 `CBAM`。
- 检测头仍然是 YOLOv8 的 3 尺度 `Detect`。

设计目的：

- 让模型在通道和空间上更关注缺陷区域。
- 对弱纹理、细长缺陷和背景干扰较强的图像更敏感。
- 保持整体结构接近基线，方便单独评估注意力机制的贡献。

这个 YAML 依赖 `ultralytics_adapter.py` 对 `CBAM` 的注册和解析。

### `configs/models/yolov8n_neu_bifpn.yaml`

这是只加入 BiFPN 融合的模型配置。

相比 baseline 的变化：

- head 中不再只是简单上采样加 `Concat`。
- 先用 `Conv 1×1` 对不同尺度特征做通道对齐。
- 用 `BiFPNAdd2` 融合两个输入特征。
- 用 `BiFPNAdd3` 融合三个输入特征。
- 再接 `C2f` 提取融合后的特征。

设计目的：

- 让不同尺度的特征不是简单拼接，而是可学习加权融合。
- 提升小目标、细长目标和弱纹理目标的多尺度表达。
- 在不大幅增加计算量的情况下改善定位和召回。

这个 YAML 依赖项目自定义的 `BiFPNAdd2` 和 `BiFPNAdd3`。

### `configs/models/yolov8n_neu_bifpn_attention.yaml`

这是最终改进模型配置，同时包含 BiFPN 和 CBAM。

结构特点：

- backbone 末端加入 `CBAM`，强化高层语义特征。
- neck/head 中使用 `BiFPNAdd2` 和 `BiFPNAdd3` 进行可学习多尺度融合。
- 在 BiFPN 融合后的关键输出层继续加入 `CBAM`。
- 最终仍通过 3 个尺度的 `Detect` 输出检测结果。

它对应项目默认训练配置，也是桌面端优先寻找的 `BiFPN + Attention` 模型权重。

从项目设计角度看，它是“多尺度融合改进”和“注意力增强”两条思路的组合版本：

- BiFPN 解决不同尺度特征如何融合的问题。
- CBAM 解决模型应该关注哪些通道和空间区域的问题。

## 十一、部署检查与训练结果之间的关系

项目中有三类权重路径容易混淆：

- `assets/models/pretrained/yolov8n.pt`：官方或基础预训练权重，主要用于迁移训练初始加载。
- `artifacts/checkpoints/best.pt`：桌面端默认检测权重。
- `artifacts/runs/ablation/*/weights/best.pt`：四组消融实验权重，供模型下拉框选择。

训练脚本负责生成新权重，桌面程序负责加载已有权重，部署检查负责确认权重是否存在。

## 十二、建议阅读顺序

如果是第一次读这个项目，建议按这个顺序：

1. `paths.py`：先理解目录约定。
2. `config.py`：理解类别、模型路径和 UI 配置。
3. `fix_and_run.py`：理解程序如何启动。
4. `app/main_program.py`：理解桌面端检测流程。
5. `detect_tools.py`：理解图像显示、绘框和坐标转换。
6. `custom_models/modules.py`：理解 BiFPN 自定义模块。
7. `custom_models/ultralytics_adapter.py`：理解为什么要 patch Ultralytics。
8. `configs/models/*.yaml`：对应理解四种模型结构。
9. `training/train.py`：理解训练入口。
10. `training/ablation_study.py`：理解消融实验。
11. `data/dataset_prepare.py`：理解数据集如何被重新整理。
12. `ui/UiMain.ui` 和 `ui/UiMain.py`：理解界面布局。

这样读会比从 UI 生成文件或数据准备脚本开始更顺，因为项目的路径、配置和模型注册机制是理解后续代码的前提。
