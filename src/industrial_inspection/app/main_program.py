# -*- coding: utf-8 -*-
import csv
import os
import sys
import time
from collections import Counter
#PyQt5 桌面检测系统的主程序，负责界面初始化、模型加载、单图检测、批量检测、结果表格、类别筛选、图片显示和报表导出。
#模块导入与资源初始化
#文件先导入 OpenCV、NumPy、PIL、PyQt5 组件，以及项目内配置、工具函数和自定义 YOLO 创建函数
import cv2
import numpy as np
from PIL import ImageFont
from PyQt5 import QtGui
from PyQt5.QtCore import QCoreApplication, Qt
from PyQt5.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
#项目内配置、工具函数和自定义 YOLO 创建函数。
#调用 `ensure_qt_resources()` 后再导入 `Ui_MainWindow`，
# 这样如果 `ui_sources.qrc` 或图片资源更新，资源模块可以先自动重新生成。
from industrial_inspection import config as Config
from industrial_inspection import detect_tools as tools
from industrial_inspection.custom_models import create_yolo
from industrial_inspection.ui.resource_sync import ensure_qt_resources
from industrial_inspection.ui.QssLoader import QSSLoader
ensure_qt_resources()
from industrial_inspection.ui.UiMain import Ui_MainWindow

#这是对 `QComboBox` 的小封装。它重写 `showPopup()`，
# 让下拉列表宽度和控件自身宽度一致，避免模型名称过长时弹出层尺寸异常。
class FixedPopupComboBox(QComboBox):
    def showPopup(self):
        popup_width = self.width()
        self.view().setMinimumWidth(popup_width)
        self.view().setMaximumWidth(popup_width)
        super().showPopup()

"""
构造函数：
- 创建并设置 UI：`self.ui = Ui_MainWindow()`，然后 `self.ui.setupUi(self)`。
- 调用 `initMain()` 初始化状态、模型、字体、表格。
- 调用 `signalconnect()` 绑定按钮和控件事件。
最后读取 `style.css` 并应用到窗口。
"""
class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.initMain()
        self.signalconnect()

        # 加载css渲染效果
        style_file = Config.UI_CONFIG["style_path"]
        qssStyleSheet = QSSLoader.read_qss_file(style_file)
        self.setStyleSheet(qssStyleSheet)
        #函数把界面动作和业务函数连接起来
        """
        - 打开图片按钮连接 `open_img()`。
        - 类别下拉框连接 `combox_change()`。
        - 模型下拉框连接 `switch_detection_model()`。
        - 表格点击连接 `table_row_click()`。
        - 保存按钮连接 `save_detect_result()`。
        - 退出按钮连接 `QCoreApplication.quit()`。
        - 文件夹按钮连接 `detact_batch_imgs()`。
        用户在界面上的所有主要操作都从这里进入业务逻辑。
        """
    def signalconnect(self):
        self.ui.PicBtn.clicked.connect(self.open_img)
        self.ui.comboBox.activated.connect(self.combox_change)
        self.model_selector.currentTextChanged.connect(self.switch_detection_model)
        self.ui.tableWidget.cellClicked.connect(self.table_row_click)
        self.ui.SaveBtn.clicked.connect(self.save_detect_result)
        self.ui.ExitBtn.clicked.connect(QCoreApplication.quit)
        self.ui.FilesBtn.clicked.connect(self.detact_batch_imgs)
        """
        窗口状态初始化核心：
        - 设置显示区域尺寸。
        - 初始化当前输入路径、检测结果、图片后缀、检测记录、绘制图像、保存图像等变量。
        """
    def initMain(self):
        self.show_width = 770
        self.show_height = 480

        self.org_path = None
        self.results = None
        self.image_suffix = {'jpg', 'png', 'jpeg', 'bmp'}
        self.all_detections = []
        self.filtered_detections = []
        self.draw_img = None
        self.save_img = None
        self.model = None
        self.current_model_name = None
        self.available_models = self._resolve_available_models()#调用 `_resolve_available_models()` 找到存在的模型权重。
        self._setup_model_selector()# 调用 `_setup_model_selector()` 在 UI 中动态加入“检测模型”下拉框。

        # 调用`_load_selected_model()` 加载检测模型
        self._load_selected_model(self.model_selector.currentText())
        # 加载中文字体，用于绘制中文类别标签。
        self.fontC = ImageFont.truetype(
            Config.UI_CONFIG["font_path"],
            Config.UI_CONFIG["font_size"],
            0,
        )

        # 创建 `Colors()` 调色板，用于绘制不同颜色矩形框
        self.colors = tools.Colors()
        # 表格设置结果表格列宽、行高、选择行为和交替背景。
        self.ui.tableWidget.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.ui.tableWidget.verticalHeader().setDefaultSectionSize(40)
        self.ui.tableWidget.setColumnWidth(0, 80)  # 设置列宽
        self.ui.tableWidget.setColumnWidth(1, 200)
        self.ui.tableWidget.setColumnWidth(2, 150)
        self.ui.tableWidget.setColumnWidth(3, 90)
        self.ui.tableWidget.setColumnWidth(4, 230)
        self.ui.tableWidget.setSelectionBehavior(QAbstractItemView.SelectRows)  # 设置表格整行选中
        self.ui.tableWidget.verticalHeader().setVisible(False)  # 隐藏列标题
        self.ui.tableWidget.setAlternatingRowColors(True)  # 表格背景交替

        """
        模型选择相关函数
        这里使用的是项目自定义的 `create_yolo()`，不是直接 `YOLO()`，
        因为项目模型 YAML 和权重可能包含 BiFPNAdd2、BiFPNAdd3、CBAM 等自定义模块。
        """
    #遍历 `Config.MODEL_CHOICES`， 只把实际存在的权重加入下拉列表。如果四组消融权重都不存在，就退回默认模型。
    def _resolve_available_models(self):
        available_models = {}
        for model_name, model_path in Config.MODEL_CHOICES.items():
            if model_path.exists():
                available_models[model_name] = str(model_path)

        if not available_models:
            available_models["默认模型"] = Config.model_path
        return available_models
    #- `_setup_model_selector()`：在已有 UI 的 `groupBox` 中动态创建模型选择控件。
    def _setup_model_selector(self):
        self.model_select_frame = QFrame(self.ui.groupBox)
        self.model_select_frame.setGeometry(25, 82, 370, 42)
        self.model_select_frame.setObjectName("model_select_frame")

        self.model_select_layout = QVBoxLayout(self.model_select_frame)
        self.model_select_layout.setContentsMargins(0, 0, 0, 0)
        self.model_select_layout.setSpacing(0)
        self.model_select_layout.setObjectName("model_select_layout")

        self.model_row_widget = QWidget(self.model_select_frame)
        self.model_row_layout = QVBoxLayout(self.model_row_widget)
        self.model_row_layout.setContentsMargins(0, 0, 0, 0)
        self.model_row_layout.setSpacing(0)
        self.model_select_layout.addWidget(self.model_row_widget)

        self.model_hint_label = QLabel(self.model_row_widget)
        self.model_hint_label.setObjectName("model_hint_label")
        self.model_hint_label.setText("检测模型")
        self.model_hint_label.setGeometry(0, 6, 110, 30)

        self.model_selector = FixedPopupComboBox(self.model_row_widget)
        self.model_selector.setObjectName("model_selector")
        self.model_selector.setGeometry(120, 4, 250, 34)
        model_selector_font = QtGui.QFont()
        model_selector_font.setPointSize(12)  #模型字体大小
        self.model_selector.setFont(model_selector_font)
        self.model_selector.addItems(list(self.available_models.keys()))

    #- `_load_selected_model()`：调用 `create_yolo()` 加载当前权重，并用一张 48×48 的空图预热模型。
    def _load_selected_model(self, model_name):
        model_path = self.available_models.get(model_name)
        if not model_path:
            return
        self.model = create_yolo(model_path, task='detect')
        self.model(np.zeros((48, 48, 3)))  # 预先加载推理模型
        self.current_model_name = model_name
    #`switch_detection_model()`：用户切换下拉框时调用。它会显示等待光标，尝试加载新模型；
    #如果失败，则弹窗提示并恢复旧模型名称。
    def switch_detection_model(self, model_name):
        if not model_name or model_name == self.current_model_name:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._load_selected_model(model_name)
        except Exception as exc:
            QMessageBox.warning(self, '提示', f'模型切换失败：{exc}')
            self.model_selector.blockSignals(True)
            if self.current_model_name in self.available_models:
                self.model_selector.setCurrentText(self.current_model_name)
            self.model_selector.blockSignals(False)
        finally:
            QApplication.restoreOverrideCursor()

        """
        检测记录结构
        好处是后面的表格刷新、类别筛选、详情展示和 CSV 导出都可以复用同一套数据。
        """
       #清空当前所有检测记录。
    def _reset_detection_records(self):
        self.all_detections = []
        self.filtered_detections = []
        self.location_list = []
        self.cls_list = []
        self.conf_list = []

   #把模型输出的坐标、类别、置信度整理成统一记录。
    def _make_detection_records(self, locations, clses, confs, path, name_map=None):
        records = []
        for location, cls, conf in zip(locations, clses, confs):
            cls_id = int(cls)
            conf_text = conf if isinstance(conf, str) else '%.2f %%' % (conf * 100)
            class_name = str(Config.names.get(cls_id, cls_id))
            if isinstance(name_map, dict):
                class_name = str(name_map.get(cls_id, class_name))
            elif isinstance(name_map, (list, tuple)) and cls_id < len(name_map):
                class_name = str(name_map[cls_id])
            """
            把每个检测框统一整理成字典：
            {
                "path": 图片路径,
                "location": [xmin, ymin, xmax, ymax],
                "cls": 类别 id,
                "name": 英文类别名,
                "name_cn": 中文类别名,
                "conf": 置信度文本,
            }
            """
            records.append(
                {
                    "path": str(path),
                    "location": [int(v) for v in location],
                    "cls": cls_id,
                    "name": class_name,
                    "name_cn": Config.CH_names[cls_id] if cls_id < len(Config.CH_names) else str(cls_id),
                    "conf": conf_text,
                }
            )
        return records
    #追加到 `self.all_detections`。
    def _append_detection_records(self, locations, clses, confs, path, name_map=None):
        self.all_detections.extend(
            self._make_detection_records(locations, clses, confs, path, name_map=name_map)
        )
    #直接从 Ultralytics `results` 对象生成记录。
    def _make_records_from_results(self, results, path):
        locations = results.boxes.xyxy.tolist()
        clses = results.boxes.cls.tolist()
        confs = results.boxes.conf.tolist()
        return self._make_detection_records(
            locations,
            clses,
            confs,
            path,
            name_map=results.names,
        )
    """
    报表导出相关函数
    文件使用 `utf-8-sig` 编码，方便 Excel 直接打开中文。
    """
    #`_list_detectable_images()`：列出文件夹中支持检测的图片。
    def _list_detectable_images(self, directory):
        image_paths = []
        for file_name in sorted(os.listdir(directory)):
            full_path = os.path.join(directory, file_name)
            suffix = os.path.splitext(file_name)[-1].lower().lstrip('.')
            if os.path.isfile(full_path) and suffix in self.image_suffix:
                image_paths.append(full_path)
        return image_paths
    
    #`_build_report_path()`：根据输入文件或文件夹名生成带时间戳的 CSV 文件名。
    def _build_report_path(self, source_path):
        base_name = os.path.splitext(os.path.basename(source_path.rstrip("\\/")))[0]
        if not base_name:
            base_name = "detection"
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        report_name = f"{base_name}_detect_report_{timestamp}.csv"
        return os.path.join(Config.save_path, report_name)
    
    #`_export_detection_report()`：写出完整检测统计报表。
    def _export_detection_report(self, report_path, records, image_paths, mode_name):
        os.makedirs(Config.save_path, exist_ok=True)
        image_paths = [str(path) for path in image_paths]
        record_count_by_cls = Counter(record["cls"] for record in records)
        defect_image_count = len({record["path"] for record in records})
        total_images = len(image_paths)
        total_defects = len(records)
        avg_defects = total_defects / total_images if total_images else 0

        known_cls_ids = set(Config.DEFECT_NAMES.keys())
        known_cls_ids.update(record_count_by_cls.keys())
        class_rows = []
        for cls_id in sorted(known_cls_ids):
            count = record_count_by_cls.get(cls_id, 0)
            percent = (count / total_defects * 100) if total_defects else 0
            record_name = next((record["name"] for record in records if record["cls"] == cls_id), str(cls_id))
            class_rows.append(
                [
                    cls_id,
                    Config.DEFECT_NAMES.get(cls_id, record_name),
                    Config.DEFECT_NAMES_CN.get(cls_id, str(cls_id)),
                    count,
                    "%.2f %%" % percent,
                ]
            )
        """
        CSV 报表包含三部分：
        - 总体统计：导出时间、模式、模型、输入路径、图片数量、检测目标总数、有缺陷图片数、无缺陷图片数、平均目标数。
        - 类别统计：每个类别的数量和占比。
        - 检测明细：每个检测框的图片路径、类别、置信度和坐标。
        """
        with open(report_path, "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["检测结果统计报表"])
            writer.writerow(["导出时间", time.strftime("%Y-%m-%d %H:%M:%S")])
            writer.writerow(["导出模式", mode_name])
            writer.writerow(["检测模型", self.current_model_name or ""])
            writer.writerow(["输入路径", self.org_path or ""])
            writer.writerow(["导出图片数量", total_images])
            writer.writerow(["检测目标总数", total_defects])
            writer.writerow(["存在缺陷图片数量", defect_image_count])
            writer.writerow(["无缺陷图片数量", max(total_images - defect_image_count, 0)])
            writer.writerow(["平均每张图片目标数", "%.2f" % avg_defects])
            writer.writerow([])

            writer.writerow(["类别统计"])
            writer.writerow(["类别ID", "类别英文", "类别中文", "数量", "占比"])
            writer.writerows(class_rows)
            writer.writerow([])

            writer.writerow(["检测明细"])
            writer.writerow(["序号", "图片路径", "类别ID", "类别英文", "类别中文", "置信度", "xmin", "ymin", "xmax", "ymax"])
            for idx, record in enumerate(records, start=1):
                location = record["location"]
                writer.writerow(
                    [
                        idx,
                        record["path"],
                        record["cls"],
                        record["name"],
                        record["name_cn"],
                        record["conf"],
                        location[0],
                        location[1],
                        location[2],
                        location[3],
                    ]
                )
        return report_path
    """
    界面刷新与筛选函数
    解决批量检测时一个表格中包含多张图片、多类缺陷的问题。用户可以按类别筛选，也可以点击表格查看单个目标。
    """
    #`_refresh_combo_options()`：根据当前检测到的类别动态刷新类别下拉框。
    def _refresh_combo_options(self, selected_name='全部'):
        choose_list = ['全部']
        for each in self.all_detections:
            name = each["name"]
            if name not in choose_list:
                choose_list.append(name)
        self.ui.comboBox.blockSignals(True)
        self.ui.comboBox.clear()
        self.ui.comboBox.addItems(choose_list)
        if selected_name in choose_list:
            self.ui.comboBox.setCurrentText(selected_name)
        else:
            self.ui.comboBox.setCurrentIndex(0)
            selected_name = '全部'
        self.ui.comboBox.blockSignals(False)
        return selected_name
    #_clear_detection_detail()`：清空置信度和坐标标签。
    def _clear_detection_detail(self):
        self.ui.label_conf.setText('')
        self.ui.label_xmin.setText('')
        self.ui.label_ymin.setText('')
        self.ui.label_xmax.setText('')
        self.ui.label_ymax.setText('')

    #_show_cvimg()`：缩放 OpenCV 图像并显示到 `label_show`。
    def _show_cvimg(self, img):
        if img is None:
            return
        self.img_width, self.img_height = self.get_resize_size(img)
        resize_cvimg = cv2.resize(img, (self.img_width, self.img_height))
        pix_img = tools.cvimg_to_qpiximg(resize_cvimg)
        self.ui.label_show.setPixmap(pix_img)
        self.ui.label_show.setAlignment(Qt.AlignCenter)

    #根据某条记录重新读取图片，并只画该记录对应的框。
    def _render_single_detection_image(self, record):
        path = record["path"]
        if not os.path.isfile(path):
            return None

        suffix = os.path.splitext(path)[-1].lower().lstrip('.')
        if suffix not in self.image_suffix:
            return None

        now_img = tools.img_cvread(path)
        color = self.colors(record["cls"], True)
        now_img = tools.drawRectBox(now_img, record["location"], record["name_cn"], self.fontC, color)
        return now_img
    
    #_show_record_detail()`：在界面展示某条检测记录的图片、置信度和坐标。
    def _show_record_detail(self, record):
        if not record:
            self._clear_detection_detail()
            return

        now_img = self._render_single_detection_image(record)
        if now_img is not None:
            self.draw_img = now_img
            self._show_cvimg(now_img)
            self.ui.PiclineEdit.setText(record["path"])

        self.ui.label_conf.setText(str(record["conf"]))
        self.ui.label_xmin.setText(str(record["location"][0]))
        self.ui.label_ymin.setText(str(record["location"][1]))
        self.ui.label_xmax.setText(str(record["location"][2]))
        self.ui.label_ymax.setText(str(record["location"][3]))
    
    #_refresh_table_with_records()`：把记录列表写入表格。
    def _refresh_table_with_records(self, records):
        self.ui.tableWidget.setRowCount(0)
        self.ui.tableWidget.clearContents()

        for idx, record in enumerate(records, start=1):
            row_count = self.ui.tableWidget.rowCount()
            self.ui.tableWidget.insertRow(row_count)
            item_id = QTableWidgetItem(str(idx))
            item_id.setTextAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
            item_path = QTableWidgetItem(record["path"])
            item_cls = QTableWidgetItem(record["name_cn"])
            item_cls.setTextAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
            item_conf = QTableWidgetItem(str(record["conf"]))
            item_conf.setTextAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
            item_location = QTableWidgetItem(str(record["location"]))

            self.ui.tableWidget.setItem(row_count, 0, item_id)
            self.ui.tableWidget.setItem(row_count, 1, item_path)
            self.ui.tableWidget.setItem(row_count, 2, item_cls)
            self.ui.tableWidget.setItem(row_count, 3, item_conf)
            self.ui.tableWidget.setItem(row_count, 4, item_location)

        if records:
            self.ui.tableWidget.selectRow(0)
    #_apply_name_filter()`：按类别名筛选检测记录，并刷新表格和详情区域。
    def _apply_name_filter(self, selected_name='全部'):
        selected_name = self._refresh_combo_options(selected_name=selected_name)
        if selected_name == '全部':
            self.filtered_detections = list(self.all_detections)
        else:
            self.filtered_detections = [x for x in self.all_detections if x["name"] == selected_name]

        self._refresh_table_with_records(self.filtered_detections)
        self.ui.label_nums.setText(str(len(self.filtered_detections)))

        if self.filtered_detections:
            self._show_record_detail(self.filtered_detections[0])
        else:
            self._clear_detection_detail()

    #table_row_click()`：点击表格某行时，展示该行记录的检测图。
    def table_row_click(self, row, column):
        if row < 0:
            return
        if row >= len(self.filtered_detections):
            return
        self._show_record_detail(self.filtered_detections[row])


    """
    单张图片检测流程：
    1. 弹出文件选择框。
    2. 读取图片并清空旧检测记录。
    3. 调用当前模型检测图片。
    4. 记录推理耗时。
    5. 从 `results.boxes` 中提取坐标、类别和置信度。
    6. 使用 `results.plot()` 得到绘制后的图像。
    7. 显示图像，更新路径输入框。
    8. 追加检测记录并刷新类别筛选和表格。
    """
    def open_img(self):
        # 弹出的窗口名称：'打开图片'
        # 默认打开的目录：'./'
        # 只能打开.jpg与.gif结尾的图片文件
        # file_path, _ = QFileDialog.getOpenFileName(self.ui.centralwidget, '打开图片', './', "Image files (*.jpg *.gif)")
        file_path, _ = QFileDialog.getOpenFileName(None, '打开图片', './', "Image files (*.jpg *.jepg *.png)")
        if not file_path:
            return

        self.ui.comboBox.setDisabled(False)
        self.org_path = file_path
        self.org_img = tools.img_cvread(self.org_path)
        self._reset_detection_records()

        # 目标检测
        t1 = time.time()
        self.results = self.model(self.org_path)[0]
        t2 = time.time()
        take_time_str = '{:.3f} s'.format(t2 - t1)
        self.ui.time_lb.setText(take_time_str)

        location_list = self.results.boxes.xyxy.tolist()
        self.location_list = [list(map(int, e)) for e in location_list]
        cls_list = self.results.boxes.cls.tolist()
        self.cls_list = [int(i) for i in cls_list]
        self.conf_list = self.results.boxes.conf.tolist()
        self.conf_list = ['%.2f %%' % (each*100) for each in self.conf_list]

        now_img = self.results.plot()
        self.draw_img = now_img
        self.save_img = now_img
        self._show_cvimg(now_img)
        # 设置路径显示
        self.ui.PiclineEdit.setText(self.org_path)
        self._append_detection_records(
            self.location_list,
            self.cls_list,
            self.conf_list,
            self.org_path,
            name_map=self.results.names,
        )
        self._apply_name_filter('全部')

    """
    文件夹批量图片检测流程。
    - 弹出文件夹选择框。
    - 遍历文件夹下 jpg、png、jpeg、bmp 图片。
    - 对每张图片调用模型检测。
    - 把检测结果累积到 `self.all_detections`。
    - 每处理一张图就刷新显示区，并调用 `QApplication.processEvents()` 让界面及时响应。
    - 最后刷新类别筛选和表格。
    批量检测不会在每张图后立即写文件，保存动作由 `save_detect_result()` 统一处理。
    """
    def detact_batch_imgs(self):
        directory = QFileDialog.getExistingDirectory(self,
                                                      "选取文件夹",
                                                      "./")  # 起始路径
        if not  directory:
            return
        self.org_path = directory
        self.ui.comboBox.setDisabled(False)
        self._reset_detection_records()
        img_suffix = ['jpg','png','jpeg','bmp']
        for file_name in os.listdir(directory):
            full_path = os.path.join(directory,file_name)
            if os.path.isfile(full_path) and file_name.split('.')[-1].lower() in img_suffix:
                img_path = full_path
                self.org_img = tools.img_cvread(img_path)
                # 目标检测
                t1 = time.time()
                self.results = self.model(img_path)[0]
                t2 = time.time()
                take_time_str = '{:.3f} s'.format(t2 - t1)
                self.ui.time_lb.setText(take_time_str)

                location_list = self.results.boxes.xyxy.tolist()
                self.location_list = [list(map(int, e)) for e in location_list]
                cls_list = self.results.boxes.cls.tolist()
                self.cls_list = [int(i) for i in cls_list]
                self.conf_list = self.results.boxes.conf.tolist()
                self.conf_list = ['%.2f %%' % (each * 100) for each in self.conf_list]

                now_img = self.results.plot()

                self.draw_img = now_img
                self.save_img = now_img
                self._show_cvimg(now_img)
                # 设置路径显示
                self.ui.PiclineEdit.setText(img_path)
                self._append_detection_records(
                    self.location_list,
                    self.cls_list,
                    self.conf_list,
                    img_path,
                    name_map=self.results.names,
                )
                QApplication.processEvents()  #刷新页面

        self._apply_name_filter('全部')

    # def draw_rect_and_tabel(self, results, img):
    #     now_img = img.copy()
    #     location_list = results.boxes.xyxy.tolist()
    #     self.location_list = [list(map(int, e)) for e in location_list]
    #     cls_list = results.boxes.cls.tolist()
    #     self.cls_list = [int(i) for i in cls_list]
    #     self.conf_list = results.boxes.conf.tolist()
    #     self.conf_list = ['%.2f %%' % (each * 100) for each in self.conf_list]

    #     for loacation, type_id, conf in zip(self.location_list, self.cls_list, self.conf_list):
    #         type_id = int(type_id)
    #         color = self.colors(int(type_id), True)
    #         now_img = tools.drawRectBox(now_img, loacation, Config.CH_names[type_id], self.fontC, color)

    #     self._show_cvimg(now_img)
    #     self.ui.PiclineEdit.setText(self.org_path)

    #     target_nums = len(self.cls_list)
    #     self.ui.label_nums.setText(str(target_nums))
    #     if target_nums >= 1:
    #         self.ui.label_conf.setText(str(self.conf_list[0]))
    #         self.ui.label_xmin.setText(str(self.location_list[0][0]))
    #         self.ui.label_ymin.setText(str(self.location_list[0][1]))
    #         self.ui.label_xmax.setText(str(self.location_list[0][2]))
    #         self.ui.label_ymax.setText(str(self.location_list[0][3]))
    #     else:
    #         self._clear_detection_detail()

    #     return now_img

    #响应下拉框变化读取 comboBox 当前选中的文字。
    #调用 self._apply_name_filter(com_text)，按类别名称过滤检测记录或显示内容。
    def combox_change(self):
        com_text = self.ui.comboBox.currentText()
        self._apply_name_filter(com_text)
    #计算图片等比例缩放后的显示尺寸
    """
    据图片宽高比和界面显示区域 self.show_width / self.show_height 的比例比较。
    如果图片更“宽”，就以显示区域宽度为准缩放高度。
    如果图片更“高”，就以显示区域高度为准缩放宽度。
    返回适合界面显示且不变形的 (self.img_width, self.img_height)
    """
    def get_resize_size(self, img):
        _img = img.copy()
        img_height, img_width , depth= _img.shape
        ratio = img_width / img_height
        if ratio >= self.show_width / self.show_height:
            self.img_width = self.show_width
            self.img_height = int(self.img_width / ratio)
        else:
            self.img_height = self.show_height
            self.img_width = int(self.img_height * ratio)
        return self.img_width, self.img_height
    
    #保存检测结果
    """
    判断有没有打开图片或文件夹
    如果 self.org_path 为空，说明用户还没选择图片/文件夹，直接提示并退出。
    """
    def save_detect_result(self):
        if not self.org_path:
            QMessageBox.about(self, '提示', '当前没有可保存的图片结果，请先打开图片或图片文件夹！')
            return
        
        #创建保存目录
        #使用 os.makedirs(Config.save_path, exist_ok=True) 确保结果保存路径存在。
        os.makedirs(Config.save_path, exist_ok=True)
        if os.path.isfile(self.org_path):
            if self.save_img is None and self.draw_img is None:
                QMessageBox.about(self, '提示', '当前没有可保存的图片结果，请先完成图片检测！')
                return
            
            #如果当前输入是单张图片
            # 检查是否已有检测结果图。保存图片为：原文件名_detect_result.扩展名
            # 保存路径在 Config.save_path 下。 同时导出该图片对应的检测记录 CSV。
            # 最后弹窗提示图片和报表保存成功。
            file_name = os.path.basename(self.org_path)
            name, ext = os.path.splitext(file_name)
            save_name = f'{name}_detect_result{ext}'
            save_img_path = os.path.join(Config.save_path, save_name)
            cv2.imwrite(save_img_path, self.save_img if self.save_img is not None else self.draw_img)
            records = [record for record in self.all_detections if record["path"] == self.org_path]
            report_path = self._export_detection_report(
                self._build_report_path(self.org_path),
                records,
                [self.org_path],
                "单张图片",
            )
            QMessageBox.about(
                self,
                '提示',
                '图片和检测结果统计报表保存成功!\n图片路径:{}\n报表路径:{}'.format(save_img_path, report_path),
            )
            return

        saved_count = 0
        export_records = []
        image_paths = self._list_detectable_images(self.org_path)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for full_path in image_paths:
                file_name = os.path.basename(full_path)
                name, ext = os.path.splitext(file_name)
                save_name = f'{name}_detect_result{ext}'
                save_img_path = os.path.join(Config.save_path, save_name)
                results = self.model(full_path)[0]
                now_img = results.plot()
                cv2.imwrite(save_img_path, now_img)
                export_records.extend(self._make_records_from_results(results, full_path))
                saved_count += 1
        finally:
            QApplication.restoreOverrideCursor()

        # 如果当前输入是文件夹
        # 找出文件夹内支持的图片。对每张图片重新调用模型检测。
        # 用 results.plot() 生成带检测框的图。保存每张检测结果图。
        # 汇总所有检测记录并导出 CSV 报表。最后提示批量保存成功。
        if saved_count == 0:
            QMessageBox.about(self, '提示', '当前文件夹中没有可保存的图片文件！')
            return

        report_path = self._export_detection_report(
            self._build_report_path(self.org_path),
            export_records,
            image_paths,
            "图片文件夹",
        )
        QMessageBox.about(
            self,
            '提示',
            '批量图片和检测结果统计报表保存成功!\n文件路径:{}\n报表路径:{}'.format(Config.save_path, report_path),
        )

#创建 `QApplication`，实例化 `MainWindow`，显示窗口并进入 Qt 事件循环。
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
