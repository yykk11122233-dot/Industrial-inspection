# encoding:utf-8
# 工业缺陷检测工具函数模块
# 提供图像处理、绘图、格式转换等功能
#桌面检测系统的图像处理工具箱，负责 OpenCV、PIL、Qt 图像格式之间的转换，以及检测框绘制和坐标转换。
#处在 UI 和图像处理之间，是桌面端检测结果可视化的支撑层。

import cv2
from PyQt5.QtGui import QPixmap, QImage
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import csv
import os
import logging
from typing import Tuple, List, Optional, Union
from pathlib import Path

# 配置日志
logger = logging.getLogger(__name__)

def cv_show(name: str, img: np.ndarray) -> None:
    """
    显示图像（用于调试）

    Args:
        name: 窗口名称
        img: OpenCV图像数组
    """
    try:
        cv2.imshow(name, img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        logger.error(f"显示图像失败: {e}")


def drawRectBox(
    image: np.ndarray,
    rect: List[int],
    addText: str,
    fontC: ImageFont.FreeTypeFont,
    color: Tuple[int, int, int],
) -> np.ndarray:
    """
    在图像上绘制矩形框和标签

    Args:
        image: 原始图像
        rect: 矩形框坐标 [x1, y1, x2, y2]
        addText: 标签文本
        fontC: PIL字体对象
        color: BGR颜色元组

    Returns:
        绘制后的图像
    """
    try:
        # 确保坐标为整数
        x1, y1, x2, y2 = map(int, rect[:4])

        # 绘制矩形框
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        img_h, img_w = image.shape[:2]

        # 计算文本大小并为不同字体度量结果做兜底
        bbox_left = 0
        bbox_top = 0
        try:
            bbox_left, bbox_top, bbox_right, bbox_bottom = fontC.getbbox(addText)
            text_width = max(1, bbox_right - bbox_left)
            text_height = max(1, bbox_bottom - bbox_top)
        except Exception:
            text_width = max(1, len(addText) * 12)
            text_height = 22

        pad_x, pad_y = 6, 4
        label_w = text_width + pad_x * 2
        label_h = text_height + pad_y * 2

        # 先尝试放在锚框上方；若上方不可见，则放到锚框内侧顶部，避免标签被遮挡或裁切
        bg_x1 = max(0, min(x1, max(0, img_w - label_w)))
        bg_y1 = y1 - label_h
        if bg_y1 < 0:
            inside_top = y1 + 1
            if inside_top + label_h <= y2:
                bg_y1 = inside_top
            else:
                bg_y1 = max(0, min(y1, max(0, img_h - label_h)))
        else:
            bg_y1 = min(bg_y1, max(0, img_h - label_h))

        bg_x2 = min(img_w - 1, bg_x1 + label_w)
        bg_y2 = min(img_h - 1, bg_y1 + label_h)
        cv2.rectangle(image, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1, cv2.LINE_AA)

        # 使用PIL绘制标签文本
        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        text_x = bg_x1 + pad_x - bbox_left
        text_y = bg_y1 + pad_y - bbox_top
        draw.text((text_x, text_y), addText, (255, 255, 255), font=fontC)

        # 转回OpenCV格式
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        logger.error(f"绘制矩形框失败: {e}")
        return image


def img_cvread(path: Union[str, Path]) -> Optional[np.ndarray]:
    """
    读取图像文件（支持中文路径）

    Args:
        path: 图像文件路径

    Returns:
        OpenCV图像数组，失败返回None
    """
    try:
        path = str(path)
        if not os.path.exists(path):
            logger.error(f"图像文件不存在: {path}")
            return None

        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

        if img is None:
            logger.error(f"无法读取图像: {path}")

        return img
    except Exception as e:
        logger.error(f"读取图像失败 {path}: {e}")
        return None


def draw_boxes(
    img: np.ndarray,
    boxes: List[List[int]],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """
    在图像上绘制多个矩形框
    Args:
        img: 输入图像
        boxes: 矩形框列表 [[x1, y1, x2, y2], ...]
        color: BGR颜色
        thickness: 线条粗细
    Returns:
        绘制后的图像
    """
    try:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        return img
    except Exception as e:
        logger.error(f"绘制矩形框失败: {e}")
        return img


def cvimg_to_qpiximg(cvimg: np.ndarray) -> Optional[QPixmap]:
    """
    将OpenCV图像转换为Qt QPixmap格式

    Args:
        cvimg: OpenCV图像数组

    Returns:
        QPixmap对象，失败返回None
    """
    try:
        if cvimg is None or cvimg.size == 0:
            logger.error("输入图像为空")
            return None

        height, width, depth = cvimg.shape
        cvimg_rgb = cv2.cvtColor(cvimg, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            cvimg_rgb.data, width, height, width * depth, QImage.Format_RGB888
        )
        return QPixmap(qimg)
    except Exception as e:
        logger.error(f"图像格式转换失败: {e}")
        return None


def cv2AddChineseText(
    img: np.ndarray,
    text: str,
    position: Tuple[int, int],
    textColor: Tuple[int, int, int] = (0, 255, 0),
    textSize: int = 50,
    font_path: str = "simsun.ttc",
) -> np.ndarray:
    """
    在OpenCV图像上添加中文文本
    Args:
        img: OpenCV图像
        text: 要添加的文本
        position: 文本位置 (x, y)
        textColor: 文本颜色 (R, G, B)
        textSize: 字体大小
        font_path: 字体文件路径
    Returns:
        添加文本后的图像
    """
    try:
        if isinstance(img, np.ndarray):
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            img_pil = img

        draw = ImageDraw.Draw(img_pil)

        if os.path.exists(font_path):
            fontStyle = ImageFont.truetype(font_path, textSize, encoding="utf-8")
        else:
            logger.warning(f"字体文件不存在: {font_path}，使用默认字体")
            fontStyle = ImageFont.load_default()

        draw.text(position, text, textColor, font=fontStyle)
        return cv2.cvtColor(np.asarray(img_pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        logger.error(f"添加中文文本失败: {e}")
        return img


def insert_rows(path: Union[str, Path], lines: List[List], header: List[str]) -> bool:
    """
    将多行数据写入CSV文件
    Args:
        path: CSV文件路径
        lines: 数据行列表
        header: 表头列表

    Returns:
        成功返回True，失败返回False
    """
    try:
        path = str(path)
        no_header = not os.path.exists(path)

        if no_header:
            start_num = 1
        else:
            with open(path, "r", encoding="utf-8") as f:
                start_num = len(f.readlines())

        with open(path, "a", newline="", encoding="utf-8") as f:
            csv_write = csv.writer(f)

            if no_header:
                csv_write.writerow(header)

            for each_list in lines:
                row = [start_num] + each_list
                csv_write.writerow(row)
                start_num += 1

        return True
    except Exception as e:
        logger.error(f"写入CSV文件失败 {path}: {e}")
        return False


class Colors:
    # 用于绘制不同颜色
    def __init__(self):
        """Initialize colors as hex = matplotlib.colors.TABLEAU_COLORS.values()."""
        hexs = (
            "FF3838",
            "FF9D97",
            "FF701F",
            "FFB21D",
            "CFD231",
            "48F90A",
            "92CC17",
            "3DDB86",
            "1A9334",
            "00D4BB",
            "2C99A8",
            "00C2FF",
            "344593",
            "6473FF",
            "0018EC",
            "8438FF",
            "520085",
            "CB38FF",
            "FF95C8",
            "FF37C7",
        )
        self.palette = [self.hex2rgb(f"#{c}") for c in hexs]
        self.n = len(self.palette)
        self.pose_palette = np.array(
            [
                [255, 128, 0],
                [255, 153, 51],
                [255, 178, 102],
                [230, 230, 0],
                [255, 153, 255],
                [153, 204, 255],
                [255, 102, 255],
                [255, 51, 255],
                [102, 178, 255],
                [51, 153, 255],
                [255, 153, 153],
                [255, 102, 102],
                [255, 51, 51],
                [153, 255, 153],
                [102, 255, 102],
                [51, 255, 51],
                [0, 255, 0],
                [0, 0, 255],
                [255, 0, 0],
                [255, 255, 255],
            ],
            dtype=np.uint8,
        )

    def __call__(self, i, bgr=False):
        """Converts hex color codes to rgb values."""
        c = self.palette[int(i) % self.n]
        return (c[2], c[1], c[0]) if bgr else c

    @staticmethod
    def hex2rgb(h):  # rgb order (PIL)
        return tuple(int(h[1 + i : 1 + i + 2], 16) for i in (0, 2, 4))


def yolo_to_location(w: int, h: int, yolo_data: List[float]) -> List[int]:
    """
    将YOLO格式坐标转换为两点坐标格式

    Args:
        w: 图像宽度
        h: 图像高度
        yolo_data: YOLO格式 [x_center, y_center, width, height] (归一化)

    Returns:
        两点坐标 [x1, y1, x2, y2]
    """
    try:
        x_, y_, w_, h_ = yolo_data
        x1 = int(w * x_ - 0.5 * w * w_)
        x2 = int(w * x_ + 0.5 * w * w_)
        y1 = int(h * y_ - 0.5 * h * h_)
        y2 = int(h * y_ + 0.5 * h * h_)
        return [x1, y1, x2, y2]
    except Exception as e:
        logger.error(f"YOLO坐标转换失败: {e}")
        return [0, 0, 0, 0]


def location_to_yolo(w: int, h: int, locations: List[int]) -> List[float]:
    """
    将两点坐标格式转换为YOLO格式

    Args:
        w: 图像宽度
        h: 图像高度
        locations: 两点坐标 [x1, y1, x2, y2]

    Returns:
        YOLO格式 [x_center, y_center, width, height] (归一化)
    """
    try:
        x1, y1, x2, y2 = locations
        x_ = round((x1 + x2) / 2 / w, 5)
        y_ = round((y1 + y2) / 2 / h, 5)
        w_ = round((x2 - x1) / w, 5)
        h_ = round((y2 - y1) / h, 5)
        return [x_, y_, w_, h_]
    except Exception as e:
        logger.error(f"坐标转YOLO格式失败: {e}")
        return [0.0, 0.0, 0.0, 0.0]


def draw_yolo_data(
    img_path: Union[str, Path], yolo_file_path: Union[str, Path]
) -> None:
    """
    读取YOLO标注数据并在图像上显示（用于调试）

    Args:
        img_path: 图像文件路径
        yolo_file_path: YOLO标注文件路径
    """
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            logger.error(f"无法读取图像: {img_path}")
            return

        h, w, _ = img.shape
        logger.info(f"图像尺寸: {img.shape}")

        if not os.path.exists(str(yolo_file_path)):
            logger.error(f"标注文件不存在: {yolo_file_path}")
            return

        with open(str(yolo_file_path), "r") as f:
            data = f.readlines()
            for line in data:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # 解析YOLO格式: class x_center y_center width height
                    x_, y_, w_, h_ = map(float, parts[1:5])
                    x1, y1, x2, y2 = yolo_to_location(w, h, [x_, y_, w_, h_])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

        cv2.imshow("YOLO Annotations", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        logger.error(f"显示YOLO标注失败: {e}")
