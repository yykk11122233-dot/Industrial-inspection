# coding:utf-8
import subprocess
import sys
import xml.etree.ElementTree as ET

from industrial_inspection.paths import PROJECT_ROOT, UI_QRC_OUTPUT_PATH, UI_QRC_PATH


QRC_PATH = UI_QRC_PATH
OUTPUT_PATH = UI_QRC_OUTPUT_PATH


def ensure_qt_resources() -> bool:
    """当 qrc 或引用的资源文件更新时，自动重新生成 Qt 资源模块。"""
    if not QRC_PATH.exists():
        return False

    resource_files = [QRC_PATH]
    root = ET.parse(QRC_PATH).getroot()
    for file_node in root.findall(".//file"):
        if not file_node.text:
            continue
        resource_path = (QRC_PATH.parent / file_node.text.strip()).resolve()
        if resource_path.exists():
            resource_files.append(resource_path)

    latest_mtime = max(path.stat().st_mtime for path in resource_files)
    output_mtime = OUTPUT_PATH.stat().st_mtime if OUTPUT_PATH.exists() else 0
    if output_mtime >= latest_mtime:
        return False

    cmd = [
        sys.executable,
        "-m",
        "PyQt5.pyrcc_main",
        str(QRC_PATH),
        "-o",
        str(OUTPUT_PATH),
    ]
    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if completed.returncode != 0:
        raise RuntimeError("Qt 资源编译失败，请检查 PyQt5 安装与 qrc 配置。")
    return True
