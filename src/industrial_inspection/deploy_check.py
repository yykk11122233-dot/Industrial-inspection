# coding:utf-8
# 系统部署验证脚本
# 检查所有依赖和配置是否正确
#部署检查主逻辑，帮助确认当前机器是否能运行项目。
#不是训练或推理逻辑，而是项目运行前确认环境是否齐备的诊断工具。
import sys
from pathlib import Path

from industrial_inspection import config
from industrial_inspection.paths import (
    CHECKPOINTS_DIR,
    DEFAULT_FONT_PATH,
    DEFAULT_MODEL_PATH,
    EXPORTS_DIR,
    LOGS_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    UI_DIR,
)

def check_python_version() -> bool:
    """检查 Python 版本。"""
    version = sys.version_info
    print(f"[OK] Python版本: {version.major}.{version.minor}.{version.micro}")
    if version.major == 3 and version.minor == 9:
        return True

    print(f"  警告: 推荐使用 Python 3.9，当前版本为 {version.major}.{version.minor}")
    return True


def check_conda_runtime() -> bool:
    executable = Path(sys.executable).resolve()
    exe_parts = {part.lower() for part in executable.parts}
    if "anaconda" in exe_parts or "miniconda" in exe_parts:
        print(f"[OK] 当前解释器来自 Conda 环境: {executable}")
        return True

    print(f"[FAIL] 当前解释器不是 Conda 环境: {executable}")
    return False


def check_dependencies():
    """检查关键依赖包。"""
    required_packages = {
        "cv2": "opencv-python",
        "PyQt5": "PyQt5",
        "torch": "torch",
        "ultralytics": "ultralytics",
        "numpy": "numpy",
        "PIL": "Pillow",
    }

    missing = []
    for module, package in required_packages.items():
        try:
            __import__(module)
            print(f"[OK] {package} 已安装")
        except ImportError:
            print(f"[FAIL] {package} 未安装")
            missing.append(package)

    return len(missing) == 0, missing


def check_directories() -> bool:
    """检查必要目录。"""
    required_dirs = {
        "artifacts/exports": EXPORTS_DIR,
        "artifacts/logs": LOGS_DIR,
        "artifacts/checkpoints": CHECKPOINTS_DIR,
        "artifacts/runs": RUNS_DIR,
        "src/industrial_inspection/ui": UI_DIR,
    }

    for label, dir_path in required_dirs.items():
        if dir_path.exists():
            print(f"[OK] 目录 {label}/ 存在")
        else:
            print(f"[FAIL] 目录 {label}/ 不存在，正在创建...")
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"  已创建 {label}/")

    return True


def check_files():
    """检查关键文件。"""
    required_files = {
        PROJECT_ROOT / "src" / "industrial_inspection" / "config.py": "配置文件",
        PROJECT_ROOT / "src" / "industrial_inspection" / "detect_tools.py": "工具函数",
        PROJECT_ROOT / "src" / "industrial_inspection" / "app" / "main_program.py": "主程序",
        PROJECT_ROOT / "src" / "industrial_inspection" / "ui" / "UiMain.py": "Qt 界面文件",
        DEFAULT_FONT_PATH: "字体文件",
        DEFAULT_MODEL_PATH: "模型文件",
    }

    missing = []
    for file_path, description in required_files.items():
        relative = file_path.relative_to(PROJECT_ROOT)
        if file_path.exists():
            print(f"[OK] {description} ({relative}) 存在")
        else:
            print(f"[FAIL] {description} ({relative}) 不存在")
            missing.append(str(relative))

    return len(missing) == 0, missing


def check_config() -> bool:
    """检查配置文件。"""
    try:
        print("[OK] 配置文件加载成功")
        print(f"  - 模型路径: {config.MODEL_PATH}")
        print(f"  - 保存路径: {config.SAVE_PATH}")
        print(f"  - 检测类别数: {len(config.DEFECT_NAMES)}")
        return True
    except Exception as exc:
        print(f"[FAIL] 配置文件加载失败: {exc}")
        return False

#按 6 个阶段执行检查，并输出成功或失败建议。
def main() -> int:
    print("=" * 60)
    print("工业产品缺陷检测系统 - 部署验证")
    print("=" * 60)
    print()

    print("[1/6] 检查 Python 版本...")
    check_python_version()
    print()

    print("[2/6] 检查 Conda 环境...")
    conda_ok = check_conda_runtime()
    print()

    print("[3/6] 检查依赖包...")
    deps_ok, missing_deps = check_dependencies()
    print()

    print("[4/6] 检查目录结构...")
    check_directories()
    print()

    print("[5/6] 检查关键文件...")
    files_ok, missing_files = check_files()
    print()

    print("[6/6] 检查配置...")
    config_ok = check_config()
    print()

    print("=" * 60)
    print("验证结果汇总")
    print("=" * 60)

    if conda_ok and deps_ok and files_ok and config_ok:
        print("[SUCCESS] 所有检查通过！系统已准备就绪。")
        print()
        print("启动系统:")
        print("  - 推荐先执行: conda activate py39")
        print("  - 标准入口: python scripts/fix_and_run.py")
        print("  - 兼容入口: python fix_and_run.py")
        print()
        print("查看文档:")
        print("  - docs/project_inventory.md - 项目结构与入口说明")
        print("  - docs/annotation_qc_standard.md - 标注抽检标准")
        return 0

    print("[FAIL] 部分检查未通过，请解决以下问题:")
    if not conda_ok:
        print("  - 请使用 Anaconda/Miniconda 环境启动项目，推荐环境: py39")
    if not deps_ok:
        print(f"  - 缺少依赖包: {', '.join(missing_deps)}")
        print(f"    安装命令: pip install {' '.join(missing_deps)}")
    if not files_ok:
        print(f"  - 缺少文件: {', '.join(missing_files)}")
    if not config_ok:
        print("  - 配置文件有问题")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
