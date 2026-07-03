import json
import os
import runpy
import shutil
import subprocess
from pathlib import Path
import sys
from typing import Iterable, Optional
"""
这是桌面检测系统的兼容启动器，根目录下最重要的运行入口。
它做的事情不是简单地 `import main_program`，而是先保证运行环境正确，再启动 UI。

核心流程：
1. 计算 `PROJECT_ROOT` 和 `SRC_DIR`，把 `src` 加入 `sys.path`，确保不用安装包也能直接运行源码。
2. 检查当前 Python 是否来自 Conda，以及关键依赖是否齐全。
3. 如果当前解释器不合适，则扫描本机 Conda 环境，优先选择 `CONDA_DEFAULT_ENV`、`py39`、`defect_detection`，找到可用环境后重新调用自身。
4. 创建运行目录，例如 `artifacts/exports`、`artifacts/logs`、`artifacts/runs`。
5. 设置 Qt 插件路径，解决 Windows 下 PyQt5 常见的 `platform plugin` 找不到问题。
6. 检查 Qt 资源文件是否需要重新编译。
7. 通过 `runpy.run_module("industrial_inspection.app.main_program", run_name="__main__")` 启动主窗口。
"""

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from industrial_inspection.paths import ensure_runtime_dirs
from industrial_inspection.ui.resource_sync import ensure_qt_resources


REQUIRED_RUNTIME_MODULES = ("PyQt5", "cv2", "torch", "ultralytics", "PIL", "numpy")
PREFERRED_CONDA_ENVS = ("py39", "defect_detection")


#通过解释器路径判断是否来自 Anaconda 或 Miniconda。
def is_conda_python(python_executable: Path) -> bool:
    exe_parts = {part.lower() for part in python_executable.resolve().parts}
    return "anaconda" in exe_parts or "miniconda" in exe_parts

#用子进程检查 PyQt5、cv2、torch、ultralytics 等模块是否能导入。
def probe_python_runtime(python_executable: Path) -> tuple[bool, list[str]]:
    probe_script = (
        "import importlib.util\n"
        f"mods = {REQUIRED_RUNTIME_MODULES!r}\n"
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]\n"
        "print('|'.join(missing))\n"
    )
    completed = subprocess.run(
        [str(python_executable), "-c", probe_script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return False, list(REQUIRED_RUNTIME_MODULES)

    missing = [item for item in completed.stdout.strip().split("|") if item]
    return len(missing) == 0, missing

#寻找 `conda.exe`。
def resolve_conda_executable() -> Optional[Path]:
    conda_from_env = os.environ.get("CONDA_EXE")
    if conda_from_env and Path(conda_from_env).exists():
        return Path(conda_from_env)

    conda_path = shutil.which("conda")
    if conda_path:
        return Path(conda_path)

    return None

#读取 `conda env list --json`，找出环境中的 Python 可执行文件。
def list_conda_envs(conda_executable: Path) -> list[tuple[str, Path]]:
    completed = subprocess.run(
        [str(conda_executable), "env", "list", "--json"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return []

    try:
        env_payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return []

    envs = []
    for prefix in env_payload.get("envs", []):
        env_path = Path(prefix)
        python_path = env_path / "python.exe" if os.name == "nt" else env_path / "bin" / "python"
        if python_path.exists():
            envs.append((env_path.name, python_path))
    return envs

#按优先级排序可用环境。
def iter_ranked_conda_envs(conda_envs: list[tuple[str, Path]]) -> Iterable[tuple[str, Path]]:
    conda_default_env = os.environ.get("CONDA_DEFAULT_ENV")
    preferred_names = []
    if conda_default_env:
        preferred_names.append(conda_default_env)
    preferred_names.extend(PREFERRED_CONDA_ENVS)

    seen = set()
    env_map = {name: python_path for name, python_path in conda_envs}
    for env_name in preferred_names:
        if env_name in env_map and env_name not in seen:
            seen.add(env_name)
            yield env_name, env_map[env_name]

    for env_name, python_path in conda_envs:
        if env_name == "base" or env_name in seen:
            continue
        seen.add(env_name)
        yield env_name, python_path

    if "base" in env_map and "base" not in seen:
        yield "base", env_map["base"]

#找到真正满足依赖的 Conda Python。
def resolve_compatible_conda_python() -> Optional[tuple[str, Path]]:
    conda_executable = resolve_conda_executable()
    if conda_executable is None:
        return None

    for env_name, python_path in iter_ranked_conda_envs(list_conda_envs(conda_executable)):
        runtime_ok, _ = probe_python_runtime(python_path)
        if runtime_ok:
            return env_name, python_path

    return None

#必要时切换到兼容环境重新启动。
def ensure_conda_runtime() -> None:
    current_python = Path(sys.executable).resolve()
    runtime_ok, missing_modules = probe_python_runtime(current_python)
    if is_conda_python(current_python) and runtime_ok:
        return

    compatible_env = resolve_compatible_conda_python()
    if compatible_env is None:
        missing_text = ", ".join(missing_modules) if missing_modules else ", ".join(REQUIRED_RUNTIME_MODULES)
        raise RuntimeError(
            "未找到可用的 Anaconda 环境。"
            f"当前解释器: {current_python}\n"
            f"缺少依赖: {missing_text}\n"
            "请先在 Conda 环境中安装项目依赖后再启动。"
        )

    env_name, python_path = compatible_env
    if python_path.resolve() == current_python:
        raise RuntimeError(
            "当前 Anaconda 环境缺少项目依赖，且未找到其他兼容环境。"
            f"\n当前解释器: {current_python}"
            f"\n缺少依赖: {', '.join(missing_modules)}"
        )

    print(f"[INFO] 当前解释器不可用，切换到 Anaconda 环境: {env_name}")
    completed = subprocess.run([str(python_path), str(PROJECT_ROOT / "fix_and_run.py")], cwd=str(PROJECT_ROOT))
    raise SystemExit(completed.returncode)

#设置 `QT_PLUGIN_PATH` 和 `QT_QPA_PLATFORM_PLUGIN_PATH`。
def configure_qt_environment() -> None:
    import PyQt5

    pyqt5_path = Path(PyQt5.__file__).resolve().parent
    qt_plugin_roots = [
        pyqt5_path / "Qt5" / "plugins",
        pyqt5_path / "Qt" / "plugins",
    ]

    for plugin_root in qt_plugin_roots:
        if not plugin_root.exists():
            continue

        os.environ["QT_PLUGIN_PATH"] = str(plugin_root)

        platform_path = plugin_root / "platforms"
        if platform_path.exists():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platform_path)
        return

    raise RuntimeError(f"未找到 Qt 插件目录，PyQt5 路径: {pyqt5_path}")

#进入主程序模块。
def launch_main_program() -> None:
    os.chdir(PROJECT_ROOT)
    runpy.run_module("industrial_inspection.app.main_program", run_name="__main__")


def main() -> int:
    print("=" * 60)
    print("工业产品缺陷检测系统启动器")
    print("=" * 60)
    print(f"Python: {sys.executable}")

    ensure_conda_runtime()
    ensure_runtime_dirs()
    configure_qt_environment()
    if ensure_qt_resources():
        print("[INFO] 检测到界面资源已变更，已重新编译 Qt 资源。")
    launch_main_program()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
