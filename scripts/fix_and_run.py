import runpy
"""
这是对根目录 `fix_and_run.py` 的转发入口。它导入 `_bootstrap` 后，用 `runpy.run_path()` 执行项目根目录的启动器。
它存在的意义是统一脚本入口：用户既可以运行根目录 `python fix_and_run.py`，
也可以运行 `python scripts/fix_and_run.py`。
"""
from _bootstrap import PROJECT_ROOT


if __name__ == "__main__":
    runpy.run_path(str(PROJECT_ROOT / "fix_and_run.py"), run_name="__main__")
