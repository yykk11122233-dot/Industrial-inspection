from pathlib import Path
import sys
"""
这是 `scripts` 目录所有命令行脚本的路径引导文件。因为这些脚本位于 `scripts` 子目录，如果直接运行，Python 默认不一定能找到 `src/industrial_inspection` 包。
它做两件事：
- 通过 `Path(__file__).resolve().parents[1]` 找到项目根目录。
- 把 `PROJECT_ROOT / "src"` 插入 `sys.path`。
因此，其他 `scripts/*.py` 文件只要先导入 `_bootstrap`，就能正常导入包内模块。
"""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
