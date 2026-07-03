from _bootstrap import PROJECT_ROOT  # noqa: F401
from industrial_inspection.deploy_check import main
"""
这是部署检查的脚本入口。它导入 `_bootstrap` 后调用 `industrial_inspection.deploy_check.main()`。
真正检查逻辑在 `src/industrial_inspection/deploy_check.py`。
"""

if __name__ == "__main__":
    raise SystemExit(main())
