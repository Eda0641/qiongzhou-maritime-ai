"""魔搭创空间 (ModelScope Studio) 默认根目录入口文件。"""

import importlib.util
from pathlib import Path

_main_path = Path(__file__).resolve().parent / "app" / "main.py"
_spec = importlib.util.spec_from_file_location("qiongzhou_web_main", _main_path)
_module = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
_spec.loader.exec_module(_module)

if __name__ == "__main__":
    _module.main()
