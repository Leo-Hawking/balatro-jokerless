"""ROOT 是工作目录，数值表、数据、git 记录都在那里。排队的长训练从代码副本里跑时，用环境变量 BALATRO_ROOT 指回来，这样排队期间改代码不影响它。

PyTorch 编译显卡代码时的两个设置：默认每个训练开十几个编译子进程，缓存又放在 /tmp（占内存），几个训练同时跑会把 12 GB 内存用完。"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("BALATRO_ROOT") or Path(__file__).resolve().parents[1])
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # 显存少留碎块。不设的话一个训练占着 4 GB，实际只用 2 GB，两个一起跑就不够了
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "data" / "torch-cache"))
