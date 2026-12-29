"""没装 PyTorch 就整个目录跳过：只用模拟器的人不需要它。"""

try:
    import torch  # noqa: F401
except ImportError:
    collect_ignore_glob = ["test_*.py"]
