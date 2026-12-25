"""和原版驱动通信。一个 Oracle 对应一个 LuaJIT 进程。"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "vendor/balatro_src"


class Illegal(Exception):
    """原版不允许这个动作；状态没有改变。"""


class Oracle:
    def __init__(self):
        self.process = subprocess.Popen(
            [ROOT / "oracle/luajit", ROOT / "oracle/driver.lua", SOURCE, ROOT / "tables"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )

    def send(self, cmd, **fields):
        self.process.stdin.write(json.dumps({"cmd": cmd, **fields}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"原版驱动退出，返回码 {self.process.wait()}")
        reply = json.loads(line)
        if reply["ok"]:
            return reply
        if "illegal" in reply:
            raise Illegal(reply["illegal"])
        raise RuntimeError(reply["error"])

    def start(self, seed, **options):
        return self.send("start", seed=seed, **options)["state"]

    def step(self, action, **arguments):
        return self.send("step", action=action, **arguments)["state"]

    def set_state(self, **fields):
        return self.send("set_state", state=fields)["state"]

    def call(self, func, *args, settle=True):
        return self.send("call", func=func, args=list(args), settle=settle)["result"]

    def dump(self, wait=0):
        return self.send("dump", wait=wait)["state"]

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=10)
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
