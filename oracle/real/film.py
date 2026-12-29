"""把 show.lua 存下的画面拼成录像，一局一个 MP4，拼过的画面随手删掉。由 run.sh 在后台启动。

用法：film.py <画面目录> <录像放哪> <每秒几张> <ffmpeg>。
画面叫 0-01_000123.png：第 0 个窗口第 1 局按时间该有的第 123 张，拼成 0-01.mp4；中间漏掉的用前一张补上，所以录像的快慢和真的一样。
目录里出现名叫 end 的文件时收尾，有 sound.wav（sound.ps1 录的）就把第一个窗口的声音合进去。录像从 0-01.start 写下的时刻开始，录音从 sound.json 里的 utc 开始，靠这两个时刻对齐。
"""

import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

LATE = 16  # 几个线程同时写，最后几张可能还没齐
DELAY = 0.1  # 游戏要放一个音效，到真的放出来隔这么多秒，实测


def add_sound(ffmpeg, video, began, sound):
    """声音从录像开始的那一刻起合进去。"""
    skip = began - json.loads(sound.with_suffix(".json").read_text())["utc"] + DELAY
    where = ["-ss", f"{skip:.3f}"] if skip > 0 else ["-itsoffset", f"{-skip:.3f}"]
    mixed = video.with_suffix(".tmp.mp4")
    subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(video), *where, "-i", str(sound), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(mixed)], check=True)  # fmt: skip
    mixed.replace(video)


def main():
    folder, out, rate, ffmpeg = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    pipes, last, made = {}, {}, []
    while True:
        ended, games = (folder / "end").exists(), defaultdict(list)
        for shot in sorted(folder.glob("*_*.png")):
            games[shot.stem.split("_")[0]].append(shot)
        for game, shots in games.items():
            done = ended or any(k > game and k.split("-")[0] == game.split("-")[0] and len(v) > LATE for k, v in games.items())  # 同一个窗口已经开始下一局
            if game not in pipes:
                command = [ffmpeg, "-loglevel", "error", "-y", "-f", "image2pipe", "-c:v", "png", "-framerate", rate, "-i", "-", "-c:v", "libx264", "-crf", "23", "-preset", "medium", "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{game}.mp4")]  # fmt: skip
                pipes[game], last[game] = subprocess.Popen(command, stdin=subprocess.PIPE), (0, None)
                made.append(game)
            for shot in shots if done else shots[:-LATE]:
                (n, before), number, image = last[game], int(re.search(r"\d+$", shot.stem).group()), shot.read_bytes()
                shot.unlink()
                if number <= n:
                    continue  # 来得太晚，位置已经补上了
                for _ in range(number - n - 1):
                    pipes[game].stdin.write(before or image)
                pipes[game].stdin.write(image)
                last[game] = number, image
            if done:
                pipes[game].stdin.close(), pipes.pop(game).wait()
        if ended:
            break
        time.sleep(1)
    for pipe in pipes.values():
        pipe.stdin.close(), pipe.wait()
    sound = folder.parent / "sound.wav"
    if sound.with_suffix(".json").exists():
        for game in made:
            if game.startswith("0-"):
                add_sound(ffmpeg, out / f"{game}.mp4", (folder / f"{game}.start").stat().st_mtime, sound)


if __name__ == "__main__":
    main()
