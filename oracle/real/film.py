"""Turns the pictures saved by show.lua into films, one MP4 per run, and deletes each picture once it is used. Started in the background by run.sh.

Usage: film.py <picture folder> <folder for the films> <pictures per second> <ffmpeg>.
A picture called 0-01_000123.png belongs to window 0, run 1, and is number 123 by the clock; the film is 0-01.mp4. Missing pictures are filled with the one before, so the film runs at the real speed.
It finishes when a file called end appears in the folder, and adds the sound of the first window if there is a sound.wav (recorded by sound.ps1). The film starts at the time 0-01.start was written and the sound at utc in sound.json, which is how they are lined up.
"""

import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

LATE = 16  # several threads write at once, so the last few pictures may not be complete yet
DELAY = 0.1  # measured seconds from the moment the game asks for a sound until it is heard


def add_sound(ffmpeg, video, began, sound):
    """Adds the sound from the moment the film starts."""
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
            done = ended or any(k > game and k.split("-")[0] == game.split("-")[0] and len(v) > LATE for k, v in games.items())  # the same window has already started the next run
            if game not in pipes:
                command = [ffmpeg, "-loglevel", "error", "-y", "-f", "image2pipe", "-c:v", "png", "-framerate", rate, "-i", "-", "-c:v", "libx264", "-crf", "23", "-preset", "medium", "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{game}.mp4")]  # fmt: skip
                pipes[game], last[game] = subprocess.Popen(command, stdin=subprocess.PIPE), (0, None)
                made.append(game)
            for shot in shots if done else shots[:-LATE]:
                (n, before), number, image = last[game], int(re.search(r"\d+$", shot.stem).group()), shot.read_bytes()
                shot.unlink()
                if number <= n:
                    continue  # came too late, its place has been filled already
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
