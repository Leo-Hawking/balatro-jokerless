"""Throughput of the Python interface: python py/bench.py [SECONDS] [PROCESSES]. The results are in docs/API.md."""

import random
import sys
import time
from multiprocessing import Pool

from balatro_jokerless import Env


def games(job):
    """Plays whole random runs, observing every step if asked to. Returns the number of steps."""
    seed, seconds, observe = job
    rng, steps, end = random.Random(seed), 0, time.perf_counter() + seconds
    while time.perf_counter() < end:
        seed += 1
        env, done = Env(seed, score_scale=1e-3), False
        while not done:
            if observe:
                env.observe()
            _, done, _ = env.step(rng.choice(env.legal_actions()))
            steps += 1
    return steps


def sample(count):
    """Positions from random runs."""
    rng, out, seed = random.Random(0), [], 0
    while len(out) < count:
        seed += 1
        env, done = Env(seed, score_scale=1e-3), False
        while not done:
            action = rng.choice(env.legal_actions())
            out.append((env.clone(), action))
            _, done, _ = env.step(action)
    return out


def rate(name, seconds, states, f):
    n, begin = 0, time.perf_counter()
    while time.perf_counter() - begin < seconds:
        for env, action in states:
            f(env, action)
        n += len(states)
    each = (time.perf_counter() - begin) / n
    print(f"{name:<24}{1 / each:>12,.0f} per second{each * 1e6:>8.2f} µs each")


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 2
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    states = sample(5000)
    rate("clone", seconds, states, lambda e, a: e.clone())
    rate("clone + step", seconds, states, lambda e, a: e.clone().step(a))
    rate("clone + resample_hidden", seconds, states, lambda e, a: e.clone().resample_hidden(1))
    rate("observe", seconds, states, lambda e, a: e.observe())
    rate("legal_actions", seconds, states, lambda e, a: e.legal_actions())
    print(f"random runs, 1 process: {games((0, seconds, False)) / seconds:,.0f} steps per second")
    print(f"random runs + observe, 1 process: {games((0, seconds, True)) / seconds:,.0f} steps per second")
    with Pool(workers) as pool:
        total = sum(pool.map(games, [(i << 32, seconds, True) for i in range(workers)], chunksize=1))
    print(f"random runs + observe, {workers} processes: {total / seconds:,.0f} steps per second")


if __name__ == "__main__":
    main()
