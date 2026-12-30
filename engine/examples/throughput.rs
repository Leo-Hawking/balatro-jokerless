//! Measures throughput; the results are in docs/API.md.
//! cargo run --release -p balatro-engine --example throughput [-- SECONDS THREADS]

use balatro_engine::action::Action;
use balatro_engine::env::{Env, Seed, Start};
use balatro_engine::rng::{Fast, Rng};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn one<T: Copy>(rng: &mut Fast, all: &[T]) -> T {
    all[rng.pick("", all.len()) - 1]
}
/// Picks the kind of action first, then its arguments
fn choose(rng: &mut Fast, all: &[Action]) -> Action {
    let mut kinds: Vec<_> = all.iter().map(std::mem::discriminant).collect();
    kinds.sort_by_key(|k| format!("{k:?}"));
    kinds.dedup();
    let kind = one(rng, &kinds);
    let some: Vec<Action> = all.iter().copied().filter(|a| std::mem::discriminant(a) == kind).collect();
    one(rng, &some)
}

/// Plays many random runs and keeps the positions with the action taken next
fn sample(games: u64) -> Vec<(Env, Action)> {
    let mut out = vec![];
    for game in 0..games {
        let mut rng = Fast(game + 1_000_000);
        let mut env = Env::new(Seed::Fast(game), &Start::default(), 1e-3).unwrap();
        while !env.state.phase.is_over() {
            let action = choose(&mut rng, &env.legal_actions());
            out.push((env.clone(), action));
            env.step(action).unwrap();
        }
    }
    out
}

fn rate(name: &str, time: Duration, items: usize, mut f: impl FnMut(usize)) {
    let (begin, mut n) = (Instant::now(), 0usize);
    while begin.elapsed() < time {
        for i in 0..1000 {
            f((n + i) % items);
        }
        n += 1000;
    }
    let ns = begin.elapsed().as_nanos() as f64 / n as f64;
    println!("{name:<24}{:>14.0} per second{ns:>10.0} ns each", 1e9 / ns);
}

/// Plays whole random runs: list the actions, pick one, take the step. Returns the steps and the runs
fn games(time: Duration, first: u64, observe: bool) -> (usize, usize) {
    let (begin, mut steps, mut games) = (Instant::now(), 0, 0);
    let mut seed = first;
    while begin.elapsed() < time {
        let mut rng = Fast(!seed);
        let mut env = Env::new(Seed::Fast(seed), &Start::default(), 1e-3).unwrap();
        while !env.state.phase.is_over() {
            if observe {
                black_box(env.observe());
            }
            let all = env.legal_actions();
            env.step(one(&mut rng, &all)).unwrap();
            steps += 1;
        }
        games += 1;
        seed += 1;
    }
    (steps, games)
}

fn main() {
    let mut args = std::env::args().skip(1).map(|a| a.parse::<u64>().expect("the arguments are numbers"));
    let time = Duration::from_secs(args.next().unwrap_or(2));
    let threads = args.next().unwrap_or(16);
    let set = sample(300);
    println!("{} positions, one thread:", set.len());
    let len = set.len();
    rate("clone", time, len, |i| drop(black_box(set[i].0.clone())));
    rate("clone + step", time, len, |i| {
        let mut e = set[i].0.clone();
        e.step(set[i].1).unwrap();
        black_box(e);
    });
    rate("clone + resample_hidden", time, len, |i| {
        let mut e = set[i].0.clone();
        e.resample_hidden(i as u64);
        black_box(e);
    });
    rate("observe", time, len, |i| drop(black_box(set[i].0.observe())));
    rate("legal_actions", time, len, |i| drop(black_box(set[i].0.legal_actions())));
    let show = |name: &str, threads: u64, observe: bool| {
        let begin = Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            let jobs: Vec<_> = (0..threads).map(|t| s.spawn(move || games(time, t << 32, observe))).collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        let seconds = begin.elapsed().as_secs_f64();
        let (steps, games) = all.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        println!("{name}, {threads} threads: {:.0} steps per second, {:.0} runs per second", steps as f64 / seconds, games as f64 / seconds);
    };
    show("random runs", 1, false);
    show("random runs + observe", 1, true);
    show("random runs + observe", threads, true);
}
