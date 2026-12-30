//! Scoring comparison: the original and the simulator score the same random positions, and every value is compared.
//!
//!     cargo run --release -p balatro-diff -- [--full] [--hands N] [--jobs N] [--seed N]
//!
//! Replays of whole runs, see replay.rs:
//!
//!     cargo run --release -p balatro-diff -- --replay [--steps N] [--jobs N] [--seed N] [--speed N] [--game N]
//!
//! Monte Carlo, see monte_carlo.rs:
//!
//!     cargo run --release -p balatro-diff -- --monte-carlo [--samples N] [--games N] [--jobs N] [--output FILE]
//!
//! Checks in the real game, see probe.rs and oracle/real/: first --probe-plan <dir>, and once the game has run, --probe-check <dir>. With --games <file> on both, the runs in that file are played.
//!
//! By default the original scoring functions are called directly; --full goes through the whole process of playing a hand. That is much slower and shows that the short way does not distort anything.

mod case;
mod coverage;
mod monte_carlo;
mod oracle;
mod player;
mod probe;
mod replay;
mod snapshot;

use balatro_engine::rules::{Blind, HandKind};
use balatro_engine::score::poker_hand;
use case::{Case, Outcome, random_case};
use coverage::combination;
use oracle::Oracle;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// This many hands in a row use the same blind, because changing it in the original is slow
const BLIND_RUN: u64 = 20;

#[derive(Default)]
struct Report {
    hands: u64,
    different: u64,
    examples: Vec<String>,
    seen: BTreeMap<String, u64>,
}
impl Report {
    fn count(&mut self, what: String) {
        *self.seen.entry(what).or_default() += 1;
    }
    fn add(&mut self, case: &Case, ours: &Outcome, theirs: &Outcome) {
        self.hands += 1;
        if ours != theirs {
            self.different += 1;
            if self.examples.len() < 3 {
                self.examples.push(format!("{case:#?}\nsimulator {ours:?}\noriginal  {theirs:?}"));
            }
        }
        self.count(format!("hand type {}", ours.hand.key()));
        self.count(format!("blind {}", case.blind.blind.key()));
        if ours.mult == 0.0 {
            self.count("event ruled out by the Boss".into());
            return;
        }
        if !ours.shattered.is_empty() {
            self.count("event Glass Card broke".into());
        }
        if !ours.hooked.is_empty() {
            self.count("event discard by The Hook".into());
        }
        let scoring = poker_hand(&case.played).1;
        for (i, c) in case.played.iter().enumerate() {
            if scoring >> i & 1 == 1 && !c.debuffed {
                self.count(combination(c));
            }
        }
    }
    fn merge(&mut self, other: Report) {
        self.hands += other.hands;
        self.different += other.different;
        self.examples.extend(other.examples);
        for (k, n) in other.seen {
            *self.seen.entry(k).or_default() += n;
        }
    }
    fn print(&self) {
        for (kind, expected) in [("hand type", HandKind::ALL.len()), ("blind", Blind::ALL.len()), ("combination", 180), ("event", 3)] {
            let rows: Vec<_> = self.seen.iter().filter(|(k, _)| k.starts_with(kind)).collect();
            match rows.iter().min_by_key(|(_, n)| **n) {
                Some((k, n)) => println!("{kind}: {} of {expected} seen, least often {k}, {n} times", rows.len()),
                None => println!("{kind}: 0 of {expected} seen"),
            }
        }
        for e in self.examples.iter().take(3) {
            println!("---- different\n{e}");
        }
        println!("{} hands, {} different", self.hands, self.different);
    }
}
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str, default: u64| {
        args.iter().position(|a| a == name).map_or(default, |i| args[i + 1].parse().expect("the option needs a number"))
    };
    let full = args.iter().any(|a| a == "--full");
    let hands = option("--hands", if full { 1_000 } else { 1_000_000 });
    let jobs = option("--jobs", std::thread::available_parallelism().map_or(4, |n| n.get() as u64 / 2).max(1));
    let seed = option("--seed", 1);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    if args.iter().any(|a| a == "--replay") {
        let game = args.iter().any(|a| a == "--game").then(|| option("--game", 0));
        let o = replay::Options { steps: option("--steps", 1_000_000), jobs, seed, game, speed: option("--speed", 4096) };
        std::process::exit(!replay::run(root, o) as i32);
    }
    let path = |name: &str| args.iter().position(|a| a == name).map(|i| Path::new(&args[i + 1]));
    if let Some(dir) = path("--probe-plan") {
        return probe::plan(dir, option("--jobs", 4) as usize, path("--games"));
    }
    if let Some(dir) = path("--probe-check") {
        std::process::exit(!probe::check(dir, option("--jobs", 4) as usize, path("--games")) as i32);
    }
    if args.iter().any(|a| a == "--monte-carlo") {
        let output = path("--output");
        let ok = monte_carlo::run(option("--samples", 20_000_000), option("--games", 1_000_000), jobs, output);
        std::process::exit(!ok as i32);
    }
    let make = move |i: u64| {
        let blind = Blind::ALL[(if full { i } else { i / BLIND_RUN }) as usize % Blind::ALL.len()];
        random_case((seed << 40) + i, blind)
    };

    let start = Instant::now();
    let mut report = Report::default();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs)
            .map(|j| {
                let range = hands * j / jobs..hands * (j + 1) / jobs;
                scope.spawn(move || {
                    let mut report = Report::default();
                    if full {
                        let mut oracle = Oracle::new(root);
                        for i in range {
                            let mut case = make(i);
                            for (n, c) in case.played.iter_mut().chain(&mut case.held).enumerate() {
                                c.id = n as u32;
                            }
                            let ours = case.run();
                            let theirs = oracle.play(&case, &ours);
                            report.add(&case, &ours, &theirs);
                        }
                    } else {
                        Oracle::new(root).score_batch(range.map(make), |case, theirs| {
                            report.add(&case, &case.run(), &theirs);
                        });
                    }
                    report
                })
            })
            .collect();
        for w in workers {
            report.merge(w.join().expect("a comparison thread failed"));
        }
    });
    report.print();
    println!("{:.1} seconds, {jobs} processes", start.elapsed().as_secs_f64());
    if report.different > 0 {
        std::process::exit(1);
    }
}
