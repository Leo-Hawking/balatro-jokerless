//! 计分对照：同一批随机局面，原版和模拟器各算一次，逐项比较。
//!
//!     cargo run --release -p balatro-diff -- [--full] [--hands N] [--jobs N] [--seed N]
//!
//! 整局回放对照见 replay.rs：
//!
//!     cargo run --release -p balatro-diff -- --replay [--steps N] [--jobs N] [--seed N] [--speed N] [--game N]
//!
//! 蒙特卡洛见 monte_carlo.rs：
//!
//!     cargo run --release -p balatro-diff -- --monte-carlo [--samples N] [--games N] [--jobs N] [--output 文件]
//!
//! 真机抽查见 probe.rs 和 oracle/real/：先 --probe-plan <目录>，真机跑完再 --probe-check <目录>。两步都加 --games <文件> 就照文件里的对局打。
//!
//! 默认直接调用原版计分函数；--full 走完整的出牌流程，慢得多，用来确认前者没有失真。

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

/// 连续这么多手用同一个盲注，省去原版反复换盲注的开销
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
                self.examples.push(format!("{case:#?}\n模拟器 {ours:?}\n原版   {theirs:?}"));
            }
        }
        self.count(format!("牌型 {}", ours.hand.key()));
        self.count(format!("盲注 {}", case.blind.blind.key()));
        if ours.mult == 0.0 {
            self.count("事件 被 Boss 判为不得分".into());
            return;
        }
        if !ours.shattered.is_empty() {
            self.count("事件 玻璃牌碎掉".into());
        }
        if !ours.hooked.is_empty() {
            self.count("事件 The Hook 弃牌".into());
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
        for (kind, expected) in [("牌型", HandKind::ALL.len()), ("盲注", Blind::ALL.len()), ("组合", 180), ("事件", 3)] {
            let rows: Vec<_> = self.seen.iter().filter(|(k, _)| k.starts_with(kind)).collect();
            match rows.iter().min_by_key(|(_, n)| **n) {
                Some((k, n)) => println!("{kind}：出现 {} / {expected} 种，最少的是 {k}，{n} 次", rows.len()),
                None => println!("{kind}：出现 0 / {expected} 种"),
            }
        }
        for e in self.examples.iter().take(3) {
            println!("---- 不一致\n{e}");
        }
        println!("{} 手，{} 手不一致", self.hands, self.different);
    }
}
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str, default: u64| {
        args.iter().position(|a| a == name).map_or(default, |i| args[i + 1].parse().expect("参数应为数字"))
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
            report.merge(w.join().expect("对照线程出错"));
        }
    });
    report.print();
    println!("用时 {:.1} 秒，{jobs} 个进程", start.elapsed().as_secs_f64());
    if report.different > 0 {
        std::process::exit(1);
    }
}
