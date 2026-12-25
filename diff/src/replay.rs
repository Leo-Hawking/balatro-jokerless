//! 整局回放：同一个种子、同一串动作，每一步比较全部状态。对局编号决定种子和动作，可以单独重跑。

use crate::case::Gen;
use crate::coverage::{Counts, Tracker, report};
use crate::oracle::Oracle;
use crate::player::{SCALES, SCENARIOS, choose, command, nudge, pack_tags, setup};
use crate::snapshot::{compare, import, import_streams};
use balatro_engine::action::Action;
use balatro_engine::game::{Phase, Slot, State};
use balatro_engine::rng::{Fast, Streams};
use balatro_engine::rules::Blind;
use serde_json::{Value, json};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub struct Options {
    pub steps: u64,
    pub jobs: u64,
    pub seed: u64,
    /// 只跑这一局，并打印每一步
    pub game: Option<u64>,
    /// 原版动画的倍速。4 是游戏自带的最高速度
    pub speed: u64,
}

/// 手牌太多时不枚举全部动作，组合数会爆炸
const MAX_ENUMERATED_HAND: usize = 12;
/// pseudorandom_element 从空表里取时的出错位置
const EMPTY_PICK_CRASH: &str = "misc_functions.lua:266";
const MAX_STEPS_PER_GAME: usize = 600;
/// 步数达到这么多时，覆盖表也必须达标
const COVERAGE_STEPS: u64 = 1_000_000;

struct Game<'a> {
    oracle: &'a mut Oracle,
    gen_: Gen,
    seed: String,
    state: State,
    streams: Streams,
    tracker: Tracker,
    steps: u64,
    verbose: bool,
    /// 尽快跳到 Boss
    rush: bool,
    /// 开包练习：每个包里反复换消耗牌来用
    drill: bool,
    /// 原版已经崩溃，进程不能再用
    crashed: bool,
}
type Outcome<T = ()> = Result<T, String>;

impl Game<'_> {
    fn ask(&mut self, m: &Value) -> Outcome<Value> {
        let mut reply = self.oracle.request(m);
        if reply["ok"] != true {
            return Err(format!("原版拒绝 {m}\n  {reply}"));
        }
        Ok(reply["state"].take())
    }
    fn same(&self, theirs: &Value) -> Outcome {
        let diff = compare(&self.state, &self.streams, theirs);
        if diff.is_empty() {
            return Ok(());
        }
        Err(diff.iter().take(12).map(|d| format!("  {d}")).collect::<Vec<_>>().join("\n"))
    }
    /// 改造局面后，模拟器从原版的状态接着走
    fn change(&mut self, m: Value) -> Outcome {
        if self.verbose {
            println!("改造 {m}");
        }
        let scale = m["state"]["score_scale"].as_f64().unwrap_or(self.state.score_scale);
        let theirs = self.ask(&m)?;
        self.state = import(&theirs, scale);
        self.streams = import_streams(&self.seed, &theirs);
        self.same(&theirs).map_err(|e| format!("读入改造后的局面\n{e}"))
    }
    /// 没结束的局面必须有合法动作，而且枚举结果和逐个检查一致
    fn check_actions(&mut self) -> Outcome {
        if self.state.hand.len() > MAX_ENUMERATED_HAND {
            return Ok(());
        }
        let all = self.state.legal_actions();
        if all.is_empty() {
            return Err("没有合法动作".into());
        }
        let a = choose(&mut self.gen_, &self.state, &mut vec![]);
        if all.contains(&a) { Ok(()) } else { Err(format!("legal_actions() 漏了 {a:?}")) }
    }
    fn step(&mut self) -> Outcome {
        self.check_actions()?;
        let mut rejected = vec![];
        let mut action = choose(&mut self.gen_, &self.state, &mut rejected);
        if self.drill && matches!(self.state.phase, Phase::Pack(_)) {
            // 先用槽位里的牌，用不了再决定拿牌还是跳过
            let uses = (0..50).map(|_| choose(&mut self.gen_, &self.state, &mut vec![]));
            action = uses.into_iter().find(|a| matches!(a, Action::UseConsumable { .. })).unwrap_or(action);
        }
        if self.rush {
            action = match self.state.phase {
                Phase::BlindSelect if self.state.next_blind != Slot::Boss => Action::SkipBlind,
                Phase::BlindSelect => Action::PlayBlind,
                Phase::Shop if self.gen_.chance(0.5) => Action::LeaveShop,
                Phase::Pack(_) if self.gen_.chance(0.3) => Action::SkipPack,
                _ => action,
            };
            self.rush = !(self.state.phase == Phase::BlindSelect && self.state.next_blind == Slot::Boss);
        }
        for a in rejected {
            let m = command(&self.state, a);
            let reply = self.oracle.request(&m);
            if !reply["illegal"].is_string() {
                return Err(format!("模拟器认为 {a:?} 非法（{:?}），原版回复 ok={} {}；消耗牌 {:?}", self.state.check(a), reply["ok"], reply["error"], self.state.consumables));
            }
            *self.tracker.counts.entry("总数 两边都判非法".into()).or_default() += 1;
        }
        let m = command(&self.state, action);
        if self.verbose {
            println!("{} {:?} {action:?}", self.steps + 1, self.state.phase);
        }
        let before = self.state.clone();
        self.state.step(action, &mut self.streams).map_err(|e| e.0.to_string())?;
        let context = |e: String| {
            format!("第 {} 步 {action:?}\n  之前：{:?} 底注 {} {:?} 资金 {} 手牌 {} 牌库 {}\n{e}",
                self.steps + 1, before.phase, before.ante, before.blind.map(|b| b.blind), before.dollars, before.hand.len(), before.deck.len())
        };
        let theirs = self.oracle.request(&m);
        // 手牌和牌库都空时 Cerulean Bell 无牌可选，原版直接崩溃，见 docs/DIVERGENCES.md
        let crashed = theirs["error"].as_str().is_some_and(|e| e.contains(EMPTY_PICK_CRASH));
        if crashed && self.state.phase == Phase::Lost && self.state.blind.is_some_and(|b| b.blind == Blind::CeruleanBell) {
            *self.tracker.counts.entry("总数 Cerulean Bell 空手牌时原版崩溃".into()).or_default() += 1;
            self.crashed = true;
            return Ok(());
        }
        if theirs["ok"] != true {
            return Err(context(format!("  原版拒绝：{} {}", theirs["illegal"], theirs["error"])));
        }
        self.same(&theirs["state"]).map_err(context)?;
        self.steps += 1;
        self.tracker.record(&before, action, &self.state);
        Ok(())
    }

    fn run(&mut self, index: u64, speed: u64) -> Outcome {
        // 从头随机打、从改造过的局面开始、边界场景、开包练习，各占四分之一
        let kind = index % 4;
        let scale = if kind == 0 { SCALES[(index / 4) as usize % SCALES.len()] } else { 1e-9 };
        let m = json!({"cmd": "start", "seed": self.seed, "speed": speed, "score_scale": scale});
        let theirs = self.ask(&m)?;
        self.state.score_scale = scale;
        self.same(&theirs).map_err(|e| format!("开局\n{e}"))?;
        if kind > 0 {
            while self.state.phase != Phase::Shop {
                if self.state.phase.is_over() {
                    return Ok(());
                }
                self.step()?;
            }
            let scenario = if kind != 2 { SCENARIOS } else { (index / 4) as usize % SCENARIOS };
            let m = setup(&mut self.gen_, &self.state, scenario);
            self.change(m)?;
            self.drill = kind == 3;
            self.rush = [4, 5, 6, 9, 10].contains(&scenario) || self.gen_.chance(0.4);
        }
        for _ in 0..MAX_STEPS_PER_GAME {
            if self.state.phase.is_over() {
                break;
            }
            if self.drill && self.state.phase == Phase::Shop {
                let m = pack_tags(&mut self.gen_);
                self.change(m)?;
                self.rush = self.state.next_blind != Slot::Boss && self.gen_.chance(0.5);
            }
            let chance = match self.state.phase {
                Phase::Pack(_) if self.drill => 0.9,
                Phase::Pack(_) => 0.2,
                _ => 0.06,
            };
            if self.gen_.chance(chance) {
                let m = nudge(&mut self.gen_, &self.state);
                self.change(m)?;
            }
            self.step()?;
        }
        Ok(())
    }
}

fn play_game<'a>(oracle: &'a mut Oracle, o: &Options, index: u64) -> (Game<'a>, Outcome) {
    let mut gen_ = Gen(Fast((o.seed << 40) + index));
    let letters = b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";
    let seed: String = (0..8).map(|_| gen_.one(letters) as char).collect();
    let mut streams = Streams::new(&seed);
    let state = State::new(&mut streams);
    let (tracker, verbose) = (Tracker::default(), o.game.is_some());
    let mut game = Game { oracle, gen_, seed, state, streams, tracker, steps: 0, verbose, rush: false, drill: false, crashed: false };
    // 读不懂原版的状态也算不一致，不能让整批停下
    let result = catch_unwind(AssertUnwindSafe(|| game.run(index, o.speed)));
    let result = result.unwrap_or_else(|e| {
        let text = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()));
        Err(format!("第 {} 步之后程序出错：{}", game.steps, text.unwrap_or_default()))
    });
    (game, result)
}

/// 返回是否全部通过
pub fn run(root: &Path, o: Options) -> bool {
    let start = Instant::now();
    if let Some(index) = o.game {
        let (_, result) = play_game(&mut Oracle::new(root), &o, index);
        println!("{}", result.as_ref().err().map_or("没有差异", |e| e));
        return result.is_ok();
    }
    let (next, steps, stop) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    let total: Mutex<(Counts, Vec<(u64, String)>)> = Mutex::default();
    std::thread::scope(|scope| {
        for _ in 0..o.jobs {
            scope.spawn(|| {
                let mut oracle = Oracle::new(root);
                while steps.load(Relaxed) < o.steps && !stop.load(Relaxed) {
                    let index = next.fetch_add(1, Relaxed);
                    let (game, result) = play_game(&mut oracle, &o, index);
                    steps.fetch_add(game.steps, Relaxed);
                    let crashed = game.crashed;
                    let mut total = total.lock().unwrap();
                    for (k, n) in game.tracker.counts {
                        *total.0.entry(k).or_default() += n;
                    }
                    if result.is_err() || crashed {
                        total.1.extend(result.err().map(|e| (index, e)));
                        stop.store(total.1.len() >= 20, Relaxed);
                        drop(total);
                        oracle = Oracle::new(root); // 出过错的进程不再用
                    }
                }
            });
        }
    });
    let (counts, mut failures) = total.into_inner().unwrap();
    failures.sort();
    let met = report(&counts, o.steps >= 200_000);
    for (index, e) in failures.iter().take(8) {
        println!("---- 对局 {index} 不一致（加 --game {index} 重跑）\n{e}");
    }
    println!(
        "{} 局，{} 步，{} 局不一致；用时 {:.0} 秒，{} 个进程，{} 倍速",
        next.load(Relaxed),
        steps.load(Relaxed),
        failures.len(),
        start.elapsed().as_secs_f64(),
        o.jobs,
        o.speed
    );
    for (k, n) in counts.iter().filter(|(k, _)| k.starts_with("总数") || k.starts_with("动作")) {
        println!("  {k}：{n}");
    }
    println!("覆盖表{}", if met { "全部达标" } else { "没有全部达标" });
    failures.is_empty() && (met || o.steps < COVERAGE_STEPS)
}
