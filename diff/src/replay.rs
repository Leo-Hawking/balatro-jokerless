//! Replays of whole runs: the same seed and the same actions, with the full state compared after every step. The run's number determines seed and actions, so it can be repeated alone.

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
    /// Only this run, printing every step
    pub game: Option<u64>,
    /// Speed of the original's animations. 4 is the fastest setting in the game
    pub speed: u64,
}

/// With more cards than this in hand, not all actions are listed: there would be far too many
const MAX_ENUMERATED_HAND: usize = 12;
/// Where the original fails when pseudorandom_element picks from an empty table
const EMPTY_PICK_CRASH: &str = "misc_functions.lua:266";
const MAX_STEPS_PER_GAME: usize = 600;
/// From this many steps on, the coverage table must be met as well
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
    /// Skip to the Boss as fast as possible
    rush: bool,
    /// Pack practice: keep using changing consumables inside every pack
    drill: bool,
    /// The original has crashed, and its process cannot be used any more
    crashed: bool,
}
type Outcome<T = ()> = Result<T, String>;

impl Game<'_> {
    fn ask(&mut self, m: &Value) -> Outcome<Value> {
        let mut reply = self.oracle.request(m);
        if reply["ok"] != true {
            return Err(format!("the original refused {m}\n  {reply}"));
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
    /// After the position is changed, the simulator goes on from the original's state
    fn change(&mut self, m: Value) -> Outcome {
        if self.verbose {
            println!("change {m}");
        }
        let scale = m["state"]["score_scale"].as_f64().unwrap_or(self.state.score_scale);
        let theirs = self.ask(&m)?;
        self.state = import(&theirs, scale);
        self.streams = import_streams(&self.seed, &theirs);
        self.same(&theirs).map_err(|e| format!("reading the changed position\n{e}"))
    }
    /// A run that is not over must have legal actions, and the list must agree with the check of single actions
    fn check_actions(&mut self) -> Outcome {
        if self.state.hand.len() > MAX_ENUMERATED_HAND {
            return Ok(());
        }
        let all = self.state.legal_actions();
        if all.is_empty() {
            return Err("no legal action".into());
        }
        let a = choose(&mut self.gen_, &self.state, &mut vec![]);
        if all.contains(&a) { Ok(()) } else { Err(format!("legal_actions() misses {a:?}")) }
    }
    fn step(&mut self) -> Outcome {
        self.check_actions()?;
        let mut rejected = vec![];
        let mut action = choose(&mut self.gen_, &self.state, &mut rejected);
        if self.drill && matches!(self.state.phase, Phase::Pack(_)) {
            // use what is in the slots first; only if that is impossible, pick a card or skip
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
                return Err(format!("the simulator calls {a:?} illegal ({:?}), the original replied ok={} {}; consumables {:?}", self.state.check(a), reply["ok"], reply["error"], self.state.consumables));
            }
            *self.tracker.counts.entry("total illegal on both sides".into()).or_default() += 1;
        }
        let m = command(&self.state, action);
        if self.verbose {
            println!("{} {:?} {action:?}", self.steps + 1, self.state.phase);
        }
        let before = self.state.clone();
        self.state.step(action, &mut self.streams).map_err(|e| e.0.to_string())?;
        let context = |e: String| {
            format!("step {} {action:?}\n  before: {:?} Ante {} {:?} money {} hand {} deck {}\n{e}",
                self.steps + 1, before.phase, before.ante, before.blind.map(|b| b.blind), before.dollars, before.hand.len(), before.deck.len())
        };
        let theirs = self.oracle.request(&m);
        // with both hand and deck empty, Cerulean Bell has no card to force and the original crashes, see docs/DIVERGENCES.md
        let crashed = theirs["error"].as_str().is_some_and(|e| e.contains(EMPTY_PICK_CRASH));
        if crashed && self.state.phase == Phase::Lost && self.state.blind.is_some_and(|b| b.blind == Blind::CeruleanBell) {
            *self.tracker.counts.entry("total crashes of the original with Cerulean Bell and an empty hand".into()).or_default() += 1;
            self.crashed = true;
            return Ok(());
        }
        if theirs["ok"] != true {
            return Err(context(format!("  the original refused: {} {}", theirs["illegal"], theirs["error"])));
        }
        self.same(&theirs["state"]).map_err(context)?;
        self.steps += 1;
        self.tracker.record(&before, action, &self.state);
        Ok(())
    }

    fn run(&mut self, index: u64, speed: u64) -> Outcome {
        // a quarter each: random play from the start, from a changed position, edge cases, pack practice
        let kind = index % 4;
        let scale = if kind == 0 { SCALES[(index / 4) as usize % SCALES.len()] } else { 1e-9 };
        let m = json!({"cmd": "start", "seed": self.seed, "speed": speed, "score_scale": scale});
        let theirs = self.ask(&m)?;
        self.state.score_scale = scale;
        self.same(&theirs).map_err(|e| format!("start\n{e}"))?;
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
    // a state of the original that cannot be read also counts as different and must not stop the whole batch
    let result = catch_unwind(AssertUnwindSafe(|| game.run(index, o.speed)));
    let result = result.unwrap_or_else(|e| {
        let text = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()));
        Err(format!("the program failed after step {}: {}", game.steps, text.unwrap_or_default()))
    });
    (game, result)
}

/// Returns whether everything passed
pub fn run(root: &Path, o: Options) -> bool {
    let start = Instant::now();
    if let Some(index) = o.game {
        let (_, result) = play_game(&mut Oracle::new(root), &o, index);
        println!("{}", result.as_ref().err().map_or("no difference", |e| e));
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
                        oracle = Oracle::new(root); // a process that has failed is not used again
                    }
                }
            });
        }
    });
    let (counts, mut failures) = total.into_inner().unwrap();
    failures.sort();
    let met = report(&counts, o.steps >= 200_000);
    for (index, e) in failures.iter().take(8) {
        println!("---- run {index} is different (repeat it with --game {index})\n{e}");
    }
    println!(
        "{} runs, {} steps, {} runs different; {:.0} seconds, {} processes, speed {}",
        next.load(Relaxed),
        steps.load(Relaxed),
        failures.len(),
        start.elapsed().as_secs_f64(),
        o.jobs,
        o.speed
    );
    for (k, n) in counts.iter().filter(|(k, _)| k.starts_with("total") || k.starts_with("action")) {
        println!("  {k}: {n}");
    }
    println!("coverage table: {}", if met { "all met" } else { "not all met" });
    failures.is_empty() && (met || o.steps < COVERAGE_STEPS)
}
