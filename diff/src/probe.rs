//! Checks in the real game (PLAN section 8.3): writes the actions of 20 runs, and compares the log step by step once the game has played them.
//! The number of a run determines its seed and actions, so they are simply generated again for the comparison.
//! A file can be given instead, for example runs played by a trained network, see `recorded`.

use crate::case::Gen;
use crate::player::{choose, command};
use crate::snapshot::compare;
use balatro_engine::action::{Action, Targets};
use balatro_engine::env::{Env, Seed, Start};
use balatro_engine::game::{Illegal, Phase, State};
use balatro_engine::rng::{Fast, Streams};
use balatro_engine::rules::Blind;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

const GAMES: usize = 20;
/// Runs that complete all eight Antes (at least 5 are required)
const WINS: usize = 6;
const MAX_STEPS: usize = 260;

struct Game {
    seed: String,
    scale: f64,
    actions: Vec<Action>,
    commands: Vec<Value>,
    won: bool,
}

/// Plays one random run in the simulator only. Returns None if it is too long or meets a known divergence
fn generate(index: u64) -> Option<Game> {
    let mut gen_ = Gen(Fast((77 << 40) + index));
    let letters = b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";
    let seed: String = (0..8).map(|_| gen_.one(letters) as char).collect();
    let scale = gen_.one(&[1.0, 0.3, 0.1, 0.02, 0.0001, 0.000001]);
    let mut streams = Streams::new(&seed);
    let mut s = State::new(&mut streams);
    s.score_scale = scale;
    let mut commands = vec![json!({"cmd": "start", "seed": seed, "score_scale": scale})];
    let mut actions = vec![];
    while !s.phase.is_over() {
        if actions.len() >= MAX_STEPS {
            return None;
        }
        let a = choose(&mut gen_, &s, &mut vec![]);
        commands.push(command(&s, a));
        actions.push(a);
        s.step(a, &mut streams).unwrap();
    }
    let crash = s.phase == Phase::Lost && s.hand.is_empty() && s.blind.is_some_and(|b| b.blind == Blind::CeruleanBell);
    (!crash).then_some(Game { seed, scale, actions, commands, won: s.phase == Phase::Won })
}
/// Picks 20 runs: 6 wins, and losses that last long enough to be worth checking
fn games() -> Vec<Game> {
    let (mut wins, mut losses) = (vec![], vec![]);
    for g in (0..).filter_map(generate) {
        if g.won && wins.len() < WINS {
            wins.push(g);
        } else if !g.won && g.actions.len() >= 25 && losses.len() < GAMES - WINS {
            losses.push(g);
        }
        if wins.len() + losses.len() == GAMES {
            break;
        }
    }
    wins.extend(losses);
    wins
}
/// One action in the file: name, index, targets, written as in the Python interface, positions starting at 0
fn read(v: &Value) -> Action {
    let at = |i: usize| v[i].as_u64().unwrap_or_else(|| panic!("action {v} has no item {i}"));
    let targets = || match &v[2] {
        Value::Null => Targets::None,
        Value::Array(x) => Targets::Ordered { change: x[0].as_u64().unwrap() as u8, copy_from: x[1].as_u64().unwrap() as u8 },
        _ => Targets::Set(at(2) as _),
    };
    match v[0].as_str().unwrap() {
        "play_blind" => Action::PlayBlind,
        "skip_blind" => Action::SkipBlind,
        "reroll_boss" => Action::RerollBoss,
        "play" => Action::Play(at(1) as _),
        "discard" => Action::Discard(at(1) as _),
        "buy_card" => Action::BuyCard(at(1) as u8),
        "buy_and_use" => Action::BuyAndUse(at(1) as u8),
        "buy_voucher" => Action::BuyVoucher(at(1) as u8),
        "open_pack" => Action::OpenPack(at(1) as u8),
        "reroll" => Action::Reroll,
        "leave_shop" => Action::LeaveShop,
        "pick" => Action::PickFromPack { index: at(1) as u8, targets: targets() },
        "skip_pack" => Action::SkipPack,
        "use" => Action::UseConsumable { slot: at(1) as u8, targets: targets() },
        "sell" => Action::SellConsumable(at(1) as u8),
        other => panic!("unknown action {other}"),
    }
}
/// Turns what is known about hidden cards into one sentence. `[[position in the interface, what it can be], …]`; positions become the place from the left on screen, and null means nothing is known.
/// In the names of options a hidden card is written `@position in the interface@`, which is replaced as well
fn dark(note: &mut Value, order: &[u8]) {
    let Some(some) = note["dark"].as_array().cloned() else { return };
    let places: Vec<(u64, u8)> = some.iter().map(|x| x[0].as_u64().unwrap()).map(|i| (i, order[i as usize] + 1)).collect();
    let say: Vec<String> = some.iter().zip(&places).filter_map(|(x, (_, at))| Some(format!("card {at} is {}", x[1].as_str()?))).collect();
    let text = if say.is_empty() { format!("{} hidden cards, nothing known about them yet", some.len()) } else { format!("Hidden cards: {}", say.join("; ")) };
    note["dark"] = text.into();
    for row in note["rows"].as_array_mut().unwrap() {
        let name = places.iter().fold(row[0].as_str().unwrap().to_string(), |s, (i, at)| s.replace(&format!("@{i}@"), &at.to_string()));
        row[0] = name.into();
    }
}
/// Plays from a file with one run per line, `{"seed": seed, "actions": [[action, …], …], "notes": [what the game shows at each step, optional]}`.
/// Hand positions are counted as in the training interface (hidden cards last) and turned into the real ones here
fn recorded(file: &Path) -> Vec<Game> {
    let text = std::fs::read_to_string(file).expect("cannot read the file of runs");
    text.lines()
        .map(|line| {
            let v: Value = serde_json::from_str(line).unwrap();
            let seed = v["seed"].as_str().unwrap().to_string();
            let mut env = Env::new(Seed::Original(seed.clone()), &Start::default(), 1.0).unwrap();
            let mut commands = vec![json!({"cmd": "start", "seed": seed, "score_scale": 1.0, "note": v["title"]})];
            let mut actions = vec![];
            for (i, a) in v["actions"].as_array().unwrap().iter().map(read).enumerate() {
                let wrong = |e: Illegal| format!("{seed} step {i} {a:?} is illegal: {e:?}");
                let real = env.to_state(a).map_err(wrong).unwrap();
                let mut c = command(&env.state, real);
                c["note"] = v["notes"][i].clone();
                dark(&mut c["note"], &env.order());
                commands.push(c);
                actions.push(real);
                env.step(a).map_err(wrong).unwrap();
            }
            Game { seed, scale: 1.0, actions, commands, won: env.state.phase == Phase::Won }
        })
        .collect()
}
/// Splits the runs over the processes with similar numbers of steps. A single process keeps the order of the file
fn split(jobs: usize, file: Option<&Path>) -> Vec<Vec<Game>> {
    let mut all = file.map_or_else(games, recorded);
    if jobs > 1 {
        all.sort_by_key(|g| std::cmp::Reverse(g.actions.len()));
    }
    let mut out: Vec<Vec<Game>> = (0..jobs).map(|_| vec![]).collect();
    for g in all {
        let steps = |list: &Vec<Game>| list.iter().map(|g| g.actions.len()).sum::<usize>();
        out.iter_mut().min_by_key(|l| steps(l)).unwrap().push(g);
    }
    out
}

pub fn plan(dir: &Path, jobs: usize, file: Option<&Path>) {
    std::fs::create_dir_all(dir).unwrap();
    for (j, list) in split(jobs, file).iter().enumerate() {
        let lines: Vec<String> = list.iter().flat_map(|g| &g.commands).map(|c| c.to_string()).collect();
        std::fs::write(dir.join(format!("plan_{j}.jsonl")), lines.join("\n") + "\n").unwrap();
        println!("process {j}: {} runs, {} steps", list.len(), lines.len() - list.len());
    }
}

/// Result for one run: all the same, with the seconds the game took; the log ends early (window closed), with the number of steps that agree; or the first difference
enum Verdict {
    Same(f64),
    Stopped(usize),
    Differs(String),
}
fn check_game(g: &Game, replies: &mut impl Iterator<Item = Value>) -> Verdict {
    let mut streams = Streams::new(&g.seed);
    let mut s = State::new(&mut streams);
    s.score_scale = g.scale;
    let mut seconds = 0.0;
    for i in 0..=g.actions.len() {
        let what = if i == 0 { "start".to_string() } else { format!("step {i} {:?}", g.actions[i - 1]) };
        if i > 0 {
            s.step(g.actions[i - 1], &mut streams).unwrap();
        }
        let Some(reply) = replies.next() else { return Verdict::Stopped(i.saturating_sub(1)) };
        if reply["ok"] != true {
            return Verdict::Differs(format!("{what}: the game failed {}", reply["error"]));
        }
        seconds += reply["seconds"].as_f64().unwrap();
        let diff = compare(&s, &streams, &reply["state"]);
        if !diff.is_empty() {
            return Verdict::Differs(format!("{what}\n  {}", diff.iter().take(12).cloned().collect::<Vec<_>>().join("\n  ")));
        }
    }
    Verdict::Same(seconds)
}

/// Returns whether every run was finished and agrees
pub fn check(dir: &Path, jobs: usize, file: Option<&Path>) -> bool {
    let all = split(jobs, file);
    let total = all.iter().map(Vec::len).sum::<usize>();
    let (mut steps, mut wins, mut good, mut done) = (0, 0, 0, 0);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for (j, list) in all.iter().enumerate() {
        let file = std::fs::File::open(dir.join(format!("log_{j}.jsonl"))).expect("log is missing");
        let mut replies = BufReader::new(file).lines().map(|l| serde_json::from_str::<Value>(&l.unwrap()).unwrap());
        for g in list {
            let name = format!("{} target ×{}, {} steps, {}", g.seed, g.scale, g.actions.len(), if g.won { "won" } else { "lost" });
            match check_game(g, &mut replies) {
                Verdict::Same(seconds) => {
                    println!("same       {name}, {seconds:.0} seconds in the game");
                    good += 1;
                    steps += g.actions.len();
                    wins += g.won as usize;
                    for a in &g.actions {
                        *kinds.entry(format!("{a:?}").split(['(', ' ']).next().unwrap().into()).or_default() += 1;
                    }
                }
                Verdict::Stopped(n) => {
                    println!("unfinished {name}, stopped at step {n}, all the same before that");
                    steps += n;
                    break;
                }
                Verdict::Differs(e) => {
                    println!("different  {name}\n  {e}");
                    break; // the rest of the log no longer lines up
                }
            }
        }
        if let Some(end) = replies.next().filter(|r| r["done"] == true) {
            println!("process {j} ended normally: game version {}, speed {}, {} frames per second", end["version"], end["speed"], end["fps"]);
            done += 1;
        }
    }
    println!("{good} of {total} runs finished and the same, {steps} steps compared, {wins} runs completed all eight Antes");
    println!("actions: {kinds:?}");
    good == total && done == jobs && (file.is_some() || wins >= 5)
}
