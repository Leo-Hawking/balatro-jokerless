//! 真机抽查（PLAN 8.3 节）：生成 20 局的动作文件；真机跑完后，逐步核对它写的日志。
//! 对局编号决定种子和动作，核对时重新生成一遍即可。

use crate::case::Gen;
use crate::player::{choose, command};
use crate::snapshot::compare;
use balatro_engine::action::Action;
use balatro_engine::game::{Phase, State};
use balatro_engine::rng::{Fast, Streams};
use balatro_engine::rules::Blind;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

const GAMES: usize = 20;
/// 走完八个底注的局数（要求至少 5）
const WINS: usize = 6;
const MAX_STEPS: usize = 260;

struct Game {
    seed: String,
    scale: f64,
    actions: Vec<Action>,
    commands: Vec<Value>,
    won: bool,
}

/// 只在模拟器里随机打一局。太长，或者会遇到已知差异的，返回 None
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
/// 选出 20 局：6 局通关，其余要打得够久才有价值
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
/// 分给几个进程，让各进程的步数接近
fn split(jobs: usize) -> Vec<Vec<Game>> {
    let mut all = games();
    all.sort_by_key(|g| std::cmp::Reverse(g.actions.len()));
    let mut out: Vec<Vec<Game>> = (0..jobs).map(|_| vec![]).collect();
    for g in all {
        let steps = |list: &Vec<Game>| list.iter().map(|g| g.actions.len()).sum::<usize>();
        out.iter_mut().min_by_key(|l| steps(l)).unwrap().push(g);
    }
    out
}

pub fn plan(dir: &Path, jobs: usize) {
    std::fs::create_dir_all(dir).unwrap();
    for (j, list) in split(jobs).iter().enumerate() {
        let lines: Vec<String> = list.iter().flat_map(|g| &g.commands).map(|c| c.to_string()).collect();
        std::fs::write(dir.join(format!("plan_{j}.jsonl")), lines.join("\n") + "\n").unwrap();
        println!("进程 {j}：{} 局，{} 步", list.len(), lines.len() - list.len());
    }
}

fn check_game(g: &Game, replies: &mut impl Iterator<Item = Value>) -> Result<f64, String> {
    let mut streams = Streams::new(&g.seed);
    let mut s = State::new(&mut streams);
    s.score_scale = g.scale;
    let mut seconds = 0.0;
    for i in 0..=g.actions.len() {
        let what = if i == 0 { "开局".to_string() } else { format!("第 {i} 步 {:?}", g.actions[i - 1]) };
        if i > 0 {
            s.step(g.actions[i - 1], &mut streams).unwrap();
        }
        let reply = replies.next().ok_or(format!("{what}：日志到此为止"))?;
        if reply["ok"] != true {
            return Err(format!("{what}：真机出错 {}", reply["error"]));
        }
        seconds += reply["seconds"].as_f64().unwrap();
        let diff = compare(&s, &streams, &reply["state"]);
        if !diff.is_empty() {
            return Err(format!("{what}\n  {}", diff.iter().take(12).cloned().collect::<Vec<_>>().join("\n  ")));
        }
    }
    Ok(seconds)
}

/// 返回是否全部一致
pub fn check(dir: &Path, jobs: usize) -> bool {
    let (mut steps, mut wins, mut good, mut done) = (0, 0, 0, 0);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for (j, list) in split(jobs).iter().enumerate() {
        let file = std::fs::File::open(dir.join(format!("log_{j}.jsonl"))).expect("缺少日志");
        let mut replies = BufReader::new(file).lines().map(|l| serde_json::from_str::<Value>(&l.unwrap()).unwrap());
        for g in list {
            let name = format!("{} 目标分 {} 倍，{} 步，{}", g.seed, g.scale, g.actions.len(), if g.won { "通关" } else { "失败" });
            match check_game(g, &mut replies) {
                Ok(seconds) => {
                    println!("一致    {name}，真机 {seconds:.0} 秒");
                    good += 1;
                    steps += g.actions.len();
                    wins += g.won as usize;
                    for a in &g.actions {
                        *kinds.entry(format!("{a:?}").split(['(', ' ']).next().unwrap().into()).or_default() += 1;
                    }
                }
                Err(e) => {
                    println!("不一致  {name}\n  {e}");
                    break; // 后面的日志对不上位置了
                }
            }
        }
        if let Some(end) = replies.next().filter(|r| r["done"] == true) {
            println!("进程 {j} 正常结束：游戏版本 {}，{} 倍速，帧率 {}", end["version"], end["speed"], end["fps"]);
            done += 1;
        }
    }
    println!("{good} / {GAMES} 局一致，共 {steps} 步，其中 {wins} 局走完八个底注");
    println!("动作：{kinds:?}");
    good == GAMES && wins >= 5 && done == jobs
}
