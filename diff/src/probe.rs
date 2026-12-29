//! 真机抽查（PLAN 8.3 节）：生成 20 局的动作文件；真机跑完后，逐步核对它写的日志。
//! 对局编号决定种子和动作，核对时重新生成一遍即可。
//! 也可以给一个文件，照着里面的动作打，比如训练好的策略打的局，见 `recorded`。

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
/// 文件里的一个动作：名字、第几个、目标，写法和 Python 接口一样，位置从 0 起
fn read(v: &Value) -> Action {
    let at = |i: usize| v[i].as_u64().unwrap_or_else(|| panic!("动作 {v} 缺第 {i} 项"));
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
        other => panic!("不认识的动作 {other}"),
    }
}
/// 暗牌推断写成一句话。`[[接口里的第几张, 可能是什么], …]`，位置换成屏幕上从左数第几张，推不出的是 null。
/// 做法的名字里，暗牌写成 `暗@接口里的第几张@`，也换过来
fn dark(note: &mut Value, order: &[u8]) {
    let Some(some) = note["dark"].as_array().cloned() else { return };
    let places: Vec<(u64, u8)> = some.iter().map(|x| x[0].as_u64().unwrap()).map(|i| (i, order[i as usize] + 1)).collect();
    let say: Vec<String> = some.iter().zip(&places).filter_map(|(x, (_, at))| Some(format!("暗{at} 是 {}", x[1].as_str()?))).collect();
    let text = if say.is_empty() { format!("{} 张暗牌，还推不出是什么", some.len()) } else { format!("暗牌推断：{}", say.join("；")) };
    note["dark"] = text.into();
    for row in note["rows"].as_array_mut().unwrap() {
        let name = places.iter().fold(row[0].as_str().unwrap().to_string(), |s, (i, at)| s.replace(&format!("@{i}@"), &at.to_string()));
        row[0] = name.into();
    }
}
/// 照文件打：一行一局，`{"seed": 种子, "actions": [[动作, …], …], "notes": [每一步给真机显示的内容，可以没有]}`。
/// 手牌位置照训练接口的数法（暗牌排在后面），这里换成真机的位置
fn recorded(file: &Path) -> Vec<Game> {
    let text = std::fs::read_to_string(file).expect("读不到对局文件");
    text.lines()
        .map(|line| {
            let v: Value = serde_json::from_str(line).unwrap();
            let seed = v["seed"].as_str().unwrap().to_string();
            let mut env = Env::new(Seed::Original(seed.clone()), &Start::default(), 1.0).unwrap();
            let mut commands = vec![json!({"cmd": "start", "seed": seed, "score_scale": 1.0, "note": v["title"]})];
            let mut actions = vec![];
            for (i, a) in v["actions"].as_array().unwrap().iter().map(read).enumerate() {
                let wrong = |e: Illegal| format!("{seed} 第 {i} 步 {a:?} 不合法：{e:?}");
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
/// 分给几个进程，让各进程的步数接近。只有一个进程时照文件里的先后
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
        println!("进程 {j}：{} 局，{} 步", list.len(), lines.len() - list.len());
    }
}

/// 一局核对下来：全部一致，真机用了几秒；日志中途断了（窗口被关掉），断之前几步都一致；第一处不同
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
        let what = if i == 0 { "开局".to_string() } else { format!("第 {i} 步 {:?}", g.actions[i - 1]) };
        if i > 0 {
            s.step(g.actions[i - 1], &mut streams).unwrap();
        }
        let Some(reply) = replies.next() else { return Verdict::Stopped(i.saturating_sub(1)) };
        if reply["ok"] != true {
            return Verdict::Differs(format!("{what}：真机出错 {}", reply["error"]));
        }
        seconds += reply["seconds"].as_f64().unwrap();
        let diff = compare(&s, &streams, &reply["state"]);
        if !diff.is_empty() {
            return Verdict::Differs(format!("{what}\n  {}", diff.iter().take(12).cloned().collect::<Vec<_>>().join("\n  ")));
        }
    }
    Verdict::Same(seconds)
}

/// 返回是否全部打完、全部一致
pub fn check(dir: &Path, jobs: usize, file: Option<&Path>) -> bool {
    let all = split(jobs, file);
    let total = all.iter().map(Vec::len).sum::<usize>();
    let (mut steps, mut wins, mut good, mut done) = (0, 0, 0, 0);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for (j, list) in all.iter().enumerate() {
        let file = std::fs::File::open(dir.join(format!("log_{j}.jsonl"))).expect("缺少日志");
        let mut replies = BufReader::new(file).lines().map(|l| serde_json::from_str::<Value>(&l.unwrap()).unwrap());
        for g in list {
            let name = format!("{} 目标分 {} 倍，{} 步，{}", g.seed, g.scale, g.actions.len(), if g.won { "通关" } else { "失败" });
            match check_game(g, &mut replies) {
                Verdict::Same(seconds) => {
                    println!("一致    {name}，真机 {seconds:.0} 秒");
                    good += 1;
                    steps += g.actions.len();
                    wins += g.won as usize;
                    for a in &g.actions {
                        *kinds.entry(format!("{a:?}").split(['(', ' ']).next().unwrap().into()).or_default() += 1;
                    }
                }
                Verdict::Stopped(n) => {
                    println!("没打完  {name}，停在第 {n} 步，之前的全部一致");
                    steps += n;
                    break;
                }
                Verdict::Differs(e) => {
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
    println!("{good} / {total} 局打完而且一致，对上 {steps} 步，其中 {wins} 局走完八个底注");
    println!("动作：{kinds:?}");
    good == total && done == jobs && (file.is_some() || wins >= 5)
}
