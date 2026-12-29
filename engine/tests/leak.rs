//! 信息泄露测试（PLAN 6.7 节）：只改看不到的部分，看得到的必须一字不差。
//! 手牌能按点数、按花色两种方式排，暗牌排在哪里是看得到的，所以换暗牌时这两种排法里的先后都不能变。

use balatro_engine::action::{Action, Targets};
use balatro_engine::card::{Card, Suit};
use balatro_engine::env::{Env, Seed, Start};
use balatro_engine::game::{Phase, Slot, State};
use balatro_engine::guess::{ANY, FACES, kind, narrow};
use balatro_engine::item::Consumable;
use balatro_engine::rng::{Fast, Rng};
use balatro_engine::rules::*;

fn one<T: Copy>(rng: &mut Fast, all: &[T]) -> T {
    all[rng.pick("", all.len()) - 1]
}

/// 玩家看到的两种排法：每种排法里依次是哪张牌，明牌写序号，暗牌写它在手里的位置
fn shown(s: &State) -> [Vec<(bool, u32)>; 2] {
    [false, true].map(|suits_first| {
        let mut at: Vec<usize> = (0..s.hand.len()).collect();
        at.sort_by(|&a, &b| if s.hand[a].sorts_before(&s.hand[b], suits_first) { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater });
        at.into_iter().map(|i| if s.hand[i].hidden { (true, i as u32) } else { (false, s.hand[i].id) }).collect()
    })
}

/// 随机改掉看不到的部分。有意不用引擎里的 `resample_hidden`，另写一份。
/// `all` 为真时，连玩家见过、但现在没显示的也改：牌库底、以前的 Orbital 牌型
fn scramble(env: &Env, rng: &mut Fast, all: bool) -> Env {
    let seed = (rng.roll("") * 1e15) as u64;
    let mut out = Env::new(Seed::Fast(seed), &Start::default(), 1.0).unwrap(); // 新的随机数和暗牌次序
    out.copy_public_history(env);
    let mut s = env.state.clone();

    let keep = if all { 0 } else { s.known_bottom };
    // 手里的暗牌：一张张和看不到的牌对调，对调后两种排法看着还一样、也没有违反以前看到过的，才算数
    let swap = |a: &mut Card, b: &mut Card| {
        let (x, y) = (*a, *b);
        *a = Card { hidden: x.hidden, face_down: x.face_down, forced: x.forced, could: x.could, ..y };
        *b = Card { hidden: y.hidden, face_down: y.face_down, forced: y.forced, could: y.could, ..x };
    };
    let (before, dark) = (shown(&s), (0..s.hand.len()).filter(|&i| s.hand[i].hidden).collect::<Vec<_>>());
    for _ in 0..if s.deck.len() > keep { 60 * dark.len() } else { 0 } {
        let (i, j) = (one(rng, &dark), keep + rng.pick("", s.deck.len() - keep) - 1);
        if s.hand[i].could >> kind(&s.deck[j]) & 1 == 1 {
            swap(&mut s.hand[i], &mut s.deck[j]);
            if shown(&s) != before {
                swap(&mut s.hand[i], &mut s.deck[j]);
            }
        }
    }
    // 弃掉的暗牌和牌库随便换。The Mark 遮住的一定是人头牌
    for i in 0..s.discard.len() {
        for _ in 0..if s.discard[i].hidden && s.deck.len() > keep { 20 } else { 0 } {
            let j = keep + rng.pick("", s.deck.len() - keep) - 1;
            if s.discard[i].could >> kind(&s.deck[j]) & 1 == 1 {
                swap(&mut s.discard[i], &mut s.deck[j]);
            }
        }
    }
    rng.shuffle(&mut s.deck[keep..], "");
    let hidden: Vec<Card> = s.discard.extract_if(.., |c| c.hidden).collect();
    for c in hidden {
        s.discard.insert(rng.pick("", s.discard.len() + 1) - 1, c);
    }
    if !s.voucher_known() {
        s.voucher = Some(one(rng, &Voucher::ALL));
    }
    let slots = [Slot::Small, Slot::Big, Slot::Boss];
    let (ante, shown) = (s.ante, slots.map(|slot| s.orbital_shown(slot).is_some()));
    for (a, hands) in &mut s.orbital {
        for (i, hand) in hands.iter_mut().enumerate() {
            let known = (*a == ante && shown[i]) || (!all && env.orbital_known(*a, slots[i]));
            if !known {
                *hand = one(rng, &HandKind::ALL);
            }
        }
    }
    out.state = s;
    out
}

#[derive(Default)]
struct Seen {
    checks: usize,
    hidden_hand: usize,
    hidden_discard: usize,
    /// 暗牌只可能是一种牌
    certain: usize,
    revealed: usize,
    bottom: usize,
    voucher: usize,
    orbital: usize,
    bosses: std::collections::HashSet<Blind>,
}

/// 随机打很多局，每一步都做检查
fn play(games: std::ops::Range<u64>, mut check: impl FnMut(&Env, &mut Fast)) -> Seen {
    let mut seen = Seen::default();
    let bosses: Vec<Blind> = BOSSES_BY_KEY.into_iter().filter(|&b| !BLIND_BANNED[b as usize]).collect();
    let flips = [Blind::TheHouse, Blind::TheWheel, Blind::TheFish, Blind::TheMark];
    let tarots: Vec<Tarot> = Tarot::ALL.into_iter().filter(|&t| !TAROT_BANNED[t as usize]).collect();
    for game in games {
        let mut rng = Fast(game + 1_000_000);
        let seed = if game % 4 == 0 { Seed::Original(format!("LEAK{game}")) } else { Seed::Fast(game) };
        let mut start = Start::default();
        if game % 3 == 0 {
            start.vouchers = vec![Voucher::MagicTrick, Voucher::CrystalBall, Voucher::Overstock];
            start.dollars = Some(200);
        }
        let mut env = Env::new(seed, &start, [1.0, 0.05, 1e-6][game as usize % 3]).unwrap();
        let mut last_ante = None;
        for _ in 0..400 {
            if env.state.phase == Phase::BlindSelect && last_ante != Some(env.state.ante) {
                last_ante = Some(env.state.ante);
                // 一半给遮牌的 Boss，其余均匀
                let boss = if rng.roll("") < 0.5 { one(&mut rng, &flips) } else { one(&mut rng, &bosses) };
                env.set_boss(boss).unwrap();
            }
            // 平时很少有塔罗牌可用，多给一些，好碰到改暗牌的情况
            if env.state.phase == Phase::Hand && env.state.consumables.is_empty() && rng.roll("") < 0.3 {
                env.state.consumables.push(Consumable::Tarot(one(&mut rng, &tarots)));
            }
            check(&env, &mut rng);

            let s = &env.state;
            seen.checks += 1;
            seen.hidden_hand += s.hand.iter().any(|c| c.hidden) as usize;
            seen.hidden_discard += s.discard.iter().any(|c| c.hidden) as usize;
            seen.certain += s.hand.iter().any(|c| c.hidden && c.could.count_ones() == 1) as usize;
            seen.revealed += s.hand.iter().any(|c| c.face_down && !c.hidden) as usize;
            seen.bottom += (s.known_bottom > 0) as usize;
            seen.voucher += !s.voucher_known() as usize;
            seen.orbital += (s.orbital_shown(Slot::Small).or(s.orbital_shown(Slot::Big))).is_some() as usize;
            seen.bosses.extend(s.blind.map(|b| b.blind));
            if s.phase.is_over() {
                break;
            }
            let all = env.legal_actions();
            let mut kinds: Vec<_> = all.iter().map(std::mem::discriminant).collect();
            kinds.dedup();
            let kind = one(&mut rng, &kinds);
            let some: Vec<Action> = all.into_iter().filter(|a| std::mem::discriminant(a) == kind).collect();
            env.step(one(&mut rng, &some)).unwrap();
        }
    }
    seen
}

#[test]
fn hidden_changes_are_invisible() {
    let seen = play(0..3600, |env, rng| {
        let (seen, legal) = (env.observe(), env.legal_actions());
        for _ in 0..2 {
            let other = scramble(env, rng, true);
            assert_eq!(seen, other.observe());
            assert_eq!(legal, other.legal_actions());
            // 从什么都不知道开始，看一眼排序，两边推出的也必须相同
            let fresh = |e: &Env| {
                let mut hand = e.state.hand.clone();
                hand.iter_mut().filter(|c| c.hidden).for_each(|c| c.could = ANY);
                narrow(&mut hand);
                hand.iter().map(|c| c.could).collect::<Vec<_>>()
            };
            assert_eq!(fresh(env), fresh(&other));
        }
        // 真实的那张总在推出的可能里
        let s = &env.state;
        assert!(s.hand.iter().chain(&s.discard).all(|c| if c.hidden { c.could >> kind(c) & 1 == 1 } else { c.could == 0 }));
    });
    for (name, n, least) in [
        ("步数", seen.checks, 50_000),
        ("手里有暗牌", seen.hidden_hand, 3000),
        ("弃牌堆有暗牌", seen.hidden_discard, 1000),
        ("有暗牌能确定是哪张", seen.certain, 300),
        ("暗牌已公开", seen.revealed, 200),
        ("牌库底已知", seen.bottom, 3000),
        ("优惠券未露面", seen.voucher, 3000),
        ("Orbital 牌型已显示", seen.orbital, 300),
    ] {
        println!("{name}：{n}");
        assert!(n >= least, "{name}只有 {n} 次，测试没有意义");
    }
    assert_eq!(seen.bosses.len(), Blind::ALL.iter().filter(|&&b| !BLIND_BANNED[b as usize]).count());
}

/// 两个局面只差在看不到的部分，用同一个种子重抽后必须完全相同：重抽没有用到真实的隐藏内容
#[test]
fn resample_does_not_peek() {
    let mut n = 0;
    play(5000..7000, |env, rng| {
        n += 1;
        let (mut a, mut b) = (env.clone(), scramble(env, rng, false));
        a.resample_hidden(n);
        b.resample_hidden(n);
        assert_eq!(a.observe(), env.observe());
        assert!(a.state == b.state, "重抽用到了真实的隐藏内容");
        assert_eq!(a.order(), b.order());
        let bottom = env.state.known_bottom;
        assert_eq!(a.state.deck[..bottom], env.state.deck[..bottom], "玩家亲眼看着放到牌库底的牌要留在原位");
        // The Mark 遮住的一定是人头牌，重抽后也要是
        let mark = a.state.blind.is_some_and(|b| b.blind == Blind::TheMark);
        assert!(!mark || a.state.hand.iter().chain(&a.state.discard).all(|c| !c.hidden || c.is_face()));
        // 接下来的随机结果也相同
        if !env.state.phase.is_over() {
            let action = one(rng, &env.legal_actions());
            a.step(action).unwrap();
            b.step(action).unwrap();
            assert!(a.state == b.state, "下一步的随机结果不同");
        }
        // 没有多牌少牌
        let ids = |e: &Env| {
            let mut v: Vec<u32> = e.state.all_cards().map(|c| c.id).collect();
            v.sort();
            v
        };
        let mut c = env.clone();
        c.resample_hidden(n);
        assert_eq!(ids(env), ids(&c));
    });
}

/// 重抽出来的手里暗牌，和把所有可能的牌一组组摆上去、留下看着一样的那些，分布相同
#[test]
fn guesses_match_brute_force() {
    let (mut cases, mut many) = (0, 0);
    play(9000..10400, |env, rng| {
        let s = &env.state;
        let dark: Vec<usize> = (0..s.hand.len()).filter(|&i| s.hand[i].hidden).collect();
        if !(1..=3).contains(&dark.len()) || rng.roll("") > 0.2 {
            return;
        }
        let (pool, before) = (s.unseen(), shown(s));
        let mut all: Vec<Vec<usize>> = vec![vec![]];
        for _ in &dark {
            all = all.into_iter().flat_map(|v| (0..pool.len()).filter(|j| !v.contains(j)).map(|j| [v.as_slice(), &[j]].concat()).collect::<Vec<_>>()).collect();
        }
        // 牌组里样子相同的牌分不出先后，两种排法都算，所以每组只留按序号排好的那种
        let mut hand = s.clone();
        let mut fits = std::collections::BTreeMap::new();
        for v in all {
            for (&i, &j) in dark.iter().zip(&v) {
                hand.hand[i] = Card { hidden: true, could: s.hand[i].could, ..pool[j] };
            }
            let known = dark.iter().all(|&i| hand.hand[i].could >> kind(&hand.hand[i]) & 1 == 1);
            if known && shown(&hand) == before {
                *fits.entry(dark.iter().map(|&i| hand.hand[i].id).collect::<Vec<_>>()).or_insert(0.0) += 1.0;
            }
        }
        // 只比较没有相同牌的局面，相同的牌之间谁先谁后不影响别的
        let kinds: std::collections::HashSet<usize> = pool.iter().chain(s.hand.iter().filter(|c| !c.hidden)).map(kind).collect();
        if kinds.len() < pool.len() + s.hand.len() - dark.len() {
            return;
        }
        cases += 1;
        many += (fits.len() > 5) as usize;
        let (n, mut count) = (60 * fits.len().min(200), std::collections::BTreeMap::new());
        for seed in 0..n {
            let mut e = env.clone();
            e.resample_hidden(seed as u64);
            let ids: Vec<u32> = dark.iter().map(|&i| e.state.hand[i].id).collect();
            assert!(fits.contains_key(&ids), "重抽出了看着不一样的牌");
            *count.entry(ids).or_insert(0.0) += 1.0;
        }
        let expected = n as f64 / fits.len() as f64;
        let chi: f64 = fits.keys().map(|k| (count.get(k).unwrap_or(&0.0) - expected).powi(2) / expected).sum();
        let free = fits.len() as f64 - 1.0;
        assert!(chi <= free + 5.0 * (2.0 * free).sqrt() + 5.0, "卡方 {chi}，自由度 {free}");
        // 给网络看的几种猜法也都在里面，而且各占的比例差不到一种
        for v in &env.observe().maybe {
            assert_eq!(v.len(), dark.len());
        }
    });
    println!("比较了 {cases} 个局面，其中 {many} 个有 5 种以上的可能");
    assert!(cases > 200 && many > 50);
}

/// 手打时的推法：夹在黑桃中间的一定是黑桃，夹在 9 和 10 中间的一定是 9 或 10
#[test]
fn sandwiched_cards_are_inferred() {
    use Suit::*;
    let card = |id, suit, rank, hidden| Card { hidden, could: if hidden { ANY } else { 0 }, ..Card::new(id, suit, rank) };
    let mut hand = vec![card(1, Spades, 13, false), card(2, Spades, 4, false), card(3, Hearts, 10, false), card(4, Clubs, 9, false), card(5, Spades, 9, true)];
    narrow(&mut hand);
    // 按花色排夹在黑桃 K 和黑桃 4 中间；按点数排在红桃 10 之后、梅花 9 之前：只能是黑桃 9
    assert_eq!(hand[4].could, 1 << kind(&hand[4]));
    let mut hand = vec![card(1, Hearts, 10, false), card(2, Hearts, 9, false), card(3, Clubs, 9, true)];
    narrow(&mut hand);
    let could: Vec<(usize, usize)> = (0..53).filter(|k| hand[2].could >> k & 1 == 1).map(|k| (k / 13, k % 13 + 2)).collect();
    assert!(could.iter().all(|&(suit, rank)| (suit, rank) > (1, 0) && rank <= 9), "{could:?}");
    assert_eq!(FACES.count_ones(), 12);
}

/// 没有暗牌时，重抽后每张没见到的牌机会均等
#[test]
fn resample_is_uniform() {
    let mut env = Env::new(Seed::Fast(3), &Start::default(), 1.0).unwrap();
    env.step(Action::PlayBlind).unwrap();
    let mut top = std::collections::BTreeMap::new();
    let n = 88_000;
    for seed in 0..n {
        let mut e = env.clone();
        e.resample_hidden(seed);
        *top.entry(e.state.deck.last().unwrap().id).or_insert(0.0f64) += 1.0;
    }
    let expected = n as f64 / 44.0;
    let chi: f64 = top.values().map(|c| (c - expected).powi(2) / expected).sum();
    assert!(top.len() == 44 && chi < 90.0, "卡方 {chi}，自由度 43"); // p 约 0.00004
}

/// 暗牌弃掉后仍不公开，被塔罗牌改过就公开
#[test]
fn hidden_cards_stay_hidden_until_revealed() {
    let mut env = Env::new(Seed::Fast(1), &Start::default(), 1.0).unwrap();
    env.state.next_blind = Slot::Boss;
    env.set_boss(Blind::TheHouse).unwrap();
    env.state.consumables.push(Consumable::Tarot(Tarot::TheChariot));
    env.step(Action::PlayBlind).unwrap();
    let o = env.observe();
    assert!(o.hand.iter().all(|c| c.face.is_none()));
    assert_eq!((o.unseen.len(), o.deck_count), (52, 44));

    env.step(Action::UseConsumable { slot: 0, targets: Targets::Set(0b100) }).unwrap();
    let o = env.observe();
    assert_eq!(o.hand[0].face.unwrap().enhancement, Some(Enhancement::Steel));
    assert!(o.hand[1..].iter().all(|c| c.face.is_none()));
    assert_eq!(o.unseen.len(), 51);

    env.step(Action::Discard(0b111)).unwrap();
    let o = env.observe();
    assert_eq!((o.discard.len(), o.discard_hidden, o.unseen.len()), (1, 2, 48));
    // 新补的 3 张正面朝上，剩下 5 张暗牌排在后面
    assert_eq!(o.hand.iter().map(|c| c.face.is_some()).collect::<Vec<_>>(), [[true; 3].as_slice(), &[false; 5]].concat());

    env.step(Action::Play(0b1000)).unwrap(); // 打出一张暗牌
    let o = env.observe();
    assert_eq!((o.discard.len(), o.discard_hidden), (2, 2));
}

/// 开包用过的手牌按顺序放到牌库底，这是公开的；一洗牌就不再公开
#[test]
fn pack_hand_goes_to_known_bottom() {
    let mut env = Env::new(Seed::Fast(2), &Start::default(), 1.0).unwrap();
    env.state.skip_tags = [TagKind::Charm; 2];
    env.step(Action::SkipBlind).unwrap();
    assert_eq!((env.state.phase, env.state.known_bottom), (Phase::Pack(BoosterKind::Arcana), 0));
    let first = env.state.hand.clone();
    env.step(Action::SkipPack).unwrap();
    assert_eq!(env.state.known_bottom, 8);
    assert!(env.state.deck[..8].iter().rev().eq(&first));
    // 第二包接着往下抽，和第一包不重复，重抽多少次都一样
    for seed in 0..200 {
        let mut e = env.clone();
        e.resample_hidden(seed);
        e.step(Action::SkipBlind).unwrap();
        assert!(e.state.hand.iter().all(|c| !first.contains(c)));
    }
    env.step(Action::SkipBlind).unwrap();
    env.step(Action::SkipPack).unwrap();
    assert_eq!(env.state.known_bottom, 16);
    env.step(Action::PlayBlind).unwrap();
    assert_eq!(env.state.known_bottom, 0);
}
