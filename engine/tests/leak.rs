//! 信息泄露测试（PLAN 6.7 节）：只改看不到的部分，看得到的必须一字不差。

use balatro_engine::action::{Action, Targets};
use balatro_engine::card::Card;
use balatro_engine::env::{Env, Seed, Start};
use balatro_engine::game::{Phase, Slot};
use balatro_engine::item::Consumable;
use balatro_engine::rng::{Fast, Rng};
use balatro_engine::rules::*;

fn one<T: Copy>(rng: &mut Fast, all: &[T]) -> T {
    all[rng.pick("", all.len()) - 1]
}

/// 随机改掉看不到的部分。有意不用引擎里的 `resample_hidden`，另写一份。
/// `all` 为真时，连玩家见过、但现在没显示的也改：牌库底、以前的 Orbital 牌型
fn scramble(env: &Env, rng: &mut Fast, all: bool) -> Env {
    let seed = (rng.roll("") * 1e15) as u64;
    let mut out = Env::new(Seed::Fast(seed), &Start::default(), 1.0).unwrap(); // 新的随机数和暗牌次序
    out.copy_public_history(env);
    let mut s = env.state.clone();

    let keep = if all { 0 } else { s.known_bottom };
    let mut pool: Vec<Card> = s.deck.drain(keep..).collect();
    let deck_count = pool.len();
    pool.extend(s.hand.iter().chain(&s.discard).filter(|c| c.hidden));
    rng.shuffle(&mut pool, "");
    if s.blind.is_some_and(|b| b.blind == Blind::TheMark) {
        pool.sort_by_key(|c| c.is_face()); // 遮住的一定是人头牌
    }
    for c in s.hand.iter_mut().chain(&mut s.discard).filter(|c| c.hidden) {
        *c = Card { hidden: true, face_down: c.face_down, forced: c.forced, ..pool.pop().unwrap() };
    }
    assert_eq!(pool.len(), deck_count);
    rng.shuffle(&mut pool, "");
    s.deck.extend(pool.into_iter().map(|c| Card { hidden: false, face_down: false, ..c }));
    // 原版抽牌后按点数排好，暗牌换了，它们在手里的位置也会变。弃牌堆同理
    for cards in [&mut s.hand, &mut s.discard] {
        let hidden: Vec<Card> = cards.extract_if(.., |c| c.hidden).collect();
        for c in hidden {
            cards.insert(rng.pick("", cards.len() + 1) - 1, c);
        }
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
    let seen = play(0..3000, |env, rng| {
        let (seen, legal) = (env.observe(), env.legal_actions());
        for _ in 0..2 {
            let other = scramble(env, rng, true);
            assert_eq!(seen, other.observe());
            assert_eq!(legal, other.legal_actions());
        }
    });
    for (name, n, least) in [
        ("步数", seen.checks, 50_000),
        ("手里有暗牌", seen.hidden_hand, 3000),
        ("弃牌堆有暗牌", seen.hidden_discard, 1000),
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
        assert_eq!(a.state, b.state);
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
            assert_eq!(a.state, b.state);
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

/// 暗牌的先后和点数无关。直接用真实手牌顺序的话，第一张暗牌平均大得多
#[test]
fn hidden_order_is_random() {
    let (mut first, mut last, mut games) = (0.0, 0.0, 0.0);
    for game in 0..20_000 {
        let mut env = Env::new(Seed::Fast(game), &Start::default(), 1.0).unwrap();
        env.state.next_blind = Slot::Boss;
        env.set_boss(Blind::TheHouse).unwrap();
        env.step(Action::PlayBlind).unwrap();
        let order = env.order();
        let rank = |i: usize| env.state.hand[order[i] as usize].rank as f64;
        first += rank(0);
        last += rank(7);
        games += 1.0;
    }
    let gap = (first - last).abs() / games;
    assert!(gap < 0.15, "第一张和最后一张暗牌的点数平均相差 {gap}"); // 标准误约 0.04
}

/// 重抽后每张没见到的牌机会均等
#[test]
fn resample_is_uniform() {
    let mut env = Env::new(Seed::Fast(3), &Start::default(), 1.0).unwrap();
    env.state.next_blind = Slot::Boss;
    env.set_boss(Blind::TheHouse).unwrap();
    env.step(Action::PlayBlind).unwrap();
    let (mut top, mut hand) = ([0.0f64; 53], [0.0f64; 53]);
    let n = 104_000;
    for seed in 0..n {
        let mut e = env.clone();
        e.resample_hidden(seed);
        top[e.state.deck.last().unwrap().id as usize] += 1.0;
        hand[e.state.hand[e.order()[0] as usize].id as usize] += 1.0;
    }
    for (name, count) in [("牌库顶", top), ("第一张暗牌", hand)] {
        let expected = n as f64 / 52.0;
        let chi: f64 = count[1..].iter().map(|c| (c - expected).powi(2) / expected).sum();
        assert!(chi < 100.0, "{name}：卡方 {chi}，自由度 51"); // p 约 0.00005
    }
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
