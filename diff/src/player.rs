//! 随机策略：先选动作种类，再选参数；以及随机改造局面。

use crate::case::Gen;
use crate::oracle::{center, edition, front};
use balatro_engine::action::{Action, CardSet, Targets};
use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::game::{Phase, State, positions};
use balatro_engine::item::{Consumable, Item};
use balatro_engine::rules::*;
use balatro_engine::score::poker_hand;
use serde_json::{Map, Value, json};

#[derive(Clone, Copy)]
enum Kind {
    PlayBlind,
    SkipBlind,
    RerollBoss,
    Play,
    Discard,
    BuyCard,
    BuyAndUse,
    BuyVoucher,
    OpenPack,
    Reroll,
    LeaveShop,
    Pick,
    SkipPack,
    Use,
    Sell,
}

/// 各阶段里每种动作的权重
fn weights(phase: Phase) -> &'static [(Kind, usize)] {
    use Kind::*;
    match phase {
        Phase::BlindSelect => &[(PlayBlind, 6), (SkipBlind, 3), (RerollBoss, 1), (Use, 5), (Sell, 1)],
        Phase::Hand => &[(Play, 8), (Discard, 6), (Use, 6), (Sell, 1)],
        Phase::Shop => &[
            (BuyCard, 4),
            (BuyAndUse, 6),
            (BuyVoucher, 6),
            (OpenPack, 5),
            (Reroll, 3),
            (LeaveShop, 4),
            (Use, 4),
            (Sell, 1),
        ],
        _ => &[(Pick, 10), (SkipPack, 1), (Use, 4), (Sell, 1)],
    }
}

/// 从 n 张手牌里选 size 张；多半会带上被强制选中的牌
fn select(gen_: &mut Gen, hand: &[Card], size: usize) -> CardSet {
    let mut set = 0u64;
    if gen_.chance(0.95) {
        set = hand.iter().enumerate().filter(|(_, c)| c.forced).fold(0, |s, (i, _)| s | 1 << i);
    }
    while (set.count_ones() as usize) < size.min(hand.len()) {
        set |= 1 << gen_.below(hand.len());
    }
    set
}
fn targets(gen_: &mut Gen, s: &State, c: Consumable) -> Targets {
    let (min, max) = c.targets();
    let n = s.hand.len();
    if max == 0 || n == 0 {
        Targets::None
    } else if c == Consumable::Tarot(Tarot::Death) {
        let change = gen_.below(n);
        let copy_from = (change + 1 + gen_.below(n.max(2) - 1)) % n;
        Targets::Ordered { change: change as u8, copy_from: copy_from as u8 }
    } else {
        let extra = gen_.chance(0.02) as usize; // 偶尔多选一张，确认两边都不允许
        let size = min + gen_.below(max - min + 1 + extra);
        Targets::Set(select(gen_, &s.hand, size))
    }
}
fn propose(gen_: &mut Gen, s: &State) -> Action {
    let phase = if gen_.chance(0.01) { [Phase::BlindSelect, Phase::Hand, Phase::Shop][gen_.below(3)] } else { s.phase };
    let table = weights(phase);
    let mut n = gen_.below(table.iter().map(|(_, w)| w).sum());
    let kind = table.iter().find(|(_, w)| { let hit = n < *w; n = n.wrapping_sub(*w); hit }).unwrap().0;
    // 没有东西时给 0，偶尔超出范围
    let mut index = |len: usize| {
        let extra = gen_.chance(0.02) as usize;
        gen_.below((len + extra).max(1)) as u8
    };
    match kind {
        Kind::PlayBlind => Action::PlayBlind,
        Kind::SkipBlind => Action::SkipBlind,
        Kind::RerollBoss => Action::RerollBoss,
        Kind::BuyCard => Action::BuyCard(index(s.shop.len())),
        Kind::BuyAndUse => Action::BuyAndUse(index(s.shop.len())),
        Kind::BuyVoucher => Action::BuyVoucher(index(s.shop_vouchers.len())),
        Kind::OpenPack => Action::OpenPack(index(s.shop_packs.len())),
        Kind::Reroll => Action::Reroll,
        Kind::LeaveShop => Action::LeaveShop,
        Kind::SkipPack => Action::SkipPack,
        Kind::Sell => Action::SellConsumable(index(s.consumables.len())),
        Kind::Play | Kind::Discard => {
            let size = if gen_.chance(0.5) { 5 } else { 1 + gen_.below(5) };
            let mut set = select(gen_, &s.hand, size);
            // 有时挑几组里牌型最大的，不然几乎见不到顺子
            if gen_.chance(0.3) {
                let kind = |set: CardSet| poker_hand(&positions(set).map(|i| s.hand[i]).collect::<Vec<_>>()).0 as u8;
                set = (0..40).map(|_| select(gen_, &s.hand, 5)).filter(|&s| s != 0).min_by_key(|&s| kind(s)).unwrap_or(set);
            }
            if matches!(kind, Kind::Play) { Action::Play(set) } else { Action::Discard(set) }
        }
        Kind::Pick => {
            let index = index(s.pack.len());
            let targets = match s.pack.get(index as usize) {
                Some(Item::Consumable(c)) => targets(gen_, s, *c),
                _ => Targets::None,
            };
            Action::PickFromPack { index, targets }
        }
        Kind::Use => {
            let slot = index(s.consumables.len());
            let targets = s.consumables.get(slot as usize).map_or(Targets::None, |c| targets(gen_, s, *c));
            Action::UseConsumable { slot, targets }
        }
    }
}

/// 选一个合法动作。途中被模拟器判为非法的候选，抽一部分放进 `rejected`，由原版确认也非法
pub fn choose(gen_: &mut Gen, s: &State, rejected: &mut Vec<Action>) -> Action {
    for _ in 0..40 {
        let a = propose(gen_, s);
        if s.check(a).is_ok() {
            return a;
        }
        if gen_.chance(0.04) {
            rejected.push(a);
        }
    }
    gen_.one(&s.legal_actions())
}

/// 发给原版驱动的命令。位置从 1 起
pub fn command(s: &State, a: Action) -> Value {
    let bits = |set: CardSet| positions(set).map(|i| i + 1).collect::<Vec<_>>();
    let aim = |t: Targets| match t {
        Targets::None => vec![],
        Targets::Set(set) => bits(set),
        Targets::Ordered { change, copy_from } => vec![change as usize + 1, copy_from as usize + 1],
    };
    let (name, rest) = match a {
        Action::PlayBlind => ("play_blind", json!({})),
        Action::SkipBlind => ("skip_blind", json!({})),
        Action::RerollBoss => ("reroll_boss", json!({})),
        Action::Play(set) => {
            let inside = set >> s.hand.len().min(63) == 0;
            let order = if inside { s.play_positions(set).iter().map(|i| i + 1).collect() } else { bits(set) };
            ("play", json!({ "cards": order }))
        }
        Action::Discard(set) => ("discard", json!({ "cards": bits(set) })),
        Action::BuyCard(i) => ("buy_card", json!({ "index": i + 1 })),
        Action::BuyAndUse(i) => ("buy_and_use", json!({ "index": i + 1 })),
        Action::BuyVoucher(i) => ("buy_voucher", json!({ "index": i + 1 })),
        Action::OpenPack(i) => ("open_pack", json!({ "index": i + 1 })),
        Action::Reroll => ("reroll", json!({})),
        Action::LeaveShop => ("leave_shop", json!({})),
        Action::PickFromPack { index, targets } => ("pick", json!({ "index": index + 1, "targets": aim(targets) })),
        Action::SkipPack => ("skip_pack", json!({})),
        Action::UseConsumable { slot, targets } => ("use", json!({ "index": slot + 1, "targets": aim(targets) })),
        Action::SellConsumable(i) => ("sell", json!({ "index": i + 1 })),
    };
    let mut out = rest;
    out["cmd"] = "step".into();
    out["action"] = name.into();
    out
}

// ---------------------------------------------------------------- 改造局面

fn describe(c: &Card) -> Value {
    json!({"card": front(c), "center": center(c), "edition": edition(c),
        "seal": c.seal.map(|s| s.key()), "played_this_ante": c.played_this_ante})
}
fn deck(gen_: &mut Gen, size: usize) -> Vec<Card> {
    let all: Vec<u8> = (2..=14).collect();
    // 有时只用少数点数或花色，这样能碰到五条、同花葫芦等牌型
    let (mut ranks, mut suits) = (all.clone(), Suit::ALL.to_vec());
    if gen_.chance(0.1) {
        let low = 2 + gen_.below(9) as u8; // 五个相连的点数，容易出顺子和同花顺
        ranks = (low..low + 5).collect();
        suits = vec![gen_.one(&Suit::ALL)];
    } else if gen_.chance(0.35) {
        ranks = (0..1 + gen_.below(3)).map(|_| gen_.one(&all)).collect();
    }
    if suits.len() > 1 && gen_.chance(0.35) {
        suits = (0..1 + gen_.below(2)).map(|_| gen_.one(&Suit::ALL)).collect();
    }
    let decorated = gen_.chance(0.4); // 强化、版本、蜡封三样齐全的牌组
    let mut cards: Vec<Card> = (0..size).map(|i| gen_.card(i as u32, &ranks, &suits)).collect();
    if decorated {
        for c in &mut cards {
            c.enhancement = gen_.chance(0.9).then(|| gen_.one(&Enhancement::ALL));
            c.edition = gen_.chance(0.8).then(|| gen_.one(&Edition::ALL));
            c.seal = gen_.chance(0.85).then(|| gen_.one(&Seal::ALL));
        }
    }
    cards
}
fn consumables(gen_: &mut Gen, count: usize) -> Vec<&'static str> {
    let banned = |c: &Consumable| match *c {
        Consumable::Tarot(t) => TAROT_BANNED[t as usize],
        Consumable::Planet(_) => false,
        // Black Hole 在本挑战里不会出现（MECHANICS 第 1 条）
        Consumable::Spectral(s) => SPECTRAL_BANNED[s as usize] || s == Spectral::BlackHole,
    };
    let all: Vec<_> = Consumable::all().filter(|c| !banned(c)).collect();
    (0..count).map(|_| gen_.one(&all).key()).collect()
}
fn vouchers(gen_: &mut Gen, already: u32, on_sale: u32) -> Vec<&'static str> {
    let mut have = already;
    let chance = [0.0, 0.1, 0.3, 0.6][gen_.below(4)];
    let mut out = vec![];
    for v in Voucher::ALL {
        let i = v as usize;
        let ready = VOUCHER_REQUIRES[i].is_none_or(|r| have >> r as u32 & 1 == 1);
        if ready && (have | on_sale) >> i & 1 == 0 && !VOUCHER_BANNED[i] && gen_.chance(chance) {
            have |= 1 << i;
            out.push(v.key());
        }
    }
    out
}
fn tags(gen_: &mut Gen, count: usize) -> Vec<&'static str> {
    use TagKind::*;
    // 这些只能在跳盲时拿到并当场用掉，不会留到商店里。Orbital 的牌型也由跳盲决定
    let skip_only = [Orbital, Boss, Standard, Charm, Meteor, Ethereal];
    let all: Vec<_> =
        TagKind::ALL.into_iter().filter(|t| !TAG_BANNED[*t as usize] && !skip_only.contains(t)).map(|t| t.key()).collect();
    (0..count).map(|_| gen_.one(&all)).collect()
}
/// 送塔罗包、幻灵包的标签
fn pack_tag(gen_: &mut Gen) -> &'static str {
    gen_.one(&[TagKind::Charm, TagKind::Ethereal]).key()
}
/// 开包练习：下一批跳盲标签都送卡包，幻灵包平时最少见，多给一些
pub fn pack_tags(gen_: &mut Gen) -> Value {
    use TagKind::*;
    let tags = [(); 2].map(|_| gen_.one(&[Ethereal, Ethereal, Ethereal, Ethereal, Charm, Meteor, Standard]).key());
    json!({"cmd": "set_state", "state": {"skip_tags": tags}})
}
fn boss(gen_: &mut Gen) -> &'static str {
    // 前三个要和优惠券搭配，The Ox 平时出现得太晚
    let wanted = [Blind::TheNeedle, Blind::TheWater, Blind::TheManacle, Blind::TheOx];
    if gen_.chance(0.3) {
        return gen_.one(&wanted).key();
    }
    gen_.one(&BOSSES_BY_KEY.into_iter().filter(|&b| !BLIND_BANNED[b as usize]).collect::<Vec<_>>()).key()
}

pub const SCALES: [f64; 6] = [1.0, 0.1, 0.01, 0.001, 1e-4, 1e-6];

/// 边界场景，每个跑 100 个种子
pub const SCENARIOS: usize = 13;
/// 在第一个商店里改造局面。`scenario` 小于 SCENARIOS 时按边界场景摆，其余完全随机
pub fn setup(gen_: &mut Gen, s: &State, scenario: usize) -> Value {
    let mut out = Map::new();
    let mut set = |k: &str, v: Value| out.insert(k.into(), v);
    let size = if gen_.chance(0.1) { gen_.below(10) } else { gen_.below(51) };
    let mut cards = deck(gen_, size);
    let mut extra: Vec<&str> = vec![];
    set("dollars", (gen_.below(60) as i64 * gen_.one(&[1, 1, 10]) - 5).into());
    set("boss", boss(gen_).into());
    set("score_scale", gen_.one(&SCALES).into());
    if gen_.chance(0.4) {
        set("ante", (gen_.below(9) as i64).into());
    }
    if gen_.chance(0.25) {
        set("hand_limit", (1 + gen_.below(12)).into());
    }
    let count = gen_.below(3);
    set("consumables", consumables(gen_, count).into());
    let count = gen_.below(4);
    set("tags", tags(gen_, count).into());
    if gen_.chance(0.4) {
        let mut hands = json!({});
        for _ in 0..3 {
            hands[gen_.one(&HandKind::ALL).key()] = gen_.below(6).into();
        }
        set("played", hands);
    }
    match scenario {
        0 | 11 => {
            cards.clear();
            set("dollars", 60.into());
            set("skip_tags", json!([pack_tag(gen_), pack_tag(gen_)]));
        }
        1 => cards.truncate(1 + gen_.below(7)),
        // 一回合内把牌抽光：分数够、不够
        2 | 3 => {
            cards.truncate(4 + gen_.below(12));
            set("score_scale", if scenario == 2 { 0.03 } else { 1e6 }.into());
        }
        4 => {
            set("boss", Blind::TheNeedle.key().into());
            extra.push(Voucher::Hieroglyph.key());
        }
        5 => {
            set("boss", Blind::TheWater.key().into());
            extra.push(Voucher::Petroglyph.key());
        }
        6 => {
            set("boss", Blind::TheManacle.key().into());
            set("hand_limit", (1 + gen_.below(2)).into());
            extra.push(Voucher::PaintBrush.key());
        }
        7 => {
            set("dollars", 300.into());
        }
        8 => {
            set("score_scale", 1e-6.into());
            set("consumables", consumables(gen_, 2).into());
            for c in &mut cards {
                c.seal = Some(if gen_.chance(0.5) { Seal::Blue } else { Seal::Purple });
            }
        }
        // Tooth 把钱扣成负数：要多出几手才够分
        9 | 12 => {
            set("boss", Blind::TheTooth.key().into());
            set("dollars", (-(gen_.below(25) as i64)).into());
            set("score_scale", 0.1.into());
        }
        // Serpent 抽到见底：分数总不够，只能一直出牌弃牌
        10 => {
            set("boss", Blind::TheSerpent.key().into());
            set("score_scale", 100.0.into());
            cards.truncate(10 + gen_.below(12));
        }
        _ => {}
    }
    // 正摆在商店里的不能送，否则会买到第二张
    let on_sale = s.shop_vouchers.iter().chain(&s.voucher).fold(0, |bits, &v| bits | 1u32 << v as u32);
    let mut list = vouchers(gen_, s.vouchers, on_sale);
    for v in extra {
        let taken = Voucher::ALL.into_iter().any(|x| x.key() == v && (s.vouchers | on_sale) >> x as u32 & 1 == 1);
        if !list.contains(&v) && !taken {
            list.push(v);
        }
    }
    set("vouchers", list.into());
    set("deck", cards.iter().map(describe).collect());
    json!({"cmd": "set_state", "state": out})
}

/// 对局途中的小改动：换消耗牌，有时顺便给钱或给标签
pub fn nudge(gen_: &mut Gen, s: &State) -> Value {
    let mut state = json!({});
    let count = 1 + gen_.below(s.consumable_slots.max(1));
    state["consumables"] = consumables(gen_, count).into();
    if gen_.chance(0.3) {
        // The Fool 要有东西可以复制
        let all: Vec<_> = Consumable::all().filter(|c| !matches!(c, Consumable::Spectral(_))).collect();
        state["last_tarot_planet"] = loop {
            let c = gen_.one(&all);
            if !matches!(c, Consumable::Tarot(t) if TAROT_BANNED[t as usize]) {
                break c.key().into();
            }
        };
    }
    if s.phase == Phase::Shop && gen_.chance(0.6) {
        state["dollars"] = (gen_.below(100) + 10).into();
    }
    if s.phase == Phase::Shop && gen_.chance(0.3) {
        state["tags"] = tags(gen_, 1).into();
    }
    json!({"cmd": "set_state", "state": state})
}
