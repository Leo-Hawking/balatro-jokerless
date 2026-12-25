//! 把原版导出的状态读成模拟器的 `State`，再逐个字段比较。

use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::game::{Phase, Slot, State};
use balatro_engine::item::{Consumable, Item, Offer, Tag, sell_price};
use balatro_engine::rng::Streams;
use balatro_engine::rules::*;
use balatro_engine::score::BlindState;
use serde_json::Value;
use std::collections::BTreeMap;

/// 模拟器不做的随机流：只影响小丑
const IGNORED_STREAMS: [&str; 4] = ["idol", "mail", "anc", "cas"];

macro_rules! by_key {
    ($kind:ty, $v:expr) => {{
        let v: &Value = $v;
        let found = v.as_str().and_then(|k| <$kind>::ALL.into_iter().find(|x| x.key() == k));
        found.unwrap_or_else(|| panic!("不认识的 {}：{v}", stringify!($kind)))
    }};
}
fn maybe<T>(v: &Value, f: impl FnOnce(&Value) -> T) -> Option<T> {
    (!v.is_null()).then(|| f(v))
}
fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], |a| a)
}
fn int(v: &Value) -> i64 {
    v.as_f64().unwrap_or_else(|| panic!("应为数字：{v}")) as i64
}
fn flag(v: &Value) -> bool {
    v.as_bool().unwrap_or(false)
}

fn consumable(v: &Value) -> Consumable {
    let key = v.as_str().unwrap();
    Consumable::all().find(|c| c.key() == key).unwrap_or_else(|| panic!("不认识的消耗牌 {key}"))
}
fn card(v: &Value) -> Card {
    let (suit, rank) = v["card"].as_str().unwrap().split_once('_').unwrap();
    let suit = match suit {
        "S" => Suit::Spades,
        "H" => Suit::Hearts,
        "C" => Suit::Clubs,
        _ => Suit::Diamonds,
    };
    let rank = match rank {
        "T" => 10,
        "J" => 11,
        "Q" => 12,
        "K" => 13,
        "A" => 14,
        n => n.parse().unwrap(),
    };
    let mut c = Card::new(int(&v["id"]) as u32, suit, rank);
    c.enhancement = Enhancement::ALL.into_iter().find(|e| v["center"] == e.key());
    assert!(c.enhancement.is_some() || v["center"] == "c_base", "不认识的强化 {}", v["center"]);
    c.edition = maybe(&v["edition"], |e| match e.as_str().unwrap() {
        "foil" => Edition::Foil,
        "holo" => Edition::Holo,
        "polychrome" => Edition::Polychrome,
        other => panic!("不认识的版本 {other}"),
    });
    c.seal = maybe(&v["seal"], |s| by_key!(Seal, s));
    c.debuffed = flag(&v["debuff"]);
    c.played_this_ante = flag(&v["played_this_ante"]);
    c.forced = flag(&v["forced"]);
    let origin = v["origin"].as_f64().unwrap();
    c.origin = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds]
        .into_iter()
        .find(|&s| (SORT_ORIGIN[s as usize] - origin).abs() < 1e-9)
        .unwrap();
    c
}
fn item(v: &Value) -> Item {
    if v["card"].is_null() { Item::Consumable(consumable(&v["center"])) } else { Item::Card(card(v)) }
}

/// 从原版状态得到模拟器状态。`score_scale` 不在导出的状态里
pub fn import(v: &Value, score_scale: f64) -> State {
    let mut s = State::new(&mut Streams::new("x"));
    let (blind, rates) = (&v["blind"], &v["rates"]);
    s.phase = match v["phase"].as_str().unwrap() {
        "blind_select" => Phase::BlindSelect,
        "hand" => Phase::Hand,
        "shop" => Phase::Shop,
        "tarot_pack" => Phase::Pack(BoosterKind::Arcana),
        "planet_pack" => Phase::Pack(BoosterKind::Celestial),
        "spectral_pack" => Phase::Pack(BoosterKind::Spectral),
        "standard_pack" => Phase::Pack(BoosterKind::Standard),
        "won" => Phase::Won,
        "lost" => Phase::Lost,
        other => panic!("不认识的阶段 {other}"),
    };
    s.ante = int(&v["ante"]) as i32;
    s.round = int(&v["round"]) as u32;
    s.dollars = int(&v["dollars"]);
    s.chips = v["chips"].as_f64().unwrap();
    s.score_scale = score_scale;

    let done = |k: &str| blind["states"][k] == "Defeated" || blind["states"][k] == "Skipped";
    s.next_blind = if !done("Small") {
        Slot::Small
    } else if !done("Big") {
        Slot::Big
    } else {
        Slot::Boss
    };
    s.boss = by_key!(Blind, &blind["choices"]["Boss"]);
    s.boss_rerolled = flag(&blind["boss_rerolled"]);
    s.skip_tags = ["Small", "Big"].map(|k| by_key!(TagKind, &blind["tags"][k]));
    if s.phase == Phase::Hand {
        s.target = blind["chips"].as_f64().unwrap();
        let name = blind["name"].as_str().unwrap();
        let mut b = BlindState::new(Blind::ALL.into_iter().find(|b| camel(name) == format!("{b:?}")).unwrap());
        for h in HandKind::ALL {
            b.eye_used |= (flag(&blind["hands"][h.key()]) as u16) << h as u16;
        }
        // 原版换盲注时不清 only_hand，只有 The Mouth 会用到
        if b.blind == Blind::TheMouth {
            b.mouth_hand = blind["only_hand"].as_str().map(|_| by_key!(HandKind, &blind["only_hand"]));
        }
        s.blind = Some(b);
        assert!(!flag(&blind["disabled"]), "盲注不应失效");
    }
    for b in Blind::ALL {
        s.bosses_used[b as usize] = v["bosses_used"][b.key()].as_f64().unwrap_or(0.0) as u8;
    }
    s.orbital = v["orbital"].as_object().map_or(vec![], |all| {
        let hands = |x: &Value| ["Small", "Big", "Boss"].map(|k| by_key!(HandKind, &x[k]));
        all.iter().map(|(ante, x)| (ante.parse().unwrap(), hands(x))).collect()
    });

    s.hands_left = int(&v["hands_left"]) as i32;
    s.discards_left = int(&v["discards_left"]) as i32;
    s.hands_played = int(&v["hands_played"]) as u32;
    s.discards_used = int(&v["discards_used"]) as u32;
    s.round_hands = int(&v["round_hands"]) as i32;
    s.round_discards = int(&v["round_discards"]) as i32;
    s.hand_size = int(&v["hand_size"]) as i32;
    s.extra_hand_size = v["extra_hand_size"].as_f64().unwrap_or(0.0) as i32;

    let cards = |k: &str| -> Vec<Card> { list(&v[k]).iter().map(card).collect() };
    (s.deck, s.hand, s.discard) = (cards("deck"), cards("hand"), cards("discard"));
    for (c, theirs) in s.hand.iter_mut().zip(list(&v["hand"])) {
        c.face_down = theirs["facing"] == "back";
    }

    for h in HandKind::ALL {
        let (row, i) = (&v["hands"][h.key()], h as usize);
        s.levels.0[i] = int(&row["level"]) as u32;
        s.times_played[i] = int(&row["played"]) as u32;
        s.visible[i] = flag(&row["visible"]);
    }
    s.most_played = by_key!(HandKind, &v["most_played"]);
    s.last_hand = HandKind::ALL.into_iter().find(|h| v["last_hand"] == h.key());
    s.total_hands_played = int(&v["total_hands_played"]) as u32;
    s.unused_discards = v["unused_discards"].as_f64().unwrap_or(0.0) as u32;
    s.skips = v["skips"].as_f64().unwrap_or(0.0) as u32;

    s.consumables = list(&v["consumables"]).iter().map(|c| consumable(&c["center"])).collect();
    s.consumable_slots = int(&v["consumable_limit"]) as usize;
    s.in_play = list(&v["in_play"]).iter().fold(0, |bits, k| bits | 1 << consumable(k).index());
    s.last_used = maybe(&v["last_tarot_planet"], consumable);
    s.vouchers = list(&v["vouchers"]).iter().fold(0, |bits, k| bits | 1 << by_key!(Voucher, k) as u32);
    s.voucher = maybe(&v["voucher"], |k| by_key!(Voucher, k));
    let tag = |t: &Value| Tag { kind: by_key!(TagKind, &t["key"]), hand: maybe(&t["hand"], |h| by_key!(HandKind, h)) };
    s.tags = list(&v["tags"]).iter().map(tag).collect();

    let free = |x: &Value| flag(&x["couponed"]);
    s.shop = list(&v["shop"]).iter().map(|x| Offer { item: item(x), free: free(x) }).collect();
    s.shop_vouchers = list(&v["shop_vouchers"]).iter().map(|x| by_key!(Voucher, &x["center"])).collect();
    s.shop_packs =
        list(&v["shop_packs"]).iter().map(|x| Offer { item: by_key!(Booster, &x["center"]), free: free(x) }).collect();
    s.shop_slots = int(&rates["shop"]) as usize;
    s.reroll_cost = int(&v["reroll_cost"]);
    s.reroll_base = int(&v["reroll_base"]);
    s.reroll_increase = v["reroll_increase"].as_f64().unwrap_or(0.0) as i64;
    s.reroll_override = maybe(&v["reroll_override"], int);
    if matches!(s.phase, Phase::Pack(_)) {
        s.pack = list(&v["pack"]).iter().map(item).collect();
        s.pack_choices = int(&v["pack_choices"]) as usize;
        s.pack_from_tag = v["pack_from"] == "blind_select";
    }
    s.tarot_rate = rates["tarot"].as_f64().unwrap();
    s.planet_rate = rates["planet"].as_f64().unwrap();
    s.card_rate = rates["playing"].as_f64().unwrap();
    s.edition_rate = rates["edition"].as_f64().unwrap();
    s.discount = rates["discount"].as_f64().unwrap();
    s.interest_cap = int(&rates["interest_cap"]);
    s.next_id = game_cards(&s).map(|c| c.id).max().unwrap_or(0) + 1;
    s
}
fn camel(name: &str) -> String {
    name.split([' ', '-']).map(|w| w[..1].to_uppercase() + &w[1..]).collect::<String>().replace('\'', "")
}
/// 全部游戏牌，包括商店和卡包里的
fn game_cards(s: &State) -> impl Iterator<Item = &Card> {
    let items = s.shop.iter().map(|o| &o.item).chain(&s.pack);
    s.all_cards().chain(items.filter_map(|i| match i {
        Item::Card(c) => Some(c),
        _ => None,
    }))
}

type Fields = BTreeMap<String, String>;

/// 需要相等的全部字段。牌的创建序号换成名次，因为原版给所有卡片统一编号
fn fields(s: &State) -> Fields {
    let mut ids: Vec<u32> = game_cards(s).map(|c| c.id).collect();
    ids.sort();
    let show = |c: &Card| {
        let mark = |on: bool, name: &'static str| if on { name } else { "" };
        format!(
            "#{} {:?}-{} {:?} {:?} {:?} 原花色{:?}{}{}{}{}",
            ids.binary_search(&c.id).unwrap(),
            c.suit,
            c.rank,
            c.enhancement,
            c.edition,
            c.seal,
            c.origin,
            mark(c.debuffed, " 失效"),
            mark(c.played_this_ante, " 打出过"),
            mark(c.forced, " 强制"),
            mark(c.face_down, " 背面"),
        )
    };
    let mut out = Fields::new();
    macro_rules! put {
        ($($f:ident),*) => {$( out.insert(stringify!($f).into(), format!("{:?}", s.$f)); )*};
    }
    put!(phase, dollars, chips, round);
    if s.phase.is_over() {
        return out;
    }
    put!(ante, next_blind, boss, boss_rerolled, skip_tags, blind, bosses_used, hands_left, discards_left);
    put!(round_hands, round_discards, hand_size, extra_hand_size, levels, times_played, visible, most_played);
    put!(last_hand, total_hands_played, unused_discards, skips, consumables, consumable_slots, in_play, last_used);
    put!(vouchers, voucher, tags, shop_vouchers, shop_packs, shop_slots, reroll_cost, reroll_base, reroll_increase);
    put!(reroll_override, pack_choices, pack_from_tag, tarot_rate, planet_rate, card_rate, edition_rate, discount);
    put!(interest_cap);
    let mut orbital = s.orbital.clone();
    orbital.sort_by_key(|(ante, _)| *ante);
    out.insert("orbital".into(), format!("{orbital:?}"));
    if s.phase == Phase::Hand {
        put!(target, hands_played, discards_used);
    } else {
        out.remove("blind");
    }
    if !matches!(s.phase, Phase::Pack(_)) {
        out.remove("pack_from_tag");
    }
    // 原版在消耗牌增减时会给所有牌重算失效，The Pillar 的弃牌堆因此可能变成失效。
    // 弃牌堆里的失效没有任何作用，回合结束就清掉，见 docs/DIVERGENCES.md
    let mut discard = s.discard.clone();
    if s.blind.is_some_and(|b| b.blind == Blind::ThePillar) {
        discard.iter_mut().for_each(|c| c.debuffed = false);
    }
    for (area, cards) in [("deck", &s.deck), ("hand", &s.hand), ("discard", &discard)] {
        out.insert(format!("{area} 张数"), cards.len().to_string());
        out.extend(cards.iter().enumerate().map(|(i, c)| (format!("{area}[{i}]"), show(c))));
    }
    let item = |i: &Item| match i {
        Item::Card(c) => show(c),
        Item::Consumable(c) => c.key().into(),
    };
    out.extend(s.shop.iter().enumerate().map(|(i, o)| (format!("shop[{i}]"), format!("{} {}", item(&o.item), o.free))));
    out.extend(s.pack.iter().enumerate().map(|(i, c)| (format!("pack[{i}]"), item(c))));
    out
}

/// 价格由模拟器现算，和原版标出来的比
fn prices(s: &State) -> [Vec<i64>; 4] {
    [
        s.shop.iter().map(|o| s.item_cost(o)).collect(),
        s.shop_vouchers.iter().map(|&v| s.voucher_cost(v)).collect(),
        s.shop_packs.iter().map(|o| s.pack_cost(o)).collect(),
        s.consumables.iter().map(|&c| sell_price(c, s.discount)).collect(),
    ]
}

fn stream_ignored(key: &str) -> bool {
    let name = key.trim_end_matches(|c: char| c.is_ascii_digit() || c == '-');
    ["seed", "hashed_seed"].contains(&key) || IGNORED_STREAMS.contains(&name)
}
fn their_streams(v: &Value) -> impl Iterator<Item = (&str, f64)> {
    let all = v["streams"].as_object().unwrap().iter();
    all.filter(|(k, _)| !stream_ignored(k)).map(|(k, x)| (k.as_str(), x.as_f64().unwrap()))
}
/// 从原版状态得到各条随机流
pub fn import_streams(seed: &str, v: &Value) -> Streams {
    let mut out = Streams::new(seed);
    their_streams(v).for_each(|(k, x)| out.set(k, x));
    out
}

/// 一条流从 `from` 走几步到 `to`；`None` 表示还没用过
fn steps_between(seed: &str, key: &str, from: Option<f64>, to: Option<f64>) -> Option<usize> {
    let mut s = Streams::new(seed);
    if let Some(x) = from {
        s.set(key, x);
    }
    (1..=20).find(|_| {
        s.seed(key);
        s.state(key) == to
    })
}

/// 逐项比较，返回不同的地方。全部相同时为空
pub fn compare(ours: &State, streams: &Streams, theirs: &Value) -> Vec<String> {
    let mut out = vec![];
    let mut diff = |a: Fields, b: Fields| {
        let mut keys: Vec<_> = a.keys().chain(b.keys()).collect();
        keys.sort();
        keys.dedup();
        for k in keys.into_iter().filter(|k| a.get(*k) != b.get(*k)) {
            let show = |x: Option<&String>| x.map_or("（没有）", |x| x).to_string();
            out.push(format!("{k}：模拟器 {}，原版 {}", show(a.get(k)), show(b.get(k))));
        }
    };
    diff(fields(ours), fields(&import(theirs, ours.score_scale)));
    if !ours.phase.is_over() {
        let raw = |k: &str, f: &str| list(&theirs[k]).iter().map(|x| int(&x[f])).collect::<Vec<_>>();
        let raw_prices =
            [raw("shop", "cost"), raw("shop_vouchers", "cost"), raw("shop_packs", "cost"), raw("consumables", "sell_cost")];
        let named = |p: [Vec<i64>; 4]| {
            let names = ["单卡价格", "优惠券价格", "卡包价格", "卖价"];
            names.iter().zip(p).map(|(n, p)| (n.to_string(), format!("{p:?}"))).collect()
        };
        diff(named(prices(ours)), named(raw_prices));
    }
    let (a, b): (BTreeMap<_, _>, BTreeMap<_, _>) = (streams.states().collect(), their_streams(theirs).collect());
    let mut keys: Vec<_> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    for k in keys.into_iter().filter(|k| a.get(*k) != b.get(*k)) {
        let (ours, theirs) = (a.get(k).copied(), b.get(k).copied());
        let seed = streams.seed_text();
        let how = match (steps_between(seed, k, ours, theirs), steps_between(seed, k, theirs, ours)) {
            (Some(n), _) => format!("模拟器少走 {n} 次"),
            (_, Some(n)) => format!("模拟器多走 {n} 次"),
            _ => format!("模拟器 {ours:?}，原版 {theirs:?}"),
        };
        out.push(format!("随机流 {k}：{how}"));
    }
    out
}
