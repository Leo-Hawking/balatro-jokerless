//! Reads a state exported by the original as a simulator `State` and compares them field by field.

use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::game::{Phase, Slot, State};
use balatro_engine::item::{Consumable, Item, Offer, Tag, sell_price};
use balatro_engine::rng::Streams;
use balatro_engine::rules::*;
use balatro_engine::score::BlindState;
use serde_json::Value;
use std::collections::BTreeMap;

/// Random streams the simulator leaves out: they only affect Jokers
const IGNORED_STREAMS: [&str; 4] = ["idol", "mail", "anc", "cas"];

macro_rules! by_key {
    ($kind:ty, $v:expr) => {{
        let v: &Value = $v;
        let found = v.as_str().and_then(|k| <$kind>::ALL.into_iter().find(|x| x.key() == k));
        found.unwrap_or_else(|| panic!("unknown {}: {v}", stringify!($kind)))
    }};
}
fn maybe<T>(v: &Value, f: impl FnOnce(&Value) -> T) -> Option<T> {
    (!v.is_null()).then(|| f(v))
}
fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], |a| a)
}
fn int(v: &Value) -> i64 {
    v.as_f64().unwrap_or_else(|| panic!("should be a number: {v}")) as i64
}
fn flag(v: &Value) -> bool {
    v.as_bool().unwrap_or(false)
}

fn consumable(v: &Value) -> Consumable {
    let key = v.as_str().unwrap();
    Consumable::all().find(|c| c.key() == key).unwrap_or_else(|| panic!("unknown consumable {key}"))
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
    assert!(c.enhancement.is_some() || v["center"] == "c_base", "unknown enhancement {}", v["center"]);
    c.edition = maybe(&v["edition"], |e| match e.as_str().unwrap() {
        "foil" => Edition::Foil,
        "holo" => Edition::Holo,
        "polychrome" => Edition::Polychrome,
        other => panic!("unknown edition {other}"),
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

/// Simulator state from an original state. `score_scale` is not part of the exported state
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
        other => panic!("unknown phase {other}"),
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
        // the original does not clear only_hand when the blind changes; only The Mouth uses it
        if b.blind == Blind::TheMouth {
            b.mouth_hand = blind["only_hand"].as_str().map(|_| by_key!(HandKind, &blind["only_hand"]));
        }
        s.blind = Some(b);
        assert!(!flag(&blind["disabled"]), "the blind should not be disabled");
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
/// All playing cards, including those in the shop and in packs
fn game_cards(s: &State) -> impl Iterator<Item = &Card> {
    let items = s.shop.iter().map(|o| &o.item).chain(&s.pack);
    s.all_cards().chain(items.filter_map(|i| match i {
        Item::Card(c) => Some(c),
        _ => None,
    }))
}

type Fields = BTreeMap<String, String>;

/// All fields that must be equal. Creation numbers are replaced by their rank order, because the original numbers all cards together
fn fields(s: &State) -> Fields {
    let mut ids: Vec<u32> = game_cards(s).map(|c| c.id).collect();
    ids.sort();
    let show = |c: &Card| {
        let mark = |on: bool, name: &'static str| if on { name } else { "" };
        format!(
            "#{} {:?}-{} {:?} {:?} {:?} origin {:?}{}{}{}{}",
            ids.binary_search(&c.id).unwrap(),
            c.suit,
            c.rank,
            c.enhancement,
            c.edition,
            c.seal,
            c.origin,
            mark(c.debuffed, " debuffed"),
            mark(c.played_this_ante, " played"),
            mark(c.forced, " forced"),
            mark(c.face_down, " face down"),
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
    // When consumables are added or removed, the original decides again for every card whether it is debuffed, so with The Pillar cards in the discard pile can become debuffed.
    // That has no effect in the discard pile and is cleared at the end of the round, see docs/DIVERGENCES.md
    let mut discard = s.discard.clone();
    if s.blind.is_some_and(|b| b.blind == Blind::ThePillar) {
        discard.iter_mut().for_each(|c| c.debuffed = false);
    }
    for (area, cards) in [("deck", &s.deck), ("hand", &s.hand), ("discard", &discard)] {
        out.insert(format!("{area} size"), cards.len().to_string());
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

/// Prices worked out by the simulator, to compare with the ones shown by the original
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
/// Reads the random streams from an original state
pub fn import_streams(seed: &str, v: &Value) -> Streams {
    let mut out = Streams::new(seed);
    their_streams(v).for_each(|(k, x)| out.set(k, x));
    out
}

/// How many steps lead a stream from `from` to `to`; `None` means it has not been used yet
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

/// Compares item by item and returns the differences; empty if everything is the same
pub fn compare(ours: &State, streams: &Streams, theirs: &Value) -> Vec<String> {
    let mut out = vec![];
    let mut diff = |a: Fields, b: Fields| {
        let mut keys: Vec<_> = a.keys().chain(b.keys()).collect();
        keys.sort();
        keys.dedup();
        for k in keys.into_iter().filter(|k| a.get(*k) != b.get(*k)) {
            let show = |x: Option<&String>| x.map_or("(none)", |x| x).to_string();
            out.push(format!("{k}: simulator {}, original {}", show(a.get(k)), show(b.get(k))));
        }
    };
    diff(fields(ours), fields(&import(theirs, ours.score_scale)));
    if !ours.phase.is_over() {
        let raw = |k: &str, f: &str| list(&theirs[k]).iter().map(|x| int(&x[f])).collect::<Vec<_>>();
        let raw_prices =
            [raw("shop", "cost"), raw("shop_vouchers", "cost"), raw("shop_packs", "cost"), raw("consumables", "sell_cost")];
        let named = |p: [Vec<i64>; 4]| {
            let names = ["card prices", "voucher prices", "pack prices", "selling prices"];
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
            (Some(n), _) => format!("simulator {n} steps behind"),
            (_, Some(n)) => format!("simulator {n} steps ahead"),
            _ => format!("simulator {ours:?}, original {theirs:?}"),
        };
        out.push(format!("random stream {k}: {how}"));
    }
    out
}
