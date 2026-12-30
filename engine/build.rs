//! Turns tables/*.json (exported from the original) into Rust constants, so no rule value is copied by hand.

use serde_json::Value;
use std::{env, fmt::Write, fs, path::Path};

fn load(name: &str) -> Vec<Value> {
    match load_any(name) {
        Value::Array(rows) => rows,
        _ => panic!("{name} should be an array"),
    }
}
fn load_any(name: &str) -> Value {
    let path = format!("{}/../tables/{name}.json", env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-changed={path}");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}
fn text<'a>(row: &'a Value, field: &str) -> &'a str {
    row[field].as_str().unwrap()
}
/// A number field, or the default if it is missing
fn num(row: &Value, field: &str, default: f64) -> f64 {
    row[field].as_f64().unwrap_or(default)
}
/// "Two Pair", "polychrome" → "TwoPair", "Polychrome"
fn camel(name: &str) -> String {
    name.split([' ', '_'])
        .map(|w| w[..1].to_uppercase() + &w[1..])
        .collect::<String>()
        .replace('\'', "")
}
/// Generates an enum with ALL (in table order) and key() (the original name)
fn enumeration(out: &mut String, name: &str, doc: &str, items: &[(String, String)]) {
    let list: Vec<_> = items.iter().map(|(v, _)| format!("{name}::{v}")).collect();
    let variants: Vec<_> = items.iter().map(|(v, _)| v.as_str()).collect();
    let keys: Vec<_> = items.iter().map(|(_, k)| k.as_str()).collect();
    writeln!(
        out,
        "/// {doc}\n#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]\n#[repr(u8)]\npub enum {name} {{ {} }}\n\
         impl {name} {{\n    pub const ALL: [Self; {}] = [{}];\n    /// Name in the original\n    \
         pub const fn key(self) -> &'static str {{ {keys:?}[self as usize] }}\n}}",
        variants.join(", "),
        items.len(),
        list.join(", "),
    )
    .unwrap();
}
fn floats(rows: impl Iterator<Item = f64>) -> String {
    format!("{:?}", rows.collect::<Vec<_>>())
}

/// Generates an array constant
fn array(out: &mut String, name: &str, kind: &str, values: impl Iterator<Item = String>) {
    let list: Vec<_> = values.collect();
    writeln!(out, "pub const {name}: [{kind}; {}] = [{}];", list.len(), list.join(", ")).unwrap();
}
fn named(rows: &[Value], field: &str) -> Vec<(String, String)> {
    rows.iter().map(|r| (camel(text(r, field)), text(r, "key").into())).collect()
}

fn main() {
    let mut out = String::new();
    let challenge = load_any("challenge");
    let banned: Vec<&str> = challenge["banned_keys"].as_array().unwrap().iter().map(|k| k.as_str().unwrap()).collect();
    let is_banned = |r: &Value| banned.contains(&text(r, "key")).to_string();

    let hands = load("hands");
    let items: Vec<_> = hands.iter().map(|h| (camel(text(h, "key")), text(h, "key").into())).collect();
    enumeration(&mut out, "HandKind", "Hand types, best first", &items);
    for field in ["s_chips", "l_chips", "s_mult", "l_mult"] {
        let values = floats(hands.iter().map(|h| h[field].as_f64().unwrap()));
        writeln!(out, "pub const HAND_{}: [f64; {}] = {values};", field.to_uppercase(), hands.len()).unwrap();
    }

    let cards = load("cards");
    let mut chips = [0.0; 15];
    let (mut face, mut suit, mut origin) = ([0.0; 15], vec![], vec![]);
    for name in ["Spades", "Hearts", "Clubs", "Diamonds"] {
        let card = cards.iter().find(|c| c["suit"] == name).unwrap();
        suit.push(num(card, "sort_suit", 0.0));
        origin.push(num(card, "sort_origin", 0.0));
    }
    for card in &cards {
        face[card["rank"].as_u64().unwrap() as usize] = num(card, "sort_face", 0.0);
        chips[card["rank"].as_u64().unwrap() as usize] = card["chips"].as_f64().unwrap();
    }
    writeln!(out, "/// Indexed by rank, 2 to 14 (ace)\npub const RANK_CHIPS: [f64; 15] = {chips:?};").unwrap();

    writeln!(
        out,
        "/// Values for sorting the hand, see card.rs\npub const SORT_FACE: [f64; 15] = {face:?};\n\
         pub const SORT_SUIT: [f64; 4] = {suit:?};\npub const SORT_ORIGIN: [f64; 4] = {origin:?};"
    )
    .unwrap();
    array(
        &mut out,
        "CARDS_BY_KEY",
        "(crate::card::Suit, u8)",
        cards.iter().map(|c| format!("(crate::card::Suit::{}, {})", text(c, "suit"), c["rank"])),
    );
    let order = load("hand_pairs_order");
    array(
        &mut out,
        "HAND_PAIRS_ORDER",
        "HandKind",
        order.iter().map(|h| format!("HandKind::{}", camel(h.as_str().unwrap()))),
    );
    array(&mut out, "HAND_VISIBLE", "bool", hands.iter().map(|h| h["visible"].to_string()));

    let enhancements = load("enhancements");
    let items: Vec<_> = enhancements
        .iter()
        .map(|e| (camel(text(e, "key").strip_prefix("m_").unwrap()), text(e, "key").into()))
        .collect();
    enumeration(&mut out, "Enhancement", "Enhancements", &items);
    // default values as in card.lua:275
    for (name, field, default) in [
        ("BONUS", "bonus", 0.0),
        ("MULT", "mult", 0.0),
        ("X_MULT", "Xmult", 1.0),
        ("HELD_X_MULT", "h_x_mult", 0.0),
        ("DOLLARS", "p_dollars", 0.0),
        ("HELD_DOLLARS", "h_dollars", 0.0),
        ("EXTRA", "extra", 0.0),
    ] {
        let values = floats(enhancements.iter().map(|e| num(&e["config"], field, default)));
        writeln!(out, "pub const ENHANCEMENT_{name}: [f64; {}] = {values};", enhancements.len()).unwrap();
    }

    let editions = load("editions");
    let extra = |key: &str| {
        let row = editions.iter().find(|e| e["key"] == key).unwrap();
        row["config"]["extra"].as_f64().unwrap()
    };
    for (name, key) in [("FOIL_CHIPS", "e_foil"), ("HOLO_MULT", "e_holo"), ("POLYCHROME_X_MULT", "e_polychrome")] {
        writeln!(out, "pub const {name}: f64 = {:?};", extra(key)).unwrap();
    }

    let seals: Vec<_> = load("seals").iter().map(|s| (text(s, "key").into(), text(s, "key").into())).collect();
    enumeration(&mut out, "Seal", "Seals", &seals);

    let blinds = load("blinds");
    let items: Vec<_> = blinds.iter().map(|b| (camel(text(b, "name")), text(b, "key").into())).collect();
    enumeration(&mut out, "Blind", "Blinds", &items);
    let suits: Vec<_> = blinds
        .iter()
        .map(|b| b["debuff"]["suit"].as_str().map_or("None".into(), |s| format!("Some(crate::card::Suit::{s})")))
        .collect();
    writeln!(
        out,
        "/// Bosses that debuff a whole suit\npub const BLIND_SUIT: [Option<crate::card::Suit>; {}] = [{}];",
        blinds.len(),
        suits.join(", ")
    )
    .unwrap();
    let faces: Vec<_> = blinds.iter().map(|b| b["debuff"]["is_face"] == "face").collect();
    writeln!(out, "/// Bosses that debuff face cards\npub const BLIND_FACE: [bool; {}] = {faces:?};", blinds.len()).unwrap();
    let sizes: Vec<_> = blinds.iter().map(|b| b["debuff"]["h_size_ge"].as_u64().unwrap_or(0)).collect();
    writeln!(out, "/// Fewest cards that have to be played\npub const BLIND_MIN_CARDS: [usize; {}] = {sizes:?};", blinds.len()).unwrap();

    let planets = load("planets");
    let items: Vec<_> = planets.iter().map(|p| (camel(text(p, "name")), text(p, "key").into())).collect();
    enumeration(&mut out, "Planet", "Planet cards", &items);
    // The planet of each hand type: every row of planets.json names one hand type
    let targets: Vec<_> = planets
        .iter()
        .map(|p| format!("HandKind::{}", camel(text(&p["config"], "hand_type"))))
        .collect();
    writeln!(out, "pub const PLANET_HAND: [HandKind; {}] = [{}];", planets.len(), targets.join(", ")).unwrap();

    let vouchers = load("vouchers");
    let observatory = vouchers.iter().find(|v| v["key"] == "v_observatory").unwrap();
    writeln!(out, "pub const OBSERVATORY_X_MULT: f64 = {:?};", observatory["config"]["extra"].as_f64().unwrap()).unwrap();

    blind_tables(&mut out, &blinds, is_banned);

    let tarots = load("tarots");
    let spectrals = load("spectrals");
    enumeration(&mut out, "Tarot", "Tarot cards", &named(&tarots, "name"));
    enumeration(&mut out, "Spectral", "Spectral cards", &named(&spectrals, "name"));
    for (name, rows) in [("TAROT", &tarots), ("PLANET", &planets), ("SPECTRAL", &spectrals)] {
        let config = |r: &Value, field: &str| num(&r["config"], field, 0.0) as usize;
        array(&mut out, &format!("{name}_COST"), "f64", rows.iter().map(|r| format!("{:?}", num(r, "cost", 0.0))));
        array(&mut out, &format!("{name}_BANNED"), "bool", rows.iter().map(is_banned));
        // least and most cards to select; (0, 0) means no selection
        array(
            &mut out,
            &format!("{name}_TARGETS"),
            "(usize, usize)",
            rows.iter().map(|r| {
                let max = if r["key"] == "c_aura" { 1 } else { config(r, "max_highlighted") };
                format!("({}, {max})", config(r, "min_highlighted").max(max.min(1)))
            }),
        );
    }
    array(
        &mut out,
        "TAROT_ENHANCEMENT",
        "Option<Enhancement>",
        tarots.iter().map(|t| match t["config"]["mod_conv"].as_str().and_then(|k| k.strip_prefix("m_")) {
            Some(k) => format!("Some(Enhancement::{})", camel(k)),
            None => "None".into(),
        }),
    );
    array(
        &mut out,
        "TAROT_SUIT",
        "Option<crate::card::Suit>",
        tarots.iter().map(|t| match t["config"]["suit_conv"].as_str() {
            Some(k) => format!("Some(crate::card::Suit::{k})"),
            None => "None".into(),
        }),
    );
    let tarot = |key: &str| &tarots.iter().find(|t| t["key"] == key).unwrap()["config"];
    let spectral = |key: &str| &spectrals.iter().find(|t| t["key"] == key).unwrap()["config"]["extra"];
    for (name, value) in [
        ("HERMIT_MAX", &tarot("c_hermit")["extra"]),
        ("EMPEROR_CARDS", &tarot("c_emperor")["tarots"]),
        ("PRIESTESS_CARDS", &tarot("c_high_priestess")["planets"]),
        ("FAMILIAR_CARDS", spectral("c_familiar")),
        ("GRIM_CARDS", spectral("c_grim")),
        ("INCANTATION_CARDS", spectral("c_incantation")),
        ("CRYPTID_CARDS", spectral("c_cryptid")),
        ("IMMOLATE_CARDS", &spectral("c_immolate")["destroy"]),
        ("IMMOLATE_DOLLARS", &spectral("c_immolate")["dollars"]),
    ] {
        writeln!(out, "pub const {name}: i64 = {value};").unwrap();
    }
    array(
        &mut out,
        "SPECTRAL_SEAL",
        "Option<Seal>",
        spectrals.iter().map(|s| match s["config"]["extra"].as_str() {
            Some(k) => format!("Some(Seal::{k})"),
            None => "None".into(),
        }),
    );
    array(&mut out, "PLANET_SOFTLOCK", "bool", planets.iter().map(|p| (p["config"]["softlock"] == true).to_string()));

    enumeration(&mut out, "Voucher", "Vouchers", &named(&vouchers, "name"));
    array(&mut out, "VOUCHER_COST", "f64", vouchers.iter().map(|v| format!("{:?}", num(v, "cost", 0.0))));
    array(&mut out, "VOUCHER_EXTRA", "f64", vouchers.iter().map(|v| format!("{:?}", num(&v["config"], "extra", 0.0))));
    array(&mut out, "VOUCHER_BANNED", "bool", vouchers.iter().map(is_banned));
    array(
        &mut out,
        "VOUCHER_REQUIRES",
        "Option<Voucher>",
        vouchers.iter().map(|v| match v["requires"][0].as_str() {
            Some(k) => {
                let base = vouchers.iter().find(|v| v["key"] == k).unwrap();
                format!("Some(Voucher::{})", camel(text(base, "name")))
            }
            None => "None".into(),
        }),
    );

    let boosters = load("boosters");
    let keys: Vec<_> =
        boosters.iter().map(|b| (camel(text(b, "key").strip_prefix("p_").unwrap()), text(b, "key").into())).collect();
    enumeration(&mut out, "Booster", "Booster packs", &keys);
    let mut kinds: Vec<(String, String)> = vec![];
    for b in &boosters {
        let kind: String = text(b, "kind").into();
        if !kinds.iter().any(|(k, _)| *k == kind) {
            kinds.push((kind.clone(), kind));
        }
    }
    enumeration(&mut out, "BoosterKind", "Kinds of booster packs", &kinds);
    array(&mut out, "BOOSTER_KIND", "BoosterKind", boosters.iter().map(|b| format!("BoosterKind::{}", text(b, "kind"))));
    for (name, field) in [("COST", "cost"), ("WEIGHT", "weight")] {
        array(&mut out, &format!("BOOSTER_{name}"), "f64", boosters.iter().map(|b| format!("{:?}", num(b, field, 1.0))));
    }
    for (name, field) in [("SIZE", "extra"), ("CHOICES", "choose")] {
        array(&mut out, &format!("BOOSTER_{name}"), "usize", boosters.iter().map(|b| b["config"][field].to_string()));
    }
    array(&mut out, "BOOSTER_BANNED", "bool", boosters.iter().map(is_banned));

    let tags = load("tags");
    enumeration(
        &mut out,
        "TagKind",
        "Tags",
        &tags.iter().map(|t| (camel(text(t, "key").strip_prefix("tag_").unwrap()), text(t, "key").into())).collect::<Vec<_>>(),
    );
    array(&mut out, "TAG_BANNED", "bool", tags.iter().map(is_banned));
    array(&mut out, "TAG_MIN_ANTE", "i32", tags.iter().map(|t| t["min_ante"].as_i64().unwrap_or(i32::MIN as i64).to_string()));
    let tag = |key: &str, field: &str| {
        tags.iter().find(|t| t["key"] == key).unwrap()["config"][field].as_i64().unwrap()
    };
    for (name, key, field) in [
        ("INVESTMENT_DOLLARS", "tag_investment", "dollars"),
        ("HANDY_DOLLARS", "tag_handy", "dollars_per_hand"),
        ("GARBAGE_DOLLARS", "tag_garbage", "dollars_per_discard"),
        ("JUGGLE_CARDS", "tag_juggle", "h_size"),
        ("SKIP_DOLLARS", "tag_skip", "skip_bonus"),
        ("ORBITAL_LEVELS", "tag_orbital", "levels"),
        ("ECONOMY_MAX", "tag_economy", "max"),
    ] {
        writeln!(out, "pub const {name}: i64 = {};", tag(key, field)).unwrap();
    }

    let defaults = load_any("defaults");
    array(
        &mut out,
        "BLIND_AMOUNTS",
        "f64",
        defaults["blind_amounts"].as_array().unwrap().iter().map(|x| format!("{:?}", x.as_f64().unwrap())),
    );
    let params = &challenge["starting_params"];
    for (name, value) in [
        ("WIN_ANTE", &defaults["win_ante"]),
        ("INTEREST_AMOUNT", &defaults["interest_amount"]),
        ("INTEREST_CAP", &defaults["interest_cap"]),
        ("SHOP_SLOTS", &defaults["shop_slots"]),
        ("START_HANDS", &params["hands"]),
        ("START_DISCARDS", &params["discards"]),
        ("START_HAND_SIZE", &params["hand_size"]),
        ("START_DOLLARS", &params["dollars"]),
        ("START_CONSUMABLE_SLOTS", &params["consumable_slots"]),
        ("START_REROLL_COST", &params["reroll_cost"]),
    ] {
        writeln!(out, "pub const {name}: i64 = {value};").unwrap();
    }
    for (name, field) in [
        ("TAROT_RATE", "tarot_rate"),
        ("PLANET_RATE", "planet_rate"),
        ("CARD_RATE", "playing_card_rate"),
        ("EDITION_RATE", "edition_rate"),
    ] {
        writeln!(out, "pub const {name}: f64 = {:?};", defaults[field].as_f64().unwrap()).unwrap();
    }

    let path = Path::new(&env::var("OUT_DIR").unwrap()).join("rules.rs");
    fs::write(path, out).unwrap();
}

fn blind_tables(out: &mut String, blinds: &[Value], is_banned: impl Fn(&Value) -> String) {
    array(out, "BLIND_DOLLARS", "i64", blinds.iter().map(|b| b["dollars"].to_string()));
    array(out, "BLIND_MULT", "f64", blinds.iter().map(|b| format!("{:?}", num(b, "mult", 0.0))));
    // first Ante in which it appears
    array(out, "BLIND_MIN_ANTE", "i32", blinds.iter().map(|b| b["boss"]["min"].as_i64().unwrap_or(0).to_string()));
    array(out, "BLIND_SHOWDOWN", "bool", blinds.iter().map(|b| (b["boss"]["showdown"] == true).to_string()));
    array(out, "BLIND_BANNED", "bool", blinds.iter().map(is_banned));
    let mut bosses: Vec<_> = blinds.iter().filter(|b| b["boss"].is_object()).collect();
    bosses.sort_by_key(|b| text(b, "key"));
    // the draw of a Boss sorts them by their original names
    array(out, "BOSSES_BY_KEY", "Blind", bosses.iter().map(|b| format!("Blind::{}", camel(text(b, "name")))));
}
