//! 把 tables/*.json（从原版导出）变成 Rust 常量，规则数值不手抄。

use serde_json::Value;
use std::{env, fmt::Write, fs, path::Path};

fn load(name: &str) -> Vec<Value> {
    let path = format!("{}/../tables/{name}.json", env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-changed={path}");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    match serde_json::from_str(&text).unwrap() {
        Value::Array(rows) => rows,
        _ => panic!("{path} 应当是数组"),
    }
}
fn text<'a>(row: &'a Value, field: &str) -> &'a str {
    row[field].as_str().unwrap()
}
/// 数字字段；没有就用默认值
fn num(row: &Value, field: &str, default: f64) -> f64 {
    row[field].as_f64().unwrap_or(default)
}
/// "Two Pair"、"polychrome" → "TwoPair"、"Polychrome"
fn camel(name: &str) -> String {
    name.split([' ', '_'])
        .map(|w| w[..1].to_uppercase() + &w[1..])
        .collect()
}
/// 生成一个枚举，带 ALL（按表中顺序）和 key()（原版的名字）
fn enumeration(out: &mut String, name: &str, doc: &str, items: &[(String, String)]) {
    let list: Vec<_> = items.iter().map(|(v, _)| format!("{name}::{v}")).collect();
    let variants: Vec<_> = items.iter().map(|(v, _)| v.as_str()).collect();
    let keys: Vec<_> = items.iter().map(|(_, k)| k.as_str()).collect();
    writeln!(
        out,
        "/// {doc}\n#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]\n#[repr(u8)]\npub enum {name} {{ {} }}\n\
         impl {name} {{\n    pub const ALL: [Self; {}] = [{}];\n    /// 原版里的名字\n    \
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

fn main() {
    let mut out = String::new();

    let hands = load("hands");
    let items: Vec<_> = hands.iter().map(|h| (camel(text(h, "key")), text(h, "key").into())).collect();
    enumeration(&mut out, "HandKind", "牌型，从大到小", &items);
    for field in ["s_chips", "l_chips", "s_mult", "l_mult"] {
        let values = floats(hands.iter().map(|h| h[field].as_f64().unwrap()));
        writeln!(out, "pub const HAND_{}: [f64; {}] = {values};", field.to_uppercase(), hands.len()).unwrap();
    }

    let mut chips = [0.0; 15];
    for card in load("cards") {
        chips[card["rank"].as_u64().unwrap() as usize] = card["chips"].as_f64().unwrap();
    }
    writeln!(out, "/// 下标是点数，2 到 14（A）\npub const RANK_CHIPS: [f64; 15] = {chips:?};").unwrap();

    let enhancements = load("enhancements");
    let items: Vec<_> = enhancements
        .iter()
        .map(|e| (camel(text(e, "key").strip_prefix("m_").unwrap()), text(e, "key").into()))
        .collect();
    enumeration(&mut out, "Enhancement", "强化", &items);
    // 默认值与 card.lua:275 一致
    for (name, field, default) in [
        ("BONUS", "bonus", 0.0),
        ("MULT", "mult", 0.0),
        ("X_MULT", "Xmult", 1.0),
        ("HELD_X_MULT", "h_x_mult", 0.0),
        ("DOLLARS", "p_dollars", 0.0),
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
    enumeration(&mut out, "Seal", "蜡封", &seals);

    let blinds = load("blinds");
    let items: Vec<_> = blinds.iter().map(|b| (camel(text(b, "name")), text(b, "key").into())).collect();
    enumeration(&mut out, "Blind", "盲注", &items);
    let suits: Vec<_> = blinds
        .iter()
        .map(|b| b["debuff"]["suit"].as_str().map_or("None".into(), |s| format!("Some(crate::card::Suit::{s})")))
        .collect();
    writeln!(
        out,
        "/// 让整个花色失效的 Boss\npub const BLIND_SUIT: [Option<crate::card::Suit>; {}] = [{}];",
        blinds.len(),
        suits.join(", ")
    )
    .unwrap();
    let faces: Vec<_> = blinds.iter().map(|b| b["debuff"]["is_face"] == "face").collect();
    writeln!(out, "/// 让人头牌失效的 Boss\npub const BLIND_FACE: [bool; {}] = {faces:?};", blinds.len()).unwrap();
    let sizes: Vec<_> = blinds.iter().map(|b| b["debuff"]["h_size_ge"].as_u64().unwrap_or(0)).collect();
    writeln!(out, "/// 至少要出几张牌\npub const BLIND_MIN_CARDS: [usize; {}] = {sizes:?};", blinds.len()).unwrap();

    let planets = load("planets");
    let items: Vec<_> = planets.iter().map(|p| (camel(text(p, "name")), text(p, "key").into())).collect();
    enumeration(&mut out, "Planet", "星球牌", &items);
    // 按牌型下标找星球：planets.json 里每张星球对应一个牌型
    let targets: Vec<_> = planets
        .iter()
        .map(|p| format!("HandKind::{}", camel(text(&p["config"], "hand_type"))))
        .collect();
    writeln!(out, "pub const PLANET_HAND: [HandKind; {}] = [{}];", planets.len(), targets.join(", ")).unwrap();

    let vouchers = load("vouchers");
    let observatory = vouchers.iter().find(|v| v["key"] == "v_observatory").unwrap();
    writeln!(out, "pub const OBSERVATORY_X_MULT: f64 = {:?};", observatory["config"]["extra"].as_f64().unwrap()).unwrap();

    let path = Path::new(&env::var("OUT_DIR").unwrap()).join("rules.rs");
    fs::write(path, out).unwrap();
}
