//! 覆盖表（PLAN 8.1 节）：每一步按前后状态计数。

use balatro_engine::action::Action;
use balatro_engine::card::Card;
use balatro_engine::game::{Phase, Slot, State, positions};
use balatro_engine::item::{Consumable, Item};
use balatro_engine::rules::*;
use balatro_engine::score::poker_hand;
use std::collections::{BTreeMap, BTreeSet};

pub type Counts = BTreeMap<String, u64>;

pub const SCENES: [&str; 17] = [
    "牌组 0 张进入盲注",
    "牌组张数少于手牌上限",
    "牌组 0 张打开塔罗包",
    "一回合抽光牌，分数够",
    "一回合抽光牌，分数不够",
    "Needle 加 Hieroglyph，出牌次数 1",
    "Water 加 Petroglyph，弃牌次数 0",
    "Manacle 加 Paint Brush",
    "手牌上限不超过 2",
    "先买优惠券再开包",
    "先买优惠券再重置",
    "先买优惠券再买单卡",
    "槽位满时触发蓝封",
    "槽位满时触发紫封",
    "Tooth 扣成负数后进商店",
    "Serpent 抽到牌库见底",
    "走完八个底注",
];
/// 影响局内的优惠券
const ROUND_VOUCHERS: [Voucher; 9] = [
    Voucher::Grabber,
    Voucher::NachoTong,
    Voucher::Wasteful,
    Voucher::Recyclomancy,
    Voucher::PaintBrush,
    Voucher::Palette,
    Voucher::Hieroglyph,
    Voucher::Petroglyph,
    Voucher::Observatory,
];
const ROUND_BOSSES: [Blind; 3] = [Blind::TheNeedle, Blind::TheWater, Blind::TheManacle];

pub fn combination(c: &Card) -> String {
    format!("组合 {:?} {:?} {:?}", c.enhancement, c.edition, c.seal)
}

/// 一局的记录。边界场景每局最多记一次
#[derive(Default)]
pub struct Tracker {
    pub counts: Counts,
    scenes: BTreeSet<&'static str>,
    /// 买下、还没跟着打完一个底注的优惠券
    pending: Vec<Voucher>,
    /// 这个商店里买过优惠券
    bought: bool,
}
impl Tracker {
    fn add(&mut self, key: String) {
        *self.counts.entry(key).or_default() += 1;
    }
    fn scene(&mut self, i: usize) {
        if self.scenes.insert(SCENES[i]) {
            self.add(format!("场景 {}", SCENES[i]));
        }
    }
    fn used(&mut self, c: Consumable, phase: Phase, how: &str) {
        self.add(format!("消耗牌 {} {how} {phase:?}", c.key()));
        self.add("总数 使用消耗牌".into());
    }

    pub fn record(&mut self, before: &State, action: Action, after: &State) {
        self.add("总数 步数".into());
        self.add(format!("动作 {}", format!("{action:?}").split(['(', ' ']).next().unwrap()));
        let slots_full = before.consumables.len() >= before.consumable_slots;
        let blind = before.blind.map(|b| b.blind);
        match action {
            Action::UseConsumable { slot, .. } => self.used(before.consumables[slot as usize], before.phase, "槽位"),
            Action::BuyAndUse(i) => {
                if let Item::Consumable(c) = before.shop[i as usize].item {
                    self.used(c, before.phase, "买下即用");
                }
            }
            Action::PickFromPack { index, .. } => match before.pack[index as usize] {
                Item::Consumable(c) => self.used(c, before.phase, "包里"),
                Item::Card(_) => self.add("总数 从包里拿游戏牌".into()),
            },
            Action::PlayBlind => self.start_round(before, after),
            Action::Play(set) => {
                self.add(format!("Boss 手数 {}", blind.unwrap().key()));
                let cards: Vec<Card> = before.play_positions(set).into_iter().map(|i| before.hand[i]).collect();
                let scoring = poker_hand(&cards).1;
                for (i, c) in cards.iter().enumerate() {
                    if scoring >> i & 1 == 1 && !c.debuffed {
                        self.add(combination(c));
                    }
                }
                if let Some(hand) = after.last_hand {
                    self.add(format!("牌型 {}", hand.key()));
                }
            }
            Action::Discard(set) => {
                let purple = |i: usize| before.hand[i].seal == Some(Seal::Purple) && !before.hand[i].debuffed;
                if slots_full && positions(set).any(purple) {
                    self.scene(13);
                }
            }
            Action::BuyVoucher(i) => {
                self.pending.push(before.shop_vouchers[i as usize]);
                self.bought = true;
            }
            Action::OpenPack(_) if self.bought => self.scene(9),
            Action::Reroll if self.bought => self.scene(10),
            Action::BuyCard(_) if self.bought => self.scene(11),
            _ => {}
        }
        if let Phase::Pack(kind) = after.phase
            && !matches!(before.phase, Phase::Pack(_))
        {
            self.add(format!("卡包 {kind:?}"));
            self.add("总数 打开卡包".into());
            if after.all_cards().next().is_none() && matches!(kind, BoosterKind::Arcana | BoosterKind::Spectral) {
                self.scene(2);
            }
        }
        if matches!(action, Action::Play(_) | Action::Discard(_)) {
            if blind == Some(Blind::TheSerpent) && after.phase == Phase::Hand && after.deck.is_empty() {
                self.scene(15);
            }
            if after.phase != Phase::Hand {
                self.end_round(before, action, after, slots_full);
            }
        }
        self.tags(before, action, after);
        if action == Action::Reroll {
            self.add("总数 生成商店".into());
        }
    }

    fn start_round(&mut self, before: &State, after: &State) {
        let n = before.all_cards().count();
        self.add(format!("牌组张数 {n:02}"));
        let boss = before.upcoming(before.next_blind);
        if n == 0 {
            self.scene(0);
        } else if n < before.hand_limit() {
            self.scene(1);
        }
        for v in ROUND_VOUCHERS {
            if before.has(v) && ROUND_BOSSES.contains(&boss) {
                self.add(format!("优惠券组合 {} {}", v.key(), boss.key()));
            }
        }
        if after.phase != Phase::Hand {
            return;
        }
        if boss == Blind::TheNeedle && before.has(Voucher::Hieroglyph) && after.hands_left == 1 {
            self.scene(5);
        }
        if boss == Blind::TheWater && before.has(Voucher::Petroglyph) && after.discards_left == 0 {
            self.scene(6);
        }
        if boss == Blind::TheManacle && before.has(Voucher::PaintBrush) {
            self.scene(7);
        }
        if after.hand_limit() <= 2 {
            self.scene(8);
        }
    }

    fn end_round(&mut self, before: &State, action: Action, after: &State, slots_full: bool) {
        self.bought = false;
        let won = matches!(after.phase, Phase::Shop | Phase::Won);
        self.add(format!("总数 {}", if won { "赢下回合" } else { "输掉回合" }));
        if won && before.deck.is_empty() {
            self.scene(3);
        }
        if !won && before.deck.is_empty() && before.hands_left > 1 {
            self.scene(4);
        }
        if after.phase == Phase::Won {
            self.scene(16);
        }
        if after.phase != Phase::Shop {
            return;
        }
        self.add("总数 生成商店".into());
        let Action::Play(set) = action else { return };
        let held = before.hand.iter().enumerate().filter(|(i, _)| set >> i & 1 == 0).map(|(_, c)| c);
        let blue = held.into_iter().any(|c| c.seal == Some(Seal::Blue) && !c.debuffed);
        let blind = before.blind.unwrap().blind;
        if slots_full && blue && blind != Blind::TheHook {
            self.scene(12);
        }
        if blind == Blind::TheTooth && before.dollars < set.count_ones() as i64 && after.dollars < 0 {
            self.scene(14);
        }
        if before.next_blind == Slot::Boss {
            for v in std::mem::take(&mut self.pending) {
                self.add(format!("优惠券 {}", v.key()));
            }
        }
    }

    /// 标签消失就是生效了
    fn tags(&mut self, before: &State, action: Action, after: &State) {
        let mut had: Vec<TagKind> = before.tags.iter().map(|t| t.kind).collect();
        if action == Action::SkipBlind {
            had.push(before.skip_tags[before.next_blind as usize]);
        }
        for t in &after.tags {
            if let Some(i) = had.iter().position(|k| *k == t.kind) {
                had.remove(i);
            }
        }
        for t in had {
            self.add(format!("标签 {}", t.key()));
            self.add("总数 标签生效".into());
        }
    }
}

/// 覆盖表的一项要求：每个对象最少多少次
fn requirements() -> Vec<(&'static str, u64, Vec<String>)> {
    let mut consumables = vec![];
    let everywhere = [Phase::BlindSelect, Phase::Hand, Phase::Shop]
        .into_iter()
        .chain([BoosterKind::Arcana, BoosterKind::Spectral, BoosterKind::Celestial, BoosterKind::Standard].map(Phase::Pack));
    for c in Consumable::all().filter(|&c| usable(c)) {
        let needs_hand = c.targets().1 > 0 || (matches!(c, Consumable::Spectral(_)));
        for phase in everywhere.clone() {
            if !needs_hand || matches!(phase, Phase::Hand | Phase::Pack(BoosterKind::Arcana | BoosterKind::Spectral)) {
                consumables.push(format!("消耗牌 {} 槽位 {phase:?}", c.key()));
            }
        }
        let pack = match c {
            Consumable::Tarot(_) => BoosterKind::Arcana,
            Consumable::Planet(_) => BoosterKind::Celestial,
            Consumable::Spectral(_) => BoosterKind::Spectral,
        };
        consumables.push(format!("消耗牌 {} 包里 {:?}", c.key(), Phase::Pack(pack)));
        if c.targets().1 == 0 && !matches!(c, Consumable::Spectral(_)) {
            consumables.push(format!("消耗牌 {} 买下即用 Shop", c.key()));
        }
    }
    let blinds = Blind::ALL.into_iter().filter(|&b| !BLIND_BANNED[b as usize]);
    let mut combos = vec![];
    for enhancement in std::iter::once(None).chain(Enhancement::ALL.map(Some)) {
        for edition in std::iter::once(None).chain(balatro_engine::card::Edition::ALL.map(Some)) {
            for seal in std::iter::once(None).chain(Seal::ALL.map(Some)) {
                let card = Card::new(0, balatro_engine::card::Suit::Spades, 2);
                combos.push(combination(&Card { enhancement, edition, seal, ..card }));
            }
        }
    }
    vec![
        ("消耗牌", 100, consumables),
        ("Boss 手数", 1000, blinds.map(|b| format!("Boss 手数 {}", b.key())).collect()),
        (
            "优惠券",
            100,
            Voucher::ALL
                .into_iter()
                .filter(|&v| !VOUCHER_BANNED[v as usize])
                .map(|v| format!("优惠券 {}", v.key()))
                .collect(),
        ),
        (
            "优惠券组合",
            100,
            ROUND_VOUCHERS
                .iter()
                .flat_map(|v| ROUND_BOSSES.map(|b| format!("优惠券组合 {} {}", v.key(), b.key())))
                .collect(),
        ),
        ("牌组张数", 100, (0..=50).map(|n| format!("牌组张数 {n:02}")).collect()),
        (
            "标签",
            100,
            TagKind::ALL
                .into_iter()
                .filter(|&t| !TAG_BANNED[t as usize])
                .map(|t| format!("标签 {}", t.key()))
                .collect(),
        ),
        ("组合", 100, combos),
        ("牌型", 100, HandKind::ALL.iter().map(|h| format!("牌型 {}", h.key())).collect()),
        ("场景", 100, SCENES.iter().map(|s| format!("场景 {s}")).collect()),
        (
            "总数",
            10_000,
            ["生成商店", "打开卡包", "使用消耗牌", "标签生效"].map(|k| format!("总数 {k}")).to_vec(),
        ),
    ]
}
/// 本挑战里能用的消耗牌
fn usable(c: Consumable) -> bool {
    use Spectral::*;
    match c {
        Consumable::Tarot(t) => !TAROT_BANNED[t as usize] && t != Tarot::TheWheelOfFortune,
        Consumable::Planet(_) => true,
        Consumable::Spectral(s) => {
            !SPECTRAL_BANNED[s as usize] && !matches!(s, TheSoul | BlackHole | Ankh | Hex | Ectoplasm)
        }
    }
}

/// 打印覆盖表，返回是否全部达标
pub fn report(counts: &Counts, short: bool) -> bool {
    let mut all_met = true;
    for (name, minimum, keys) in requirements() {
        let get = |k: &String| counts.get(k).copied().unwrap_or(0);
        let least = keys.iter().min_by_key(|k| get(k)).unwrap();
        let missing: Vec<_> = keys.iter().filter(|k| get(k) < minimum).collect();
        println!("{name}：{} 项，每项至少 {minimum} 次；最少的是「{least}」{} 次", keys.len(), get(least));
        if !missing.is_empty() {
            all_met = false;
            println!("  未达标 {} 项：", missing.len());
            missing.iter().take(if short { 12 } else { usize::MAX }).for_each(|k| println!("    {k}：{}", get(k)));
        }
    }
    all_met
}
