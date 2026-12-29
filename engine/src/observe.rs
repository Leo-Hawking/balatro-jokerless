//! 玩家能看到的局面（PLAN 6.7 节）。训练和搜索只能从这里取信息。
//!
//! 看不到的：牌库顺序、暗牌是哪张、没露面的优惠券和 Orbital 牌型、随机数状态。
//! 暗牌在两种排法里的先后是看得到的，能推出的都放在 `maybe` 里。
//! 不直接列在 `Observation` 里的东西，都不算公开。

use crate::card::{Card, Edition, Suit};
use crate::game::{Phase, Slot, State};
use crate::guess::{Guess, hidden};
use crate::item::{Consumable, Item, Tag, sell_price};
use crate::rules::*;
use crate::score::Levels;

/// 一张看得见的牌。没有创建序号：序号会透露牌的来历
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Face {
    pub suit: Suit,
    pub rank: u8,
    pub enhancement: Option<Enhancement>,
    pub edition: Option<Edition>,
    pub seal: Option<Seal>,
    pub played_this_ante: bool,
    pub debuffed: bool,
}
impl From<&Card> for Face {
    fn from(c: &Card) -> Self {
        let Card { suit, rank, enhancement, edition, seal, played_this_ante, debuffed, .. } = *c;
        Self { suit, rank, enhancement, edition, seal, played_this_ante, debuffed }
    }
}

impl Face {
    /// 排序用。包含全部字段，值相同的牌一定完全相同
    fn key(&self) -> u32 {
        let Face { suit, rank, enhancement, edition, seal, played_this_ante, debuffed } = *self;
        let some = |x: Option<u8>| x.map_or(0, |x| x as u32 + 1);
        [
            rank as u32,
            some(enhancement.map(|e| e as u8)),
            some(edition.map(|e| e as u8)),
            some(seal.map(|s| s as u8)),
            played_this_ante as u32,
            debuffed as u32,
        ]
        .into_iter()
        .fold(suit as u32, |key, x| key << 4 | x)
    }
}

/// 暗牌给几种猜法
pub const VERSIONS: usize = 12;

/// 一张手牌；`face` 是 None 表示暗牌
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandCard {
    pub face: Option<Face>,
    /// Cerulean Bell 强制选中
    pub forced: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Goods {
    Card(Face),
    Consumable(Consumable),
}
impl From<&Item> for Goods {
    fn from(item: &Item) -> Self {
        match item {
            Item::Card(c) => Self::Card(c.into()),
            Item::Consumable(c) => Self::Consumable(*c),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub phase: Phase,
    pub ante: i32,
    pub round: u32,
    pub dollars: i64,
    pub chips: f64,
    pub score_scale: f64,

    pub next_blind: Slot,
    /// 本底注的三个盲注和目标分
    pub blinds: [Blind; 3],
    pub targets: [f64; 3],
    /// 正在打的盲注的目标分，不在局内是 0
    pub target: f64,
    pub skip_tags: [TagKind; 2],
    /// 跳盲标签是 Orbital 时，升级哪个牌型
    pub orbital: [Option<HandKind>; 2],
    pub boss_rerolled: bool,
    pub bosses_used: [u8; Blind::ALL.len()],
    /// The Eye：本回合出过的牌型
    pub eye_used: u16,
    /// The Mouth：本回合锁定的牌型
    pub mouth_hand: Option<HandKind>,

    pub hands_left: i32,
    pub discards_left: i32,
    pub hands_played: u32,
    pub discards_used: u32,
    pub round_hands: i32,
    pub round_discards: i32,
    pub hand_size: i32,
    /// 上面这个数里 Juggle 临时加的部分
    pub extra_hand_size: i32,

    /// 看得见的牌在前，暗牌全部排在最后。动作里的手牌位置按这个顺序数
    pub hand: Vec<HandCard>,
    /// 手里的暗牌可能是哪些：[`VERSIONS`] 种机会均等的猜法，每种依次写出各张暗牌。没有暗牌时是空的
    pub maybe: Vec<Vec<Face>>,
    pub deck_count: usize,
    /// 没见到的牌：牌库，加上手里和弃牌堆里的暗牌。已排序，不透露顺序
    pub unseen: Vec<Face>,
    /// 弃牌堆里看得见的牌，已排序
    pub discard: Vec<Face>,
    pub discard_hidden: usize,

    pub levels: Levels,
    pub times_played: [u32; HandKind::ALL.len()],
    pub visible: [bool; HandKind::ALL.len()],
    pub most_played: HandKind,
    pub last_hand: Option<HandKind>,
    pub total_hands_played: u32,
    pub unused_discards: u32,
    pub skips: u32,

    /// 消耗牌和卖价
    pub consumables: Vec<(Consumable, i64)>,
    pub consumable_slots: usize,
    pub last_used: Option<Consumable>,
    pub vouchers: u32,
    /// 本底注的优惠券；第一个商店之前还没露面
    pub voucher: Option<Voucher>,
    pub tags: Vec<Tag>,

    /// 商店里的东西和价格
    pub shop: Vec<(Goods, i64)>,
    pub shop_vouchers: Vec<(Voucher, i64)>,
    pub shop_packs: Vec<(Booster, i64)>,
    pub reroll_cost: i64,

    pub pack: Vec<Goods>,
    pub pack_choices: usize,
}

impl State {
    /// 本底注的优惠券露过面没有。之后每次更换都紧接着开商店，所以只有第一个商店之前没露面
    pub fn voucher_known(&self) -> bool {
        self.round >= 2 || (self.round == 1 && self.blind.is_none())
    }
    /// 选盲注界面上写着的 Orbital 牌型
    pub fn orbital_shown(&self, slot: Slot) -> Option<HandKind> {
        let i = slot as usize;
        let offered = self.skip_tags.get(i) == Some(&TagKind::Orbital);
        self.orbital.iter().find(|(ante, _)| offered && *ante == self.ante).map(|(_, hands)| hands[i])
    }
    /// 没见到的牌，不算位置已经公开的牌库底。按创建序号排好，不透露在哪里
    pub fn unseen(&self) -> Vec<Card> {
        let hidden = self.hand.iter().chain(&self.discard).filter(|c| c.hidden);
        let all = self.deck[self.known_bottom..].iter().chain(hidden);
        let mut all: Vec<Card> = all.map(|&c| Card { hidden: false, face_down: false, forced: false, could: 0, ..c }).collect();
        all.sort_unstable_by_key(|c| c.id);
        all
    }
    /// 见 `Observation::maybe`。把所有可能排成一列，等间隔地取，所以同样的局面总是同样的猜法
    fn maybe(&self) -> Vec<Vec<Face>> {
        let at = hidden(&self.hand);
        if at.is_empty() {
            return vec![];
        }
        let pool = self.unseen();
        let guess = Guess::new(&self.hand, &at, &pool);
        let one = |v: usize| guess.pick((v as f64 + 0.5) / VERSIONS as f64, |n| v % n);
        (0..VERSIONS).map(|v| one(v).into_iter().map(|j| (&pool[j]).into()).collect()).collect()
    }

    /// `order`：依次列出每张手牌的真实位置，暗牌在最后，见 `Env`
    pub fn observe(&self, order: &[u8]) -> Observation {
        debug_assert!(order.is_sorted_by_key(|&i| self.hand[i as usize].hidden));
        let hidden = self.hand.iter().chain(&self.discard).filter(|c| c.hidden);
        let mut unseen: Vec<Face> = self.deck.iter().chain(hidden).map(Face::from).collect();
        let mut discard: Vec<Face> = self.discard.iter().filter(|c| !c.hidden).map(Face::from).collect();
        unseen.sort_unstable_by_key(Face::key);
        discard.sort_unstable_by_key(Face::key);
        let blinds = [Slot::Small, Slot::Big, Slot::Boss].map(|slot| self.upcoming(slot));
        Observation {
            phase: self.phase,
            ante: self.ante,
            round: self.round,
            dollars: self.dollars,
            chips: self.chips,
            score_scale: self.score_scale,
            next_blind: self.next_blind,
            blinds,
            targets: blinds.map(|b| self.target_for(b)),
            target: if self.blind.is_some() { self.target } else { 0.0 },
            skip_tags: self.skip_tags,
            orbital: [self.orbital_shown(Slot::Small), self.orbital_shown(Slot::Big)],
            boss_rerolled: self.boss_rerolled,
            bosses_used: self.bosses_used,
            eye_used: self.blind.map_or(0, |b| b.eye_used),
            mouth_hand: self.blind.and_then(|b| b.mouth_hand),
            hands_left: self.hands_left,
            discards_left: self.discards_left,
            hands_played: self.hands_played,
            discards_used: self.discards_used,
            round_hands: self.round_hands,
            round_discards: self.round_discards,
            hand_size: self.hand_size,
            extra_hand_size: self.extra_hand_size,
            hand: order
                .iter()
                .map(|&i| &self.hand[i as usize])
                .map(|c| HandCard { face: (!c.hidden).then(|| c.into()), forced: c.forced })
                .collect(),
            maybe: self.maybe(),
            deck_count: self.deck.len(),
            unseen,
            discard_hidden: self.discard.len() - discard.len(),
            discard,
            levels: self.levels,
            times_played: self.times_played,
            visible: self.visible,
            most_played: self.most_played,
            last_hand: self.last_hand,
            total_hands_played: self.total_hands_played,
            unused_discards: self.unused_discards,
            skips: self.skips,
            consumables: self.consumables.iter().map(|&c| (c, sell_price(c, self.discount))).collect(),
            consumable_slots: self.consumable_slots,
            last_used: self.last_used,
            vouchers: self.vouchers,
            voucher: self.voucher.filter(|_| self.voucher_known()),
            tags: self.tags.clone(),
            shop: self.shop.iter().map(|o| ((&o.item).into(), self.item_cost(o))).collect(),
            shop_vouchers: self.shop_vouchers.iter().map(|&v| (v, self.voucher_cost(v))).collect(),
            shop_packs: self.shop_packs.iter().map(|o| (o.item, self.pack_cost(o))).collect(),
            reroll_cost: self.reroll_cost,
            pack: self.pack.iter().map(Goods::from).collect(),
            pack_choices: self.pack_choices,
        }
    }
}
