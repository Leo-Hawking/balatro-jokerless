//! 训练接口（PLAN 第 9 节）：状态、随机数，以及只按看得到的内容编排的手牌顺序。

use crate::action::{Action, CardSet, Targets};
use crate::card::Card;
use crate::game::{Illegal, Phase, Slot, State, positions};
use crate::item::Consumable;
use crate::observe::Observation;
use crate::rng::{Fast, Key, Rng, Streams};
use crate::rules::*;

#[derive(Clone)]
pub enum Source {
    Original(Streams),
    Fast(Fast),
}
impl Rng for Source {
    fn roll(&mut self, key: impl Into<Key>) -> f64 {
        match self {
            Self::Original(r) => Rng::roll(r, key),
            Self::Fast(r) => r.roll(key),
        }
    }
    fn pick(&mut self, key: impl Into<Key>, n: usize) -> usize {
        match self {
            Self::Original(r) => Rng::pick(r, key, n),
            Self::Fast(r) => r.pick(key, n),
        }
    }
    fn shuffle<T>(&mut self, v: &mut [T], key: impl Into<Key>) {
        match self {
            Self::Original(r) => Rng::shuffle(r, v, key),
            Self::Fast(r) => r.shuffle(v, key),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Seed {
    /// 训练用的快速随机数
    Fast(u64),
    /// 原版的种子，结果和原版游戏逐步相同
    Original(String),
}

/// 自定义开局。没写的部分和正常开局相同
#[derive(Clone, Debug, Default)]
pub struct Start {
    pub deck: Option<Vec<Card>>,
    /// 已经买下的优惠券。Hieroglyph、Petroglyph 只留下减次数，不改开局的底注
    pub vouchers: Vec<Voucher>,
    pub dollars: Option<i64>,
    pub levels: Vec<(HandKind, u32)>,
    pub consumables: Vec<Consumable>,
}

#[derive(Clone)]
pub struct Env {
    pub state: State,
    rng: Source,
    /// 决定暗牌之间的先后，和牌面无关
    salt: u64,
    /// 曾经显示过的 Orbital 牌型：底注和盲注位置
    orbital_seen: Vec<(i32, Slot)>,
}

fn mix(x: u64) -> u64 {
    (Fast(x).roll("") * (1u64 << 53) as f64) as u64
}

impl Env {
    pub fn new(seed: Seed, start: &Start, score_scale: f64) -> Result<Self, Illegal> {
        if !(score_scale > 0.0 && score_scale.is_finite()) {
            return Err(Illegal("score_scale 必须是正数"));
        }
        let (mut rng, salt) = match seed {
            Seed::Fast(n) => (Source::Fast(Fast(mix(n))), mix(!n)),
            Seed::Original(text) => {
                let salt = text.bytes().fold(0, |h, b| mix(h ^ b as u64));
                (Source::Original(Streams::new(&text)), salt)
            }
        };
        let mut state = State::new(&mut rng);
        state.score_scale = score_scale;
        apply_start(&mut state, start, &mut rng)?;
        let mut env = Self { state, rng, salt, orbital_seen: vec![] };
        env.note_orbital();
        Ok(env)
    }

    /// 依次列出每张手牌的真实位置：看得见的在前，暗牌在后。
    /// 真实手牌是按点数排好的，直接用会透露暗牌的大小，所以暗牌之间按随机数排
    pub fn order(&self) -> Vec<u8> {
        let hand = &self.state.hand;
        let mut order: Vec<u8> = (0..hand.len() as u8).filter(|&i| !hand[i as usize].hidden).collect();
        let known = order.len();
        if known < hand.len() {
            order.extend(self.state.hidden_hand().map(|i| i as u8));
            let salt = mix(self.salt ^ self.state.round as u64);
            order[known..].sort_by_key(|&i| mix(salt ^ hand[i as usize].id as u64));
        }
        order
    }

    pub fn observe(&self) -> Observation {
        self.state.observe(&self.order())
    }

    /// 全部合法动作。手牌位置按 `observe().hand` 数，列表的顺序也不透露暗牌
    pub fn legal_actions(&self) -> Vec<Action> {
        if self.state.hidden_hand().next().is_none() {
            return self.state.legal_actions();
        }
        let mut shown = self.state.clone();
        shown.hand = self.order().into_iter().map(|i| self.state.hand[i as usize]).collect();
        shown.legal_actions()
    }

    /// 非法动作返回原因，局面不变
    pub fn step(&mut self, action: Action) -> Result<(), Illegal> {
        let action = self.to_state(action)?;
        self.state.step(action, &mut self.rng)?;
        self.note_orbital();
        Ok(())
    }

    /// 把 `observe().hand` 里的位置换成真实位置
    fn to_state(&self, action: Action) -> Result<Action, Illegal> {
        let order = self.order();
        let one = |i: u8| order.get(i as usize).copied().ok_or(Illegal("没有这张手牌"));
        let set = |s: CardSet| positions(s).try_fold(0, |out, i| Ok(out | 1 << one(i as u8)?));
        let aim = |t: Targets| {
            Ok(match t {
                Targets::None => t,
                Targets::Set(s) => Targets::Set(set(s)?),
                Targets::Ordered { change, copy_from } => {
                    Targets::Ordered { change: one(change)?, copy_from: one(copy_from)? }
                }
            })
        };
        Ok(match action {
            Action::Play(s) => Action::Play(set(s)?),
            Action::Discard(s) => Action::Discard(set(s)?),
            Action::PickFromPack { index, targets } => Action::PickFromPack { index, targets: aim(targets)? },
            Action::UseConsumable { slot, targets } => Action::UseConsumable { slot, targets: aim(targets)? },
            other => other,
        })
    }

    fn note_orbital(&mut self) {
        for slot in [Slot::Small, Slot::Big] {
            let seen = (self.state.ante, slot);
            if self.state.orbital_shown(slot).is_some() && !self.orbital_seen.contains(&seen) {
                self.orbital_seen.push(seen);
            }
        }
    }

    /// 玩家见过这个底注、这个位置的 Orbital 牌型
    pub fn orbital_known(&self, ante: i32, slot: Slot) -> bool {
        self.orbital_seen.contains(&(ante, slot))
    }

    /// 重新抽取所有看不见的东西，包括以后的随机数。`observe()` 不变。
    ///
    /// 结果只取决于看得到的内容和 `seed`，和真实的隐藏内容无关，所以搜索时不会偷看。
    /// 牌库底位置公开的牌（同一商店里用过的手牌、新买的牌）留在原位。
    pub fn resample_hidden(&mut self, seed: u64) {
        let mut rng = Fast(mix(seed));
        self.salt = mix(!seed);
        let s = &mut self.state;

        // 看不见的牌收到一起，按创建序号排好再洗，去掉原来的顺序
        let mut pool = s.deck.split_off(s.known_bottom);
        let slots = [&mut s.hand, &mut s.discard].map(|cards| {
            let hidden: Vec<Card> = cards.extract_if(.., |c| c.hidden).collect();
            pool.extend(&hidden);
            hidden.iter().map(|c| (c.face_down, c.forced)).collect::<Vec<_>>()
        });
        pool.sort_by_key(|c| c.id);
        rng.shuffle(&mut pool, "");
        // The Mark 只遮人头牌，这一点玩家知道
        let faces_only = s.blind.is_some_and(|b| b.blind == Blind::TheMark);
        for (cards, slots) in [&mut s.hand, &mut s.discard].into_iter().zip(slots) {
            for (face_down, forced) in slots {
                let i = pool.iter().rposition(|c| !faces_only || c.is_face()).expect("原来的暗牌都在里面");
                cards.push(Card { hidden: true, face_down, forced, ..pool.remove(i) });
            }
        }
        s.deck.extend(pool.into_iter().map(|c| Card { hidden: false, face_down: false, ..c }));

        if !s.voucher_known() {
            s.voucher = Some(s.draw_voucher(false, &mut rng));
        }
        for row in 0..s.orbital.len() {
            for slot in [Slot::Small, Slot::Big, Slot::Boss] {
                if !self.orbital_seen.contains(&(s.orbital[row].0, slot)) {
                    s.orbital[row].1[slot as usize] = s.draw_orbital(&mut rng);
                }
            }
        }
        self.rng = Source::Fast(rng);
    }

    /// 测试用：照搬另一局里“见过哪些”的记录
    #[doc(hidden)]
    pub fn copy_public_history(&mut self, other: &Self) {
        self.orbital_seen.clone_from(&other.orbital_seen);
    }

    /// 换掉本底注的 Boss。训练时用来均匀练习每个 Boss，不受出现底注的限制
    pub fn set_boss(&mut self, boss: Blind) -> Result<(), Illegal> {
        let s = &mut self.state;
        if !BOSSES_BY_KEY.contains(&boss) || BLIND_BANNED[boss as usize] {
            return Err(Illegal("不是能用的 Boss"));
        }
        if s.phase.is_over() || (s.blind.is_some() && s.next_blind == Slot::Boss) {
            return Err(Illegal("Boss 已经开打"));
        }
        s.bosses_used[s.boss as usize] = s.bosses_used[s.boss as usize].saturating_sub(1);
        s.bosses_used[boss as usize] += 1;
        s.boss = boss;
        Ok(())
    }

    /// 通关 1，其余 0
    pub fn reward(&self) -> u8 {
        (self.state.phase == Phase::Won) as u8
    }
}

fn apply_start(s: &mut State, start: &Start, rng: &mut Source) -> Result<(), Illegal> {
    for (i, v) in start.vouchers.iter().enumerate() {
        let ready = VOUCHER_REQUIRES[*v as usize].is_none_or(|r| start.vouchers.contains(&r));
        if VOUCHER_BANNED[*v as usize] || !ready || start.vouchers[..i].contains(v) {
            return Err(Illegal("优惠券被禁用、重复，或缺少前一级"));
        }
    }
    if !start.vouchers.is_empty() {
        let ante = s.ante;
        // 按表里的顺序买，一级券总在二级券前面
        for v in Voucher::ALL.into_iter().filter(|v| start.vouchers.contains(v)) {
            s.redeem(v, rng);
        }
        s.ante = ante;
        s.voucher = Some(s.draw_voucher(false, rng));
    }
    if let Some(deck) = &start.deck {
        s.deck = deck.iter().zip(1..).map(|(c, id)| Card { id, ..*c }).collect();
        s.next_id = deck.len() as u32 + 1;
        rng.shuffle(&mut s.deck, "shuffle");
    }
    if let Some(dollars) = start.dollars {
        s.dollars = dollars;
    }
    for &(hand, level) in &start.levels {
        if level < 1 {
            return Err(Illegal("牌型等级最低是 1"));
        }
        s.levels.0[hand as usize] = level;
    }
    if start.consumables.len() > s.consumable_slots {
        return Err(Illegal("消耗牌超过槽位数"));
    }
    for &c in &start.consumables {
        let ok = match c {
            Consumable::Tarot(t) => !TAROT_BANNED[t as usize],
            Consumable::Planet(_) => true,
            Consumable::Spectral(_) => false,
        };
        if !ok {
            return Err(Illegal("槽位里只能放可用的塔罗牌和星球牌"));
        }
        s.consumables.push(c);
        s.in_play |= 1 << c.index();
    }
    Ok(())
}
