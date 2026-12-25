//! 蒙特卡洛（PLAN 8.2 节）：换成训练用的快速随机数以后，概率不变。
//! 理论值全部手写自 PLAN 的表，不从模拟器读，免得自己证明自己。

use crate::case::Gen;
use balatro_engine::action::{Action, CardSet, Targets};
use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::game::{Phase, Slot, State};
use balatro_engine::item::{Consumable, Item, Offer};
use balatro_engine::rng::{Fast, Rng, Streams};
use balatro_engine::rules::*;
use balatro_engine::score::{BlindState, Levels, Table, poker_hand, score};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::time::Instant;

/// 99.9% 置信区间
const Z: f64 = 3.2905;

/// 每个事件的次数，以及只要出现一次就算错的事
#[derive(Default)]
struct Tally {
    counts: BTreeMap<String, u64>,
    broken: BTreeMap<&'static str, u64>,
}
impl Tally {
    fn add(&mut self, key: &str) {
        self.many(key, 1);
    }
    fn many(&mut self, key: &str, n: u64) {
        match self.counts.get_mut(key) {
            Some(x) => *x += n,
            None => drop(self.counts.insert(key.into(), n)),
        }
    }
    /// 登记一条不变量，`ok` 为假时记一次违反
    fn never(&mut self, name: &'static str, ok: bool) {
        *self.broken.entry(name).or_default() += !ok as u64;
    }
    fn get(&self, key: &str) -> u64 {
        self.counts.get(key).copied().unwrap_or(0)
    }
}

/// 各线程用不同的随机数分头跑，再合计
fn sample(jobs: u64, trials: u64, seed: u64, each: impl Fn(&mut Fast, &mut Tally) + Sync) -> Tally {
    let mut total = Tally::default();
    std::thread::scope(|scope| {
        let work = |j: u64| {
            let each = &each;
            move || {
                let mut rng = Fast((seed << 48) + (j << 40));
                let mut tally = Tally::default();
                (0..trials.div_ceil(jobs)).for_each(|_| each(&mut rng, &mut tally));
                tally
            }
        };
        let threads: Vec<_> = (0..jobs).map(|j| scope.spawn(work(j))).collect();
        for t in threads {
            let t = t.join().unwrap();
            t.counts.iter().for_each(|(k, n)| total.many(k, *n));
            t.broken.iter().for_each(|(k, n)| *total.broken.entry(k).or_default() += n);
        }
    });
    total
}

struct Report {
    text: String,
    failed: u64,
    minimum: u64,
}
impl Report {
    /// 比较一组事件。`expected` 是（计数的键，理论概率），`total` 是分母的键
    fn check(&mut self, title: &str, t: &Tally, total: &str, expected: &[(&str, f64)]) {
        let n = t.get(total);
        for (key, p) in expected {
            let hits = t.get(key);
            let got = hits as f64 / n as f64;
            let (ok, detail) = if *p == 0.0 {
                (hits == 0, "应为 0 次".to_string())
            } else {
                let half = Z * (got * (1.0 - got) / n as f64).sqrt();
                let limit = if *p < 0.01 { 0.05 } else { 0.02 };
                let worst = ((got - half) / p - 1.0).abs().max(((got + half) / p - 1.0).abs());
                (worst <= limit, format!("{:+.2}%，最坏 {:.2}%", (got / p - 1.0) * 100.0, worst * 100.0))
            };
            self.row(title, key, n, &format!("{:.4}%", p * 100.0), &format!("{:.4}%", got * 100.0), &detail, ok && n >= self.minimum);
        }
    }
    /// 除了列出的结果，不应出现同一前缀的其他结果
    fn only(&mut self, title: &str, t: &Tally, prefix: &str, count: usize) {
        let seen = t.counts.keys().filter(|k| k.starts_with(prefix)).count();
        self.row(title, &format!("{prefix}* 的种数"), 0, &count.to_string(), &seen.to_string(), "", seen == count);
    }
    /// 一组结果等可能，共 `count` 种
    fn uniform(&mut self, title: &str, t: &Tally, total: &str, prefix: &str, count: usize) {
        self.only(title, t, prefix, count);
        let keys: Vec<&str> = t.counts.keys().filter(|k| k.starts_with(prefix)).map(|k| k.as_str()).collect();
        let expected: Vec<_> = keys.into_iter().map(|k| (k, 1.0 / count as f64)).collect();
        self.check(title, t, total, &expected);
    }
    fn invariants(&mut self, title: &str, t: &Tally) {
        for (name, n) in &t.broken {
            self.row(title, name, 0, "0 次违反", &format!("{n} 次"), "", *n == 0);
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn row(&mut self, title: &str, key: &str, n: u64, want: &str, got: &str, detail: &str, ok: bool) {
        self.failed += !ok as u64;
        let n = if n == 0 { "—".into() } else { n.to_string() };
        let mark = if ok { "通过" } else { "**不通过**" };
        writeln!(self.text, "| {title} | {key} | {n} | {want} | {got} | {detail} | {mark} |").unwrap();
    }
}

fn card(id: u32) -> Card {
    Card::new(id, Suit::ALL[id as usize % 4], 2 + (id % 13) as u8)
}
/// 干净的商店，钱足够多
fn shop() -> State {
    let mut s = State::new(&mut Fast(0));
    s.phase = Phase::Shop;
    s.dollars = 1_000_000;
    s.deck.truncate(8);
    s
}
/// 只剩一张手牌，随便出一手就赢
fn last_hand(ante: i32, slot: Slot) -> State {
    let mut s = State::new(&mut Fast(0));
    (s.phase, s.ante, s.next_blind) = (Phase::Hand, ante, slot);
    s.blind = Some(BlindState::new(s.upcoming(slot)));
    s.boss = Blind::TheHook;
    s.deck.clear();
    s.hand = vec![card(1)];
    s.target = 1.0;
    s.skip_tags = [TagKind::Handy; 2];
    s
}

fn pack(vouchers: &[Voucher], consumables: &[Consumable], b: Booster) -> State {
    let mut s = shop();
    for v in vouchers {
        s.redeem(*v, &mut Fast(0));
    }
    for c in consumables {
        s.in_play |= 1 << c.index();
        s.consumables.push(*c);
    }
    s.shop_packs = vec![Offer::new(b)];
    s
}
fn open(template: &State, rng: &mut Fast) -> State {
    let mut s = template.clone();
    s.step(Action::OpenPack(0), rng).unwrap();
    s
}
fn use_in_hand(c: Spectral, targets: Targets) -> impl Fn(&mut Fast) -> State + Sync {
    let mut template = State::new(&mut Fast(0));
    template.phase = Phase::Hand;
    template.blind = Some(BlindState::new(Blind::SmallBlind));
    template.hand = (0..2).map(card).collect();
    template.deck.clear();
    template.consumables = vec![Consumable::Spectral(c)];
    move |rng| {
        let mut s = template.clone();
        s.step(Action::UseConsumable { slot: 0, targets }, rng).unwrap();
        s
    }
}

fn single_events(r: &mut Report, n: u64, jobs: u64) {
    use Voucher::*;
    // ---- 商店单卡
    for (seed, title, vouchers, tarot) in [
        (1, "商店单卡", vec![], 1.0 / 2.0),
        (2, "买了 Tarot Merchant", vec![TarotMerchant], 9.6 / 13.6),
        (3, "买了 Tarot Tycoon", vec![TarotMerchant, TarotTycoon], 32.0 / 36.0),
    ] {
        let mut template = shop();
        vouchers.iter().for_each(|&v| template.redeem(v, &mut Fast(0)));
        let t = sample(jobs, n / 2, seed, |rng, t| {
            let mut s = template.clone();
            s.shop.clear();
            s.step(Action::Reroll, rng).unwrap();
            t.many("单卡", s.shop.len() as u64);
            for o in &s.shop {
                t.add(match o.item {
                    Item::Consumable(Consumable::Tarot(_)) => "塔罗牌",
                    Item::Consumable(Consumable::Planet(_)) => "星球牌",
                    _ => "其他",
                });
            }
            t.never("同一商店没有重复的牌", s.shop[0].item != s.shop[1].item);
        });
        r.check(title, &t, "单卡", &[("塔罗牌", tarot), ("星球牌", 1.0 - tarot), ("其他", 0.0)]);
        r.invariants(title, &t);
    }

    // ---- 卡包种类。幻灵包只占 4.74%，要多抽才够数
    let template = last_hand(1, Slot::Small);
    let t = sample(jobs, (n as f64 / 0.0474 / 2.0 * 1.002) as u64, 4, |rng, t| {
        let mut s = template.clone();
        s.step(Action::Play(1), rng).unwrap();
        for o in &s.shop_packs {
            let kind = BOOSTER_KIND[o.item as usize];
            let kind_name = match kind {
                BoosterKind::Arcana => "塔罗包",
                BoosterKind::Celestial => "星球包",
                BoosterKind::Standard => "标准包",
                BoosterKind::Spectral => "幻灵包",
                BoosterKind::Buffoon => "小丑包",
            };
            t.add("卡包");
            t.add(kind_name);
            let key = o.item.key();
            let size = if key.contains("mega") { 2 } else { key.contains("jumbo") as usize };
            const SIZES: [[&str; 3]; 2] =
                [["普通", "巨型", "超级"], ["普通幻灵包", "巨型幻灵包", "超级幻灵包"]];
            let spectral = kind == BoosterKind::Spectral;
            t.add(SIZES[spectral as usize][size]);
            if !spectral {
                t.add("前三类卡包");
            }
        }
    });
    // 权重：前三类各 4+2+0.5，幻灵 0.6+0.3+0.07
    let all = 3.0 * 6.5 + 0.97;
    let kinds = [("塔罗包", 6.5 / all), ("星球包", 6.5 / all), ("标准包", 6.5 / all), ("幻灵包", 0.97 / all), ("小丑包", 0.0)];
    r.check("卡包种类", &t, "卡包", &kinds);
    r.check("前三类卡包的大小", &t, "前三类卡包", &[("普通", 4.0 / 6.5), ("巨型", 2.0 / 6.5), ("超级", 0.5 / 6.5)]);
    r.check("幻灵包的大小", &t, "幻灵包", &[("普通幻灵包", 0.6 / 0.97), ("巨型幻灵包", 0.3 / 0.97), ("超级幻灵包", 0.07 / 0.97)]);

    // ---- 卡包内容
    let held = [Consumable::Tarot(Tarot::Death), Consumable::Tarot(Tarot::TheHermit)];
    for (seed, title, b, held) in [
        (5, "星球包", Booster::CelestialMega1, vec![]),
        (6, "幻灵包", Booster::SpectralMega1, vec![]),
        (7, "塔罗包，槽位已有 2 张塔罗牌", Booster::ArcanaMega1, held.to_vec()),
    ] {
        let template = pack(&[], &held, b);
        let t = sample(jobs, n, seed, |rng, t| {
            let s = open(&template, rng);
            t.add("包");
            t.many("单张", s.pack.len() as u64);
            let mut seen = 0u64;
            for (i, item) in s.pack.iter().enumerate() {
                let Item::Consumable(c) = item else { unreachable!() };
                if i == 0 {
                    t.add(match c {
                        Consumable::Tarot(_) => c.key(),
                        Consumable::Planet(_) => c.key(),
                        Consumable::Spectral(_) => c.key(),
                    });
                }
                if *c == Consumable::Spectral(Spectral::BlackHole) {
                    t.add("Black Hole");
                }
                t.never("包内没有重复", seen >> c.index() & 1 == 0);
                t.never("槽位里已有的牌不再出现", !held.contains(c));
                seen |= 1 << c.index();
            }
        });
        r.invariants(title, &t);
        r.check(title, &t, "单张", &[("Black Hole", 0.0)]);
        // 第一张在可用的牌里均匀：星球 9 种（另 3 种没打出过），塔罗 21 种去掉已有 2 种，幻灵 15 种
        let count = match b {
            Booster::CelestialMega1 => 9,
            Booster::ArcanaMega1 => 19,
            _ => 15,
        };
        r.uniform(&format!("{title}的第一张"), &t, "包", "c_", count);
    }
    let template = pack(&[], &[], Booster::StandardMega1);
    let t = sample(jobs, n / 5, 8, |rng, t| {
        for item in open(&template, rng).pack {
            let Item::Card(c) = item else { unreachable!() };
            t.add("单张");
            if let Some(e) = c.enhancement {
                t.add("带强化");
                t.add(e.key());
            }
            match c.edition {
                Some(Edition::Foil) => t.add("闪箔"),
                Some(Edition::Holo) => t.add("镭射"),
                Some(Edition::Polychrome) => t.add("多彩"),
                None => {}
            }
            if let Some(s) = c.seal {
                t.add("带蜡封");
                t.add(["蜡封 金", "蜡封 红", "蜡封 蓝", "蜡封 紫"][s as usize]);
            }
        }
    });
    let title = "标准包单张";
    r.check(title, &t, "单张", &[("带强化", 0.4), ("闪箔", 0.04), ("镭射", 0.028), ("多彩", 0.012), ("带蜡封", 0.2)]);
    r.only(title, &t, "m_", 8);
    let enhancements: Vec<_> = Enhancement::ALL.iter().map(|e| (e.key(), 0.05)).collect();
    r.check(title, &t, "单张", &enhancements);
    r.check(title, &t, "单张", &["蜡封 金", "蜡封 红", "蜡封 蓝", "蜡封 紫"].map(|k| (k, 0.05)));

    // ---- 计分里的概率
    let play = |cards: &[Card], rng: &mut Fast| {
        let (mut levels, mut blind, mut dollars) = (Levels::default(), BlindState::new(Blind::SmallBlind), 0);
        let table = Table { levels: &mut levels, blind: &mut blind, dollars: &mut dollars };
        let s = score(cards, &[], &[], HandKind::HighCard, table, rng);
        (s.mult, s.shattered.count_ones() as u64, dollars)
    };
    let plain = play(&[card(5)], &mut Fast(0)).0;
    let glass: Vec<Card> = (0..5).map(|i| Card { rank: 9, enhancement: Some(Enhancement::Glass), ..card(i) }).collect();
    let lucky = [Card { enhancement: Some(Enhancement::Lucky), ..card(5) }];
    let t = sample(jobs, n / 5, 9, |rng, t| {
        t.many("计分的玻璃牌", 5);
        t.many("碎裂", play(&glass, rng).1);
    });
    r.check("玻璃牌", &t, "计分的玻璃牌", &[("碎裂", 0.25)]);
    let t = sample(jobs, n, 10, |rng, t| {
        let (mult, _, dollars) = play(&lucky, rng);
        t.add("计分的幸运牌");
        let (a, b) = (mult == plain + 20.0, dollars == 20);
        t.never("幸运牌只有加 20 倍率和得 $20 两种奖励", (a || mult == plain) && (b || dollars == 0));
        for (hit, key) in [(a, "加 20 倍率"), (b, "得 $20"), (a && b, "两种同时")] {
            if hit {
                t.add(key);
            }
        }
    });
    r.check("幸运牌", &t, "计分的幸运牌", &[("加 20 倍率", 0.2), ("得 $20", 1.0 / 15.0), ("两种同时", 0.2 / 15.0)]);
    r.invariants("幸运牌", &t);

    // ---- The Wheel
    let mut template = State::new(&mut Fast(0));
    (template.boss, template.next_blind) = (Blind::TheWheel, Slot::Boss);
    template.deck.truncate(8);
    let t = sample(jobs, n / 8, 11, |rng, t| {
        let mut s = template.clone();
        s.step(Action::PlayBlind, rng).unwrap();
        t.many("抽到的牌", s.hand.len() as u64);
        t.many("背面朝下", s.hand.iter().filter(|c| c.face_down).count() as u64);
    });
    r.check("The Wheel", &t, "抽到的牌", &[("背面朝下", 1.0 / 7.0)]);

    // ---- 幻灵牌
    let aura = use_in_hand(Spectral::Aura, Targets::Set(1));
    let t = sample(jobs, n, 12, |rng, t| {
        t.add("使用");
        t.add(match aura(rng).hand[0].edition {
            Some(Edition::Foil) => "闪箔",
            Some(Edition::Holo) => "镭射",
            Some(Edition::Polychrome) => "多彩",
            None => "没有版本",
        });
    });
    r.check("Aura", &t, "使用", &[("闪箔", 0.5), ("镭射", 0.35), ("多彩", 0.15), ("没有版本", 0.0)]);
    let sigil = use_in_hand(Spectral::Sigil, Targets::None);
    let t = sample(jobs, n, 13, |rng, t| {
        t.add("使用");
        t.add(["花色 黑桃", "花色 红桃", "花色 梅花", "花色 方片"][sigil(rng).hand[0].suit as usize]);
    });
    r.uniform("Sigil", &t, "使用", "花色 ", 4);
    let ouija = use_in_hand(Spectral::Ouija, Targets::None);
    let names: Vec<String> = (0..15).map(|r| format!("点数 {r}")).collect();
    let t = sample(jobs, n, 14, |rng, t| {
        t.add("使用");
        t.add(&names[ouija(rng).hand[0].rank as usize]);
    });
    r.uniform("Ouija", &t, "使用", "点数 ", 13);

    // ---- 开局和换底注
    let t = sample(jobs, n, 15, |rng, t| {
        let s = State::new(rng);
        t.add("开局");
        t.add(s.skip_tags[0].key());
        t.add(s.voucher.unwrap().key());
        t.add(s.boss.key());
        t.never("第一张优惠券都是一级券", VOUCHER_REQUIRES[s.voucher.unwrap() as usize].is_none());
    });
    r.uniform("底注 1 的标签", &t, "开局", "tag_", 10);
    r.uniform("第一张优惠券", &t, "开局", "v_", 16);
    r.uniform("底注 1 的第一个 Boss", &t, "开局", "bl_", 8);
    r.invariants("开局", &t);
    for (seed, title, ante, tags) in [(16, "底注 2", 1, true), (17, "底注 8", 7, false)] {
        let mut template = last_hand(ante, Slot::Boss);
        // 已有 Overstock 和 Overstock Plus 以外的二级券都不该出现
        template.vouchers = 1 << Overstock as u32;
        let t = sample(jobs, n, seed, |rng, t| {
            let mut s = template.clone();
            s.step(Action::Play(1), rng).unwrap();
            t.add("换底注");
            let v = s.voucher.unwrap();
            t.never("二级券需要先有一级券", v == OverstockPlus || VOUCHER_REQUIRES[v as usize].is_none());
            t.never("已有的优惠券不再出现", v != Overstock);
            t.add(v.key());
            if tags { t.add(s.skip_tags[0].key()) } else { t.add(s.boss.key()) }
        });
        r.invariants(title, &t);
        r.uniform(&format!("{title}的优惠券，已有 Overstock"), &t, "换底注", "v_", 16);
        if tags {
            r.uniform("底注 2 的标签", &t, "换底注", "tag_", 16);
        } else {
            r.uniform("第八底注的 Boss", &t, "换底注", "bl_", 2);
        }
    }
    // Boss 不重复：连续打完七个底注
    let template = last_hand(1, Slot::Boss);
    let t = sample(jobs, n / 7, 18, |rng, t| {
        let mut s = State::new(rng);
        let mut seen = 1u32 << s.boss as u32;
        for ante in 1..7 {
            let (boss, used) = (s.boss, s.bosses_used);
            s = State { ante, boss, bosses_used: used, ..template.clone() };
            s.step(Action::Play(1), rng).unwrap();
            t.never("前七个底注的 Boss 不重复", seen >> s.boss as u32 & 1 == 0);
            seen |= 1 << s.boss as u32;
        }
    });
    r.invariants("Boss", &t);
}

// ---------------------------------------------------------------- 整局统计

/// 固定策略，只看能看到的东西：出当前牌型最大的一手，太小就弃牌，商店里能买就买
fn decide(s: &State) -> Action {
    let hand = &s.hand;
    match s.phase {
        Phase::BlindSelect => Action::PlayBlind,
        Phase::Hand => {
            let forced = hand.iter().enumerate().filter(|(_, c)| c.forced).fold(0, |x, (i, _)| x | 1 << i);
            let n = hand.len().min(12);
            let mut best = (f64::MIN, 0u64);
            for set in 1..1u64 << n {
                if set.count_ones() > 5 || set & forced != forced {
                    continue;
                }
                let (mut buffer, mut size) = ([hand[0]; 5], 0);
                for i in balatro_engine::game::positions(set) {
                    buffer[size] = hand[i];
                    size += 1;
                }
                let cards = &buffer[..size];
                let (kind, scoring) = poker_hand(cards);
                let i = kind as usize;
                let extra = (s.levels.0[i] - 1) as f64;
                let chips: f64 =
                    (0..cards.len()).filter(|j| scoring >> j & 1 == 1).map(|j| RANK_CHIPS[cards[j].rank as usize]).sum();
                let value = (HAND_S_CHIPS[i] + extra * HAND_L_CHIPS[i] + chips) * (HAND_S_MULT[i] + extra * HAND_L_MULT[i]);
                if value > best.0 {
                    best = (value, set);
                }
            }
            if best.1 == 0 {
                return Action::Play(forced);
            }
            let enough = best.0 >= (s.target - s.chips) / s.hands_left as f64;
            if s.discards_left > 0 && !enough {
                // 弃掉不在最好一手里的牌，靠右的先弃
                let mut drop: CardSet = forced;
                for i in (0..hand.len()).rev() {
                    if drop.count_ones() < 5 && best.1 >> i & 1 == 0 {
                        drop |= 1 << i;
                    }
                }
                if drop != 0 && drop.count_ones() <= 5 {
                    return Action::Discard(drop);
                }
            }
            Action::Play(best.1)
        }
        Phase::Shop => {
            let wanted = (0..s.shop_vouchers.len() as u8)
                .map(Action::BuyVoucher)
                .chain((0..s.shop.len() as u8).map(Action::BuyAndUse))
                .chain((0..s.shop_packs.len() as u8).map(Action::OpenPack));
            wanted.into_iter().find(|&a| s.check(a).is_ok()).unwrap_or(Action::LeaveShop)
        }
        _ => {
            for (i, item) in s.pack.iter().enumerate() {
                let index = i as u8;
                let targets = match item {
                    Item::Consumable(Consumable::Tarot(Tarot::Death)) => Targets::Ordered { change: 1, copy_from: 0 },
                    // 只用加强牌的，不毁牌
                    Item::Consumable(Consumable::Tarot(Tarot::TheHangedMan)) => continue,
                    Item::Consumable(c) if c.targets().1 > 0 => Targets::Set((1 << c.targets().1) - 1),
                    _ => Targets::None,
                };
                let a = Action::PickFromPack { index, targets };
                if s.check(a).is_ok() {
                    return a;
                }
            }
            Action::SkipPack
        }
    }
}

const METRICS: [&str; 5] = ["到达的底注", "打完的回合数", "结束时的资金", "见到的幻灵包", "出牌次数"];
/// 一局的结果：各项数值，以及到达的底注（9 表示通关）
fn whole_game(scale: f64, rng: &mut impl Rng) -> ([f64; 5], usize) {
    let mut s = State::new(rng);
    s.score_scale = scale;
    let mut spectral = 0;
    while !s.phase.is_over() {
        let before = s.phase;
        s.step(decide(&s), rng).unwrap();
        if s.phase == Phase::Shop && before == Phase::Hand {
            spectral += s.shop_packs.iter().filter(|o| BOOSTER_KIND[o.item as usize] == BoosterKind::Spectral).count();
        }
    }
    let reached = if s.phase == Phase::Won { 9 } else { s.ante.clamp(1, 8) as usize };
    let m = [reached as f64, s.round as f64, s.dollars as f64, spectral as f64, s.total_hands_played as f64];
    (m, reached)
}
#[derive(Default)]
struct Games {
    n: f64,
    sum: [f64; 5],
    squares: [f64; 5],
    reached: [f64; 10],
}
fn play_games(jobs: u64, games: u64, scale: f64, original: bool) -> Games {
    let mut total = Games::default();
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..jobs)
            .map(|j| {
                scope.spawn(move || {
                    let mut g = Games::default();
                    let mut rng = Fast((98 << 48) + (j << 40) + ((original as u64) << 39));
                    for _ in 0..games.div_ceil(jobs) {
                        let (m, reached) = if original {
                            let mut pick = Gen(Fast((rng.roll("") * 2f64.powi(53)) as u64));
                            let letters = b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";
                            let seed: String = (0..8).map(|_| pick.one(letters) as char).collect();
                            whole_game(scale, &mut Streams::new(&seed))
                        } else {
                            whole_game(scale, &mut rng)
                        };
                        g.n += 1.0;
                        g.reached[reached] += 1.0;
                        for (i, x) in m.into_iter().enumerate() {
                            g.sum[i] += x;
                            g.squares[i] += x * x;
                        }
                    }
                    g
                })
            })
            .collect();
        for t in threads {
            let g = t.join().unwrap();
            total.n += g.n;
            (0..5).for_each(|i| (total.sum[i], total.squares[i]) = (total.sum[i] + g.sum[i], total.squares[i] + g.squares[i]));
            (0..10).for_each(|i| total.reached[i] += g.reached[i]);
        }
    });
    total
}
/// 判定线（PLAN 没有规定，动手前定下）：两边差值的 99.9% 置信区间，
/// 平均值要在 ±2% 以内，“至少到达某个底注”的比例要在 ±0.5 个百分点以内
fn whole_games(r: &mut Report, games: u64, jobs: u64) {
    // 0.05 倍时资金的波动大，100 万局的置信区间本身就有 ±1.6%，判不了 2%，所以多打几倍
    for (scale, times) in [(1.0, 1), (0.25, 1), (0.05, 4)] {
        let games = games * times;
        let (fast, original) = (play_games(jobs, games, scale, false), play_games(jobs, games, scale, true));
        let title = format!("目标分 {scale} 倍");
        let n = fast.n as u64;
        for (i, name) in METRICS.iter().enumerate() {
            let stats = |g: &Games| {
                let mean = g.sum[i] / g.n;
                (mean, (g.squares[i] / g.n - mean * mean) / g.n)
            };
            let ((a, va), (b, vb)) = (stats(&fast), stats(&original));
            let worst = ((a - b).abs() + Z * (va + vb).sqrt()) / b.abs();
            let detail = format!("{:+.2}%，最坏 {:.2}%", (a / b - 1.0) * 100.0, worst * 100.0);
            r.row(&title, name, n, &format!("{b:.4}"), &format!("{a:.4}"), &detail, worst <= 0.02);
        }
        for k in 2..10 {
            let share = |g: &Games| g.reached[k..].iter().sum::<f64>() / g.n;
            let (a, b) = (share(&fast), share(&original));
            let worst = (a - b).abs() + Z * ((a * (1.0 - a) + b * (1.0 - b)) / fast.n).sqrt();
            let name = if k == 9 { "通关".into() } else { format!("至少到达底注 {k}") };
            let detail = format!("最坏差 {:.3} 个百分点", worst * 100.0);
            r.row(&title, &name, n, &format!("{:.3}%", b * 100.0), &format!("{:.3}%", a * 100.0), &detail, worst <= 0.005);
        }
    }
}

/// 返回是否全部通过。报告写到 `output`
pub fn run(n: u64, games: u64, jobs: u64, output: Option<&std::path::Path>) -> bool {
    let start = Instant::now();
    let head = |last: &str| format!("| 项目 | 事件 | 次数 | {last} | 相差 | 结果 |\n|---|---|---|---|---|---|---|\n");
    let mut events = Report { text: head("理论值 | 实测"), failed: 0, minimum: n };
    single_events(&mut events, n, jobs);
    let seconds = start.elapsed().as_secs_f64();
    let mut whole = Report { text: head("原版随机数 | 快速随机数"), failed: 0, minimum: 0 };
    whole_games(&mut whole, games, jobs);
    let failed = events.failed + whole.failed;
    let text = format!(
        "# 蒙特卡洛报告\n\n由 `balatro-diff --monte-carlo` 生成，方法见 PLAN 8.2 节。证明换成训练用的快速随机数以后，概率不变。\n\n\
         - 结论：{}\n- “最坏”是 99.9% 置信区间离理论值更远的一端。\n\n\
         ## 单个事件\n\n每个事件至少 {n} 次。最坏相差不超过 2% 才算通过，概率低于 1% 的放宽到 5%。\n\n{}\n\
         ## 整局统计\n\n同一个固定策略，用两套随机数各打 {games} 局以上。PLAN 没有规定判定线，这里是运行前定的：\
         平均值最坏相差不超过 2%，到达各底注的比例最坏相差不超过 0.5 个百分点。\n\n\
         第一次运行时三档都是 100 万局，只有“目标分 0.05 倍，结束时的资金”没通过：相差 -0.61%，最坏 2.21%。\
         原因是样本不够，置信区间本身就有 ±1.6%。判定线没有改，这一档加到 4 倍局数，全部换新的随机数重跑，下面是重跑的结果。\n\n{}",
        if failed == 0 { "全部通过".into() } else { format!("{failed} 项不通过") },
        events.text,
        whole.text
    );
    match output {
        Some(path) => std::fs::write(path, &text).unwrap(),
        None => println!("{text}"),
    }
    println!("{failed} 项不通过；单个事件 {seconds:.0} 秒，合计 {:.0} 秒", start.elapsed().as_secs_f64());
    failed == 0
}
