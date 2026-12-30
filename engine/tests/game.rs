//! Checks that need no original game: invariants and the automatic order of play. The comparison with the original is in diff/.

use balatro_engine::action::Action;
use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::game::{Phase, State};
use balatro_engine::rng::{Fast, Rng, Streams};
use balatro_engine::rules::*;
use balatro_engine::score::{BlindState, Levels, Table, play_order, score};

fn one<T: Copy>(rng: &mut Fast, all: &[T]) -> T {
    all[rng.pick("", all.len()) - 1]
}

/// Plays at random to the end and checks the invariants after every step
#[test]
fn random_games_keep_invariants() {
    let (mut won, mut steps) = (0, 0);
    for seed in 0..400 {
        let mut rng = Fast(seed);
        let mut choice = Fast(seed + 1_000_000);
        let mut s = State::new(&mut rng);
        s.score_scale = [1.0, 0.01, 1e-6][seed as usize % 3];
        while !s.phase.is_over() {
            let all = s.legal_actions();
            assert!(!all.is_empty(), "seed {seed}: no legal action {s:?}");
            // there are far too many ways to play or discard, so pick the kind of action first
            let kind = std::mem::discriminant(&one(&mut choice, &all));
            let kinds: Vec<_> = all.iter().map(std::mem::discriminant).fold(vec![], |mut v, k| {
                if !v.contains(&k) {
                    v.push(k);
                }
                v
            });
            let kind = if steps % 4 == 0 { kind } else { one(&mut choice, &kinds) };
            let some: Vec<Action> = all.into_iter().filter(|a| std::mem::discriminant(a) == kind).collect();
            s.step(one(&mut choice, &some), &mut rng).unwrap();
            steps += 1;

            let mut ids: Vec<u32> = s.all_cards().map(|c| c.id).collect();
            ids.sort();
            assert!(ids.windows(2).all(|w| w[0] < w[1]), "seed {seed}: the same card appears twice");
            assert!(s.phase.is_over() || (s.hands_left >= 0 && s.discards_left >= 0));
            assert!(s.phase != Phase::Hand || (!s.hand.is_empty() && s.hands_left > 0));
            assert!(s.phase == Phase::Hand || s.phase.is_over() || s.discard.is_empty());
        }
        won += (s.phase == Phase::Won) as u32;
    }
    assert!(won > 50, "many runs should get through all eight Antes, but only {won} did");
}

/// Illegal actions return an error and change nothing
#[test]
fn illegal_actions_change_nothing() {
    let mut rng = Fast(7);
    let mut s = State::new(&mut rng);
    for a in [Action::Play(1), Action::LeaveShop, Action::SellConsumable(0), Action::RerollBoss, Action::SkipPack] {
        let before = s.clone();
        assert!(s.step(a, &mut rng).is_err(), "{a:?}");
        assert_eq!(s, before);
    }
    s.step(Action::PlayBlind, &mut rng).unwrap();
    for a in [Action::Play(0), Action::Play(0b111111), Action::Discard(1 << 8), Action::PlayBlind] {
        assert!(s.step(a, &mut rng).is_err(), "{a:?}");
    }
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![vec![]];
    }
    let shorter = permutations(n - 1);
    shorter.iter().flat_map(|p| (0..n).map(move |i| { let mut q = p.clone(); q.insert(i, n - 1); q })).collect()
}

/// The automatic order never scores less than any other order. Lucky Cards depend on luck and are left out
#[test]
fn play_order_is_best() {
    let total = |cards: &[Card]| {
        let (mut levels, mut blind, mut dollars) = (Levels::default(), BlindState::new(Blind::SmallBlind), 0);
        let table = Table { levels: &mut levels, blind: &mut blind, dollars: &mut dollars };
        score(cards, &[], &[], HandKind::HighCard, table, &mut Streams::new("A")).total()
    };
    let choices: Vec<_> = Enhancement::ALL.into_iter().filter(|&e| e != Enhancement::Lucky).collect();
    let all = permutations(5);
    let mut rng = Fast(1);
    for _ in 0..1500 {
        let cards: Vec<Card> = (0..5)
            .map(|i| Card {
                enhancement: (rng.roll("") < 0.8).then(|| one(&mut rng, &choices)),
                edition: (rng.roll("") < 0.8).then(|| one(&mut rng, &Edition::ALL)),
                seal: (rng.roll("") < 0.4).then_some(Seal::Red),
                ..Card::new(i, Suit::Spades, 14) // five of a kind, so every card scores
            })
            .collect();
        let arrange = |p: &[usize]| p.iter().map(|&i| cards[i]).collect::<Vec<_>>();
        let best = all.iter().map(|p| total(&arrange(p))).fold(0.0, f64::max);
        let ours = total(&arrange(&play_order(&cards)));
        assert!(ours >= best * (1.0 - 1e-12), "{cards:?}: {ours} < {best}");
    }
}

/// Face-down cards take no part in the sorting, so the order does not show what they are
#[test]
fn face_down_cards_keep_their_place() {
    let hidden = |e| Card { enhancement: Some(e), face_down: true, ..Card::new(0, Suit::Spades, 5) };
    let glass = Card { enhancement: Some(Enhancement::Glass), ..Card::new(1, Suit::Spades, 6) };
    let mult = Card { enhancement: Some(Enhancement::Mult), ..Card::new(2, Suit::Spades, 7) };
    for e in Enhancement::ALL {
        assert_eq!(play_order(&[glass, hidden(e), mult]), [1, 2, 0]);
    }
}
