//! Talks to the original driver, see oracle/README.md.

use crate::case::{Case, Outcome, STREAMS};
use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::rules::HandKind;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct Oracle {
    child: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
}

pub fn front(c: &Card) -> String {
    let rank = match c.rank {
        10 => "T".into(),
        11 => "J".into(),
        12 => "Q".into(),
        13 => "K".into(),
        14 => "A".into(),
        n => n.to_string(),
    };
    let suit = match c.suit {
        Suit::Spades => 'S',
        Suit::Hearts => 'H',
        Suit::Clubs => 'C',
        Suit::Diamonds => 'D',
    };
    format!("{suit}_{rank}")
}
pub fn center(c: &Card) -> &'static str {
    c.enhancement.map_or("c_base", |e| e.key())
}
pub fn edition(c: &Card) -> Option<&'static str> {
    c.edition.map(|e| match e {
        Edition::Foil => "foil",
        Edition::Holo => "holo",
        Edition::Polychrome => "polychrome",
    })
}
fn join<T: ToString>(items: impl Iterator<Item = T>) -> String {
    let list: Vec<_> = items.map(|x| x.to_string()).collect();
    if list.is_empty() { "-".into() } else { list.join(",") }
}
fn split<T: std::str::FromStr>(text: &str) -> Vec<T> {
    if text == "-" { vec![] } else { text.split(',').map(|x| x.parse().ok().unwrap()).collect() }
}
fn used_hands(bits: u16) -> impl Iterator<Item = HandKind> {
    HandKind::ALL.into_iter().filter(move |&h| bits >> h as u16 & 1 == 1)
}

/// One input line for score_batch
fn encode(c: &Case) -> String {
    let cards = |list: &[Card]| {
        join(list.iter().map(|c| {
            let (e, s) = (edition(c).unwrap_or("-"), c.seal.map_or("-", |s| s.key()));
            format!("{}:{}:{}:{e}:{s}:{}", c.id, front(c), center(c), c.played_this_ante as u8)
        }))
    };
    format!(
        "{} {} {} {} {} {} {} {} {} {} {}\n",
        c.seed,
        c.blind.blind.key(),
        c.dollars,
        c.most_played as u8 + 1,
        c.observatory as u8,
        join(c.levels.0.iter()),
        join(used_hands(c.blind.eye_used).map(|h| h as u8 + 1)),
        join(c.blind.mouth_hand.iter().map(|&h| h as u8 + 1)),
        join(c.planets.iter().map(|p| p.key())),
        cards(&c.played),
        cards(&c.held),
    )
}
fn decode(line: &str) -> Outcome {
    let f: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(f.len(), 12, "unexpected reply from the original driver: {line}");
    let number = |i: usize| f[i].parse::<f64>().unwrap();
    Outcome {
        hand: HandKind::ALL[f[0].parse::<usize>().unwrap() - 1],
        chips: number(1),
        mult: number(2),
        total: number(3),
        dollars: number(4) as i64,
        level: f[5].parse().unwrap(),
        hooked: split(f[6]),
        shattered: split(f[7]),
        streams: std::array::from_fn(|i| f[8 + i].parse().ok()),
    }
}

impl Oracle {
    pub fn new(root: &Path) -> Self {
        let mut child = Command::new(root.join("oracle/luajit"))
            .arg(root.join("oracle/driver.lua"))
            .arg(root.join("vendor/balatro_src"))
            .arg(root.join("tables"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("could not start the original driver");
        let input = BufWriter::new(child.stdin.take().unwrap());
        let output = BufReader::new(child.stdout.take().unwrap());
        Self { child, input, output }
    }
    fn line(&mut self) -> String {
        let mut line = String::new();
        self.output.read_line(&mut line).unwrap();
        assert!(!line.is_empty(), "the original driver exited early: {:?}", self.child.wait());
        line
    }
    /// Sends one command and returns the reply as it is
    pub fn request(&mut self, command: &Value) -> Value {
        writeln!(self.input, "{command}").unwrap();
        self.input.flush().unwrap();
        serde_json::from_str(&self.line()).unwrap()
    }
    fn send(&mut self, command: Value) -> Value {
        let reply = self.request(&command);
        assert_eq!(reply["ok"], true, "{command} → {reply}");
        reply
    }
    fn start_first_hand(&mut self) {
        self.send(json!({"cmd": "start", "seed": "BBBBBBB", "quiet": true}));
        self.send(json!({"cmd": "step", "action": "play_blind", "quiet": true}));
    }

    /// Calls the original scoring functions directly, without animations. The process ends afterwards
    pub fn score_batch(mut self, cases: impl Iterator<Item = Case> + Send + Clone, mut each: impl FnMut(Case, Outcome)) {
        self.start_first_hand();
        let Self { mut child, mut input, output } = self;
        let to_send = cases.clone();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                writeln!(input, "{}", json!({"cmd": "score_batch"})).unwrap();
                for case in to_send {
                    input.write_all(encode(&case).as_bytes()).unwrap();
                }
                writeln!(input).unwrap();
                input.flush().unwrap();
            });
            let mut lines = output.lines();
            for case in cases {
                let line = lines.next().expect("the original driver returned too few lines").unwrap();
                each(case, decode(&line));
            }
            assert!(lines.next().is_none(), "the original driver returned too many lines");
        });
        assert!(child.wait().unwrap().success());
    }

    /// Sets up the position and goes through the whole process of playing the hand. Values that cannot be read (chips, mult, discarded positions) are filled in from the simulator and not compared
    pub fn play(&mut self, c: &Case, ours: &Outcome) -> Outcome {
        self.start_first_hand();
        let card = |c: &Card| {
            json!({"card": front(c), "center": center(c), "edition": edition(c),
                "seal": c.seal.map(|s| s.key()), "played_this_ante": c.played_this_ante})
        };
        // the original numbers the cards in the order they are placed, so the caller has to renumber the case in that order first
        let hand: Vec<_> = c.played.iter().chain(&c.held).map(card).collect();
        let mut levels = serde_json::Map::new();
        for h in HandKind::ALL {
            levels.insert(h.key().into(), c.levels.0[h as usize].into());
        }
        let used: Vec<_> = used_hands(c.blind.eye_used).map(|h| h.key()).collect();
        let mut state = json!({
            "hand": hand, "deck": [{"card": "C_2"}, {"card": "C_3"}], "blind": c.blind.blind.key(),
            "blind_chips": 1e300, "hands_left": 3, "chips": 0, "dollars": c.dollars, "levels": levels, "seed": c.seed,
            "most_played": c.most_played.key(),
            "consumables": c.planets.iter().map(|p| p.key()).collect::<Vec<_>>(),
            "vouchers": if c.observatory { vec!["v_observatory"] } else { vec![] },
        });
        if !used.is_empty() {
            state["eye_used"] = json!(used);
        }
        if let Some(h) = c.blind.mouth_hand {
            state["mouth_hand"] = json!(h.key());
        }
        let before = self.send(json!({"cmd": "set_state", "state": state}));
        for (theirs, card) in before["state"]["hand"].as_array().unwrap().iter().zip(c.played.iter().chain(&c.held)) {
            assert_eq!(theirs["debuff"], card.debuffed, "debuff differs: {card:?} {:?}", c.blind.blind);
        }
        let positions: Vec<_> = (1..=c.played.len()).collect();
        let reply = self.send(json!({"cmd": "step", "action": "play", "cards": positions}));
        let s = &reply["state"];
        let hand = HandKind::ALL.into_iter().find(|h| s["last_hand"] == h.key()).unwrap();
        // a broken card is no longer in any area; the played cards have consecutive creation numbers
        let first = before["state"]["hand"][0]["id"].as_u64().unwrap();
        let alive: Vec<u64> = ["hand", "deck", "discard"]
            .iter()
            .flat_map(|area| s[area].as_array().unwrap())
            .map(|c| c["id"].as_u64().unwrap())
            .collect();
        Outcome {
            hand,
            total: s["chips"].as_f64().unwrap(),
            dollars: s["dollars"].as_i64().unwrap(),
            level: s["hands"][hand.key()]["level"].as_u64().unwrap() as u32,
            shattered: (0..c.played.len()).filter(|&i| !alive.contains(&(first + i as u64))).collect(),
            streams: STREAMS.map(|k| s["streams"][k].as_f64()),
            ..ours.clone()
        }
    }
}
