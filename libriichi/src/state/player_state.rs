use super::action::ActionCandidate;
use super::item::{ChiPon, KawaItem, Sutehai};
use crate::hand::tiles_to_string;
use crate::must_tile;
use crate::tile::Tile;
use std::iter;

use anyhow::Result;
use derivative::Derivative;
#[cfg(feature = "pymod")]
use pyo3::prelude::*;
#[cfg(feature = "pymod")]
use pyo3::types::PyDict;
use serde_json as json;
use tinyvec::{ArrayVec, TinyVec};

/// `PlayerState` is the core of the lib, which holds all the observable game
/// state information from a specific seat's perspective with the ability to
/// identify the legal actions the specified player can make upon an incoming
/// mjai event, along with some helper functions to build an actual agent.
/// Notably, `PlayerState` encodes observation features into numpy arrays which
/// serve as inputs for deep learning model.
#[cfg_attr(feature = "pymod", pyclass)]
#[derive(Clone, Derivative)]
#[derivative(Default)]
pub struct PlayerState {
    pub(super) player_id: u8,

    /// Does not include aka.
    #[derivative(Default(value = "[0; 34]"))]
    pub(super) tehai: [u8; 34],

    /// Does not consider yakunashi, but does consider other kinds of
    /// furiten.
    #[derivative(Default(value = "[false; 34]"))]
    pub(super) waits: [bool; 34],

    #[derivative(Default(value = "[0; 34]"))]
    pub(super) dora_factor: [u8; 34],

    /// For calculating `waits` and `doras_seen`, also for SPCalculator.
    #[derivative(Default(value = "[0; 34]"))]
    pub(super) tiles_seen: [u8; 34],

    /// For SPCalculator.
    pub(super) akas_seen: [bool; 3],

    #[derivative(Default(value = "[false; 34]"))]
    pub(super) keep_shanten_discards: [bool; 34],

    #[derivative(Default(value = "[false; 34]"))]
    pub(super) next_shanten_discards: [bool; 34],

    #[derivative(Default(value = "[false; 34]"))]
    pub(super) forbidden_tiles: [bool; 34],

    /// Used for furiten check.
    #[derivative(Default(value = "[false; 34]"))]
    pub(super) discarded_tiles: [bool; 34],

    pub(super) bakaze: Tile,
    pub(super) jikaze: Tile,
    /// Counts from 0 unlike mjai.
    pub(super) kyoku: u8,
    pub(super) honba: u8,
    pub(super) kyotaku: u8,
    /// Rotated to be relative, so `scores[0]` is the score of the player.
    pub(super) scores: [i32; 4],
    pub(super) rank: u8,
    /// Relative to `player_id`.
    pub(super) oya: u8,
    /// Including 西入 sudden death.
    pub(super) is_all_last: bool,
    pub(super) dora_indicators: ArrayVec<[Tile; 5]>,

    /// 24 is the theoretical max size of kawa, however, since None is included
    /// in the kawa, in some very rare cases (about one in a million hanchans),
    /// the size can exceed 24.
    ///
    /// Reference:
    /// <https://detail.chiebukuro.yahoo.co.jp/qa/question_detail/q1020002370>
    pub(super) kawa: [TinyVec<[Option<KawaItem>; 32]>; 4],
    pub(super) last_tedashis: [Option<Sutehai>; 4],
    pub(super) riichi_sutehais: [Option<Sutehai>; 4],

    /// 本地规则：牌山 84 张（无死牌墙），理论最大摸牌数约 21 张/人，且
    /// 每杠额外补 1 张（最多 4 杠），故牌河上限取 32 以容纳极端情况。
    pub(super) kawa_overview: [ArrayVec<[Tile; 32]>; 4],
    /// GUI 显示的牌河：被副露取走的舍牌会从这里删掉（不影响 obs 用的 overview）。
    pub(super) kawa_display: [ArrayVec<[Tile; 32]>; 4],
    /// 四家当前手牌张数（按相对座位索引），仅用于 GUI 显示暗牌占位。
    pub(super) hand_counts: [u8; 4],
    pub(super) fuuro_overview: [ArrayVec<[ArrayVec<[Tile; 4]>; 4]>; 4],
    /// 每组副露的来源玩家（绝对座位号），加杠后置为 None。
    pub(super) fuuro_from: [ArrayVec<[Option<u8>; 4]>; 4],
    /// In this field all `Tile` are deaka'd.
    pub(super) ankan_overview: [ArrayVec<[Tile; 4]>; 4],

    pub(super) riichi_declared: [bool; 4],
    pub(super) riichi_accepted: [bool; 4],

    pub(super) at_turn: u8,
    pub(super) tiles_left: u8,
    pub(super) intermediate_kan: ArrayVec<[Tile; 4]>,
    pub(super) intermediate_chi_pon: Option<ChiPon>,

    pub(super) shanten: i8,

    pub(super) last_self_tsumo: Option<Tile>,
    pub(super) last_kawa_tile: Option<Tile>,
    pub(super) last_cans: ActionCandidate,

    /// Both deaka'd
    pub(super) ankan_candidates: ArrayVec<[Tile; 3]>,
    pub(super) kakan_candidates: ArrayVec<[Tile; 3]>,
    pub(super) chankan_chance: Option<()>,

    pub(super) can_w_riichi: bool,
    pub(super) is_w_riichi: bool,
    pub(super) at_rinshan: bool,
    pub(super) at_ippatsu: bool,
    pub(super) at_furiten: bool,
    pub(super) to_mark_same_cycle_furiten: Option<()>,

    /// Used for 4-kan check.
    pub(super) kans_on_board: u8,

    pub(super) is_menzen: bool,
    /// For agari calc, all deaka'd.
    pub(super) chis: ArrayVec<[u8; 4]>,
    pub(super) pons: ArrayVec<[u8; 4]>,
    pub(super) minkans: ArrayVec<[u8; 4]>,
    pub(super) ankans: ArrayVec<[u8; 4]>,

    /// Including aka, originally for agari calc usage but also encoded as a
    /// feature to the obs.
    pub(super) doras_owned: [u8; 4],
    pub(super) doras_seen: u8,

    pub(super) akas_in_hand: [bool; 3],

    /// For shanten calc.
    pub(super) tehai_len_div3: u8,

    /// Used in can_riichi, also in single-player features to get the shanten
    /// for 3n+2.
    pub(super) has_next_shanten_discard: bool,
}

#[cfg_attr(feature = "pymod", pymethods)]
impl PlayerState {
    /// Panics if `player_id` is outside of range [0, 3].
    #[cfg(feature = "pymod")]
    #[new]
    #[must_use]
    pub fn new(player_id: u8) -> Self {
        assert!(player_id < 4, "{player_id} is not in range [0, 3]");
        Self {
            player_id,
            ..Default::default()
        }
    }

    #[cfg(not(feature = "pymod"))]
    #[must_use]
    pub fn new(player_id: u8) -> Self {
        assert!(player_id < 4, "{player_id} is not in range [0, 3]");
        Self {
            player_id,
            ..Default::default()
        }
    }

    /// Returns an `ActionCandidate`.
    #[cfg(feature = "pymod")]
    #[pyo3(name = "update")]
    pub(super) fn update_json(&mut self, mjai_json: &str) -> Result<ActionCandidate> {
        let event = json::from_str(mjai_json)?;
        self.update(&event)
    }

    /// Raises an exception if the action is not valid.
    #[cfg(feature = "pymod")]
    #[pyo3(name = "validate_reaction")]
    pub(super) fn validate_reaction_json(&self, mjai_json: &str) -> Result<()> {
        let action = json::from_str(mjai_json)?;
        self.validate_reaction(&action)
    }

    /// For debug only.
    ///
    /// Return a human readable description of the current state.
    #[must_use]
    pub fn brief_info(&self) -> String {
        let waits = self
            .waits
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b)
            .map(|(i, _)| must_tile!(i))
            .collect::<Vec<_>>();

        let zipped_kawa = self.kawa[0]
            .iter()
            .chain(iter::repeat(&None))
            .zip(self.kawa[1].iter().chain(iter::repeat(&None)))
            .zip(self.kawa[2].iter().chain(iter::repeat(&None)))
            .zip(self.kawa[3].iter().chain(iter::repeat(&None)))
            .take_while(|row| !matches!(row, &(((None, None), None), None)))
            .enumerate()
            .map(|(i, (((a, b), c), d))| {
                format!(
                    "{i:2}. {}\t{}\t{}\t{}",
                    a.as_ref()
                        .map_or_else(|| "-".to_owned(), |item| item.to_string()),
                    b.as_ref()
                        .map_or_else(|| "-".to_owned(), |item| item.to_string()),
                    c.as_ref()
                        .map_or_else(|| "-".to_owned(), |item| item.to_string()),
                    d.as_ref()
                        .map_or_else(|| "-".to_owned(), |item| item.to_string()),
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        format!(
            r#"player (abs): {}
oya (rel): {}
kyoku: {}{}-{}
turn: {}
jikaze: {}
score (rel): {:?}
tehai: {}
fuuro: {:?}
ankan: {:?}
tehai len: {}
shanten: {} (actual: {})
furiten: {}
waits: {waits:?}
dora indicators: {:?}
doras owned: {:?}
doras seen: {}
action candidates: {:#?}
last self tsumo: {:?}
last kawa tile: {:?}
tiles left: {}
kawa:
{zipped_kawa}
"#,
            self.player_id,
            self.oya,
            self.bakaze,
            self.kyoku + 1,
            self.honba,
            self.at_turn,
            self.jikaze,
            self.scores,
            tiles_to_string(&self.tehai, self.akas_in_hand),
            self.fuuro_overview[0],
            self.ankan_overview[0],
            self.tehai_len_div3,
            self.shanten,
            self.real_time_shanten(),
            self.at_furiten,
            self.dora_indicators,
            self.doras_owned,
            self.doras_seen,
            self.last_cans,
            self.last_self_tsumo,
            self.last_kawa_tile,
            self.tiles_left,
        )
    }
}

impl PlayerState {
    /// Build a Python dict with the raw observable state for a GUI human
    /// agent (hand, rivers, melds, scores, legal actions, etc.).
    #[cfg(feature = "pymod")]
    pub fn gui_state_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);

        let tehai: Vec<String> = self
            .tehai
            .iter()
            .enumerate()
            .flat_map(|(idx, &count)| {
                let tile = Tile::new_unchecked(idx as u8).to_string();
                std::iter::repeat(tile).take(count as usize)
            })
            .collect();
        d.set_item("tehai", tehai)?;

        let kawa: Vec<Vec<String>> = self
            .kawa_display
            .iter()
            .map(|k| k.iter().map(|t| t.to_string()).collect())
            .collect();
        d.set_item("kawa", kawa)?;

        let fuuro: Vec<Vec<Vec<String>>> = self
            .fuuro_overview
            .iter()
            .map(|m| {
                m.iter()
                    .map(|mel| mel.iter().map(|t| t.to_string()).collect())
                    .collect()
            })
            .collect();
        d.set_item("fuuro", fuuro)?;

        let fuuro_from: Vec<Vec<Option<u8>>> = self
            .fuuro_from
            .iter()
            .map(|m| m.iter().copied().collect())
            .collect();
        d.set_item("fuuro_from", fuuro_from)?;

        d.set_item("scores", self.scores)?;
        let hand_counts: Vec<u32> = self.hand_counts.iter().map(|&c| c as u32).collect();
        d.set_item("hand_counts", hand_counts)?;
        d.set_item("last_self_tsumo", self.last_self_tsumo.map(|t| t.to_string()))?;
        d.set_item("last_kawa_tile", self.last_kawa_tile.map(|t| t.to_string()))?;
        d.set_item("kyoku", self.kyoku + 1)?;
        d.set_item("honba", self.honba)?;
        d.set_item("kyotaku", self.kyotaku)?;
        d.set_item("oya", self.oya)?;
        d.set_item("player_id", self.player_id)?;
        d.set_item("bakaze", self.bakaze.to_string())?;
        d.set_item("jikaze", self.jikaze.to_string())?;
        d.set_item("shanten", self.shanten)?;
        d.set_item("tiles_left", self.tiles_left)?;
        d.set_item("is_menzen", self.is_menzen)?;
        d.set_item("at_turn", self.at_turn)?;
        d.set_item("riichi_declared", self.riichi_declared)?;

        let cans = self.last_cans;
        let cans_dict = PyDict::new(py);
        cans_dict.set_item("can_discard", cans.can_discard)?;
        cans_dict.set_item("can_chi_low", cans.can_chi_low)?;
        cans_dict.set_item("can_chi_mid", cans.can_chi_mid)?;
        cans_dict.set_item("can_chi_high", cans.can_chi_high)?;
        cans_dict.set_item("can_pon", cans.can_pon)?;
        cans_dict.set_item("can_daiminkan", cans.can_daiminkan)?;
        cans_dict.set_item("can_kakan", cans.can_kakan)?;
        cans_dict.set_item("can_ankan", cans.can_ankan)?;
        cans_dict.set_item("can_riichi", cans.can_riichi)?;
        cans_dict.set_item("can_tsumo_agari", cans.can_tsumo_agari)?;
        cans_dict.set_item("can_ron_agari", cans.can_ron_agari)?;
        cans_dict.set_item("can_ryukyoku", cans.can_ryukyoku)?;
        cans_dict.set_item("target_actor", cans.target_actor)?;
        d.set_item("cans", cans_dict)?;

        Ok(d)
    }
}

impl PlayerState {
    /// 序列化 GUI 渲染所需的完整对局状态为 JSON（供安卓 JNI / 无 pymod 构建使用）。
    ///
    /// 所有牌以 tile id (0..=33) 返回；`last_tsumo` 无摸牌时为 `null`。
    /// 座位按绝对顺序（0=东 … 3=北）索引，本方法由东家（player_id=0）的
    /// `PlayerState` 调用，故相对==绝对，与 `gui_state_dict` 语义一致。
    #[must_use]
    pub fn gui_state_json(&self) -> String {
        let mut tehai = Vec::new();
        for (idx, &count) in self.tehai.iter().enumerate() {
            for _ in 0..count {
                tehai.push(idx as i64);
            }
        }
        let kawa: Vec<Vec<i64>> = self
            .kawa_display
            .iter()
            .map(|k| k.iter().map(|t| t.as_u8() as i64).collect())
            .collect();
        let fuuro: Vec<Vec<Vec<i64>>> = self
            .fuuro_overview
            .iter()
            .map(|m| {
                m.iter()
                    .map(|mel| mel.iter().map(|t| t.as_u8() as i64).collect())
                    .collect()
            })
            .collect();
        let fuuro_from: Vec<Vec<Option<u8>>> =
            self.fuuro_from.iter().map(|m| m.iter().copied().collect()).collect();
        let cans = &self.last_cans;
        json::json!({
            "player_id": self.player_id,
            "tehai": tehai,
            "last_tsumo": self.last_self_tsumo.map(|t| t.as_u8() as i64),
            "kawa": kawa,
            "fuuro": fuuro,
            "fuuro_from": fuuro_from,
            "hand_counts": self.hand_counts,
            "cans": {
                "can_discard": cans.can_discard,
                "can_pon": cans.can_pon,
                "can_daiminkan": cans.can_daiminkan,
                "can_kakan": cans.can_kakan,
                "can_ankan": cans.can_ankan,
                "can_tsumo_agari": cans.can_tsumo_agari,
                "can_ron_agari": cans.can_ron_agari,
                "target_actor": cans.target_actor,
            },
            "tiles_left": self.tiles_left,
            "kyoku": self.kyoku + 1,
            "honba": self.honba,
            "kyotaku": self.kyotaku,
        })
        .to_string()
    }
}
