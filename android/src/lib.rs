//! Mortal 安卓 JNI 桥接库。
//!
//! 把 libriichi 的步进式规则引擎（`Board`/`BoardState`）、观测编码
//! （`PlayerState::encode_obs`）和动作解码暴露给 Kotlin。Kotlin 侧负责：
//! 人类触摸输入、PyTorch Mobile 模型推理、guard/TTA，以及 UI 渲染。
//!
//! 对局循环（Kotlin 驱动）：
//!   nativeInit(seed) -> 循环 { nativePoll; 对每个可动的玩家取 obs/mask、
//!   算动作、nativeAct; } 直到 poll 返回结束。
//!
//! 动作空间（模型实际输出的下标，见 libriichi/src/state/obs_repr.rs 的 mask）：
//!   0..=33 切牌(tile id)、41 碰、42 杠、43 和、45/其它 过。
//!   本 fork 无立直/吃/流局。杠的选牌用单独的 at_kan_select 观测（tile 0..=33）。

use std::collections::HashMap;
use std::sync::OnceLock;

use jni::objects::{JIntArray, JObject};
use jni::sys::{jboolean, jfloat, jfloatArray, jint, jintArray, jlong, jstring};
use jni::JNIEnv;
use parking_lot::Mutex;

use riichi::arena::{Board, BoardState, Poll};
use riichi::consts::{ACTION_SPACE, OBS_VERSION, obs_shape};
use riichi::mjai::{Event, EventExt};
use riichi::state::PlayerState;
use riichi::tile::Tile;

/// 一个对局（hanchan）的可变状态。
struct Game {
    board: BoardState,
    last_reactions: [EventExt; 4],
    seed: (u64, u64),
    kyoku: u8,
    honba: u8,
    kyotaku: u8,
    scores: [i32; 4],
    kyoku_started: bool,
    ended: bool,
}

static GAMES: OnceLock<Mutex<HashMap<u64, Game>>> = OnceLock::new();
static NEXT_HANDLE: OnceLock<Mutex<u64>> = OnceLock::new();

fn games() -> &'static Mutex<HashMap<u64, Game>> {
    GAMES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn alloc_handle() -> u64 {
    let mut n = NEXT_HANDLE.get_or_init(|| Mutex::new(1)).lock();
    let h = *n;
    *n += 1;
    h
}

/// 从动作下标构造 Event（复刻 `agent/mortal.rs::get_reaction` 的映射）。
/// `kan_tile` 用于杠的选牌（0..=33），非杠时忽略。
fn action_to_event(
    action: usize,
    actor: u8,
    state: &PlayerState,
    kan_tile: Option<u8>,
) -> anyhow::Result<Event> {
    let cans = state.last_cans();
    let ev = match action {
        0..=33 => {
            let pai = Tile::new_unchecked(action as u8);
            let tsumogiri = state.last_self_tsumo().is_some_and(|t| t == pai);
            Event::Dahai {
                actor,
                pai,
                tsumogiri,
            }
        }
        41 => {
            let pai = state.last_kawa_tile().expect("pon 但无牌河牌");
            Event::Pon {
                actor,
                target: cans.target_actor,
                pai,
                consumed: [pai; 2],
            }
        }
        42 => {
            // 杠：优先用 Kotlin 传进来的选牌，否则取第一个候选。
            let ankan = state.ankan_candidates();
            let kakan = state.kakan_candidates();
            let tile = match kan_tile {
                Some(t) => {
                    let t = Tile::new_unchecked(t);
                    if !(ankan.contains(&t) || kakan.contains(&t)) {
                        anyhow::bail!("杠选牌不在候选中");
                    }
                    t
                }
                None => {
                    if cans.can_daiminkan {
                        state.last_kawa_tile().expect("大明杠但无牌河牌")
                    } else if cans.can_ankan {
                        ankan[0]
                    } else {
                        kakan[0]
                    }
                }
            };
            if cans.can_daiminkan {
                Event::Daiminkan {
                    actor,
                    target: cans.target_actor,
                    pai: tile,
                    consumed: [tile; 3],
                }
            } else if cans.can_ankan && ankan.contains(&tile) {
                Event::Ankan {
                    actor,
                    consumed: [tile; 4],
                }
            } else {
                Event::Kakan {
                    actor,
                    pai: tile,
                    consumed: [tile; 3],
                }
            }
        }
        43 => Event::Hora {
            actor,
            target: cans.target_actor,
            deltas: None,
            ura_markers: None,
        },
        _ => Event::None,
    };
    Ok(ev)
}

/// 让对局推进到下一个决策点（或结束）。返回 0=进行中、1=已结束。
fn poll(game: &mut Game) -> anyhow::Result<bool> {
    if game.ended {
        return Ok(true);
    }
    if !game.kyoku_started {
        let mut board = Board {
            kyoku: game.kyoku,
            honba: game.honba,
            kyotaku: game.kyotaku,
            scores: game.scores,
            ..Default::default()
        };
        board.init_from_seed(game.seed);
        game.board = board.into_state();
        game.kyoku_started = true;
    }

    let reactions = std::mem::take(&mut game.last_reactions);
    match game.board.poll(reactions)? {
        Poll::InGame => Ok(false),
        Poll::End => {
            game.kyoku_started = false;
            let result = game.board.end();
            game.scores = result.scores;
            game.ended = true;
            Ok(true)
        }
    }
}

// 包名/类名待定，先按 `com.mortal.engine.NativeBridge` 生成符号。
// 若 Kotlin 类名不同，改这里的 `Java_com_mortal_engine_NativeBridge_` 前缀即可。

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeInit(
    mut env: JNIEnv,
    _class: JObject,
    seed1: jlong,
    seed2: jlong,
) -> jlong {
    let handle = alloc_handle();
    let mut game = Game {
        board: BoardState::default(),
        last_reactions: Default::default(),
        seed: (seed1 as u64, seed2 as u64),
        kyoku: 0,
        honba: 0,
        kyotaku: 0,
        scores: [25000; 4],
        kyoku_started: false,
        ended: false,
    };
    if let Err(e) = poll(&mut game) {
        let _ = env.throw_new("java/lang/RuntimeException", e.to_string());
        return 0;
    }
    games().lock().insert(handle, game);
    handle as jlong
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativePoll(
    mut env: JNIEnv,
    _class: JObject,
    handle: jlong,
) -> jint {
    let mut g = games().lock();
    let Some(game) = g.get_mut(&(handle as u64)) else {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "invalid handle");
        return -1;
    };
    match poll(game) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(e) => {
            let _ = env.throw_new("java/lang/RuntimeException", e.to_string());
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeCanAct(
    mut env: JNIEnv,
    _class: JObject,
    handle: jlong,
    player: jint,
) -> jboolean {
    let g = games().lock();
    let Some(game) = g.get(&(handle as u64)) else {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "invalid handle");
        return 0;
    };
    let ctx = game.board.agent_context();
    let state = &ctx.player_states[player as usize];
    state.last_cans().can_act() as jboolean
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeObs(
    mut env: JNIEnv,
    _class: JObject,
    handle: jlong,
    player: jint,
    at_kan_select: jboolean,
) -> jfloatArray {
    let g = games().lock();
    let Some(game) = g.get(&(handle as u64)) else {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "invalid handle");
        return std::ptr::null_mut();
    };
    let ctx = game.board.agent_context();
    let state = &ctx.player_states[player as usize];
    let (obs, _) = state.encode_obs(OBS_VERSION, at_kan_select != 0);
    let (rows, cols) = obs_shape(OBS_VERSION);
    let flat: Vec<jfloat> = obs.iter().copied().collect();
    debug_assert_eq!(flat.len(), rows * cols);
    match env.new_float_array(flat.len() as i32) {
        Ok(arr) => {
            let _ = env.set_float_array_region(&arr, 0, &flat);
            arr.into_raw()
        }
        Err(e) => {
            let _ = env.throw_new("java/lang/RuntimeError", e.to_string());
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeMask(
    mut env: JNIEnv,
    _class: JObject,
    handle: jlong,
    player: jint,
    at_kan_select: jboolean,
) -> jfloatArray {
    let g = games().lock();
    let Some(game) = g.get(&(handle as u64)) else {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "invalid handle");
        return std::ptr::null_mut();
    };
    let ctx = game.board.agent_context();
    let state = &ctx.player_states[player as usize];
    let (_, mask) = state.encode_obs(OBS_VERSION, at_kan_select != 0);
    // mask 是 bool 数组；用 float 数组返回（1.0=合法, 0.0=非法），Kotlin 侧直接当 mask。
    let flat: Vec<jfloat> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    match env.new_float_array(ACTION_SPACE as i32) {
        Ok(arr) => {
            let _ = env.set_float_array_region(&arr, 0, &flat);
            arr.into_raw()
        }
        Err(e) => {
            let _ = env.throw_new("java/lang/RuntimeError", e.to_string());
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeAct(
    mut env: JNIEnv,
    _class: JObject,
    handle: jlong,
    player: jint,
    action: jint,
    kan_tile: jint,
) {
    let mut g = games().lock();
    let Some(game) = g.get_mut(&(handle as u64)) else {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "invalid handle");
        return;
    };
    let ctx = game.board.agent_context();
    let state = &ctx.player_states[player as usize];
    let actor = state.player_id();
    let kan_tile = if kan_tile >= 0 { Some(kan_tile as u8) } else { None };
    match action_to_event(action as usize, actor, state, kan_tile) {
        Ok(ev) => game.last_reactions[player as usize] = EventExt::no_meta(ev),
        Err(e) => {
            let _ = env.throw_new("java/lang/IllegalArgumentException", e.to_string());
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeScores(
    mut env: JNIEnv,
    _class: JObject,
    handle: jlong,
) -> jintArray {
    let g = games().lock();
    let Some(game) = g.get(&(handle as u64)) else {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "invalid handle");
        return std::ptr::null_mut();
    };
    let scores: Vec<jint> = game.scores.iter().map(|&s| s as jint).collect();
    match env.new_int_array(4) {
        Ok(arr) => {
            let _ = env.set_int_array_region(&arr, 0, &scores);
            arr.into_raw()
        }
        Err(e) => {
            let _ = env.throw_new("java/lang/RuntimeError", e.to_string());
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeDestroy(
    _env: JNIEnv,
    _class: JObject,
    handle: jlong,
) {
    games().lock().remove(&(handle as u64));
}

// 暴露版本/形状常量，Kotlin 侧据此分配缓冲，避免硬编码。
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeObsRows(
    _env: JNIEnv,
    _class: JObject,
) -> jint {
    obs_shape(OBS_VERSION).0 as jint
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeObsCols(
    _env: JNIEnv,
    _class: JObject,
) -> jint {
    obs_shape(OBS_VERSION).1 as jint
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeActionSpace(
    _env: JNIEnv,
    _class: JObject,
) -> jint {
    ACTION_SPACE as jint
}

/// 返回 `player` 视角的完整 GUI 状态 JSON（手牌/牌河/副露/候选动作/牌山余量）。
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeState(
    mut env: JNIEnv,
    _class: JObject,
    handle: jlong,
    player: jint,
) -> jstring {
    let g = games().lock();
    let Some(game) = g.get(&(handle as u64)) else {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "invalid handle");
        return std::ptr::null_mut();
    };
    let ctx = game.board.agent_context();
    let state = &ctx.player_states[player as usize];
    let json = state.gui_state_json();
    match env.new_string(json) {
        Ok(s) => s.into_raw(),
        Err(e) => {
            let _ = env.throw_new("java/lang/RuntimeError", e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// 计算 34 张牌计数的向听数（供 pon guard 使用）。`ln` = 4 - 副露数。
/// 返回 -1 表示已和牌，0 表示听牌。与 Python `libriichi.algo.shanten` 一致。
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_mortal_engine_NativeBridge_nativeShanten<'local>(
    mut env: JNIEnv<'local>,
    _class: JObject<'local>,
    counts: JIntArray<'local>,
    ln: jint,
) -> jint {
    let len = env.get_array_length(&counts).unwrap_or(0);
    if len != 34 {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "counts must be 34");
        return 0;
    }
    let mut buf = [0i32; 34];
    if env.get_int_array_region(&counts, 0, &mut buf).is_err() {
        let _ = env.throw_new("java/lang/RuntimeError", "failed to read counts");
        return 0;
    }
    let mut tiles = [0u8; 34];
    for (i, &c) in buf.iter().enumerate() {
        tiles[i] = c.clamp(0, 4) as u8;
    }
    riichi::algo::shanten::calc_all(&tiles, (ln.clamp(0, 4)) as u8) as jint
}

