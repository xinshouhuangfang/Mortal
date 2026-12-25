//! Rust port of tomohxx's C++ implementation of Shanten Number Calculator.
//!
//! Source: <https://github.com/tomohxx/shanten-number-calculator/>

use std::io::prelude::*;
use std::sync::LazyLock;

use flate2::read::GzDecoder;

const JIHAI_TABLE_SIZE: usize = 78_032;
const SUHAI_TABLE_SIZE: usize = 1_940_777;

static JIHAI_TABLE: LazyLock<Vec<[u8; 10]>> = LazyLock::new(|| {
    read_table(
        include_bytes!("data/shanten_jihai.bin.gz"),
        JIHAI_TABLE_SIZE,
    )
});
static SUHAI_TABLE: LazyLock<Vec<[u8; 10]>> = LazyLock::new(|| {
    read_table(
        include_bytes!("data/shanten_suhai.bin.gz"),
        SUHAI_TABLE_SIZE,
    )
});

fn read_table(gzipped: &[u8], length: usize) -> Vec<[u8; 10]> {
    let mut gz = GzDecoder::new(gzipped);
    let mut raw = vec![];
    gz.read_to_end(&mut raw).unwrap();

    let mut ret = Vec::with_capacity(length);
    let mut entry = [0; 10];
    for (i, b) in raw.into_iter().enumerate() {
        entry[i * 2 % 10] = b & 0b1111;
        entry[i * 2 % 10 + 1] = (b >> 4) & 0b1111;
        if (i + 1) % 5 == 0 {
            ret.push(entry);
        }
    }
    assert_eq!(ret.len(), length);

    ret
}

pub fn ensure_init() {
    assert_eq!(JIHAI_TABLE.len(), JIHAI_TABLE_SIZE);
    assert_eq!(SUHAI_TABLE.len(), SUHAI_TABLE_SIZE);
}

fn add_suhai(lhs: &mut [u8; 10], index: usize, m: usize) {
    let tab = SUHAI_TABLE.get(index).copied().unwrap_or_default();

    for j in (5..=(5 + m)).rev() {
        let mut sht = (lhs[j] + tab[0]).min(lhs[0] + tab[j]);
        for k in 5..j {
            sht = sht.min(lhs[k] + tab[j - k]).min(lhs[j - k] + tab[k]);
        }
        lhs[j] = sht;
    }

    for j in (0..=m).rev() {
        let mut sht = lhs[j] + tab[0];
        for k in 0..j {
            sht = sht.min(lhs[k] + tab[j - k]);
        }
        lhs[j] = sht;
    }
}

fn add_jihai(lhs: &mut [u8; 10], index: usize, m: usize) {
    let tab = JIHAI_TABLE.get(index).copied().unwrap_or_default();

    let j = m + 5;
    let mut sht = (lhs[j] + tab[0]).min(lhs[0] + tab[j]);
    for k in 5..j {
        sht = sht.min(lhs[k] + tab[j - k]).min(lhs[j - k] + tab[k]);
    }
    lhs[j] = sht;
}

fn sum_tiles(tiles: &[u8]) -> usize {
    tiles.iter().fold(0, |acc, &x| acc * 5 + x as usize)
}

/// `len_div3` must be within [0, 4].
#[must_use]
pub fn calc_normal(tiles: &[u8; 34], len_div3: u8) -> i8 {
    let len_div3 = len_div3 as usize;

    let mut ret = SUHAI_TABLE
        .get(sum_tiles(&tiles[..9]))
        .copied()
        .unwrap_or_default();
    add_suhai(&mut ret, sum_tiles(&tiles[9..2 * 9]), len_div3);
    add_suhai(&mut ret, sum_tiles(&tiles[2 * 9..3 * 9]), len_div3);
    add_jihai(&mut ret, sum_tiles(&tiles[3 * 9..]), len_div3);

    (ret[5 + len_div3] as i8) - 1
}

/// Local rules: a quad kept in hand counts as two pairs (豪华七对), so there is
/// no requirement on the number of distinct tiles.
#[must_use]
pub fn calc_chitoi(tiles: &[u8; 34]) -> i8 {
    let pairs: u8 = tiles.iter().map(|&c| c / 2).sum();
    6 - pairs as i8
}

/// Local rules: kokushi is not a winning hand, so it is not considered.
#[must_use]
pub fn calc_all(tiles: &[u8; 34], len_div3: u8) -> i8 {
    let shanten = calc_normal(tiles, len_div3);
    if shanten <= 0 || len_div3 < 4 {
        shanten
    } else {
        shanten.min(calc_chitoi(tiles))
    }
}

type Tab = [u8; 10];

fn merge(a: &Tab, b: &Tab, m: usize) -> Tab {
    let mut ret = [0; 10];
    for j in 0..=m {
        ret[j] = (0..=j).map(|k| a[k] + b[j - k]).min().unwrap();
        ret[5 + j] = merge_last(a, b, j);
    }
    ret
}

#[inline]
fn merge_last(a: &Tab, b: &Tab, m: usize) -> u8 {
    let mut ret = u8::MAX;
    for k in 0..=m {
        ret = ret.min(a[k] + b[5 + m - k]).min(a[5 + k] + b[m - k]);
    }
    ret
}

const POW5: [usize; 9] = [390_625, 78_125, 15_625, 3_125, 625, 125, 25, 5, 1];

#[inline]
fn tab_of(kind: usize, index: usize) -> &'static Tab {
    static EMPTY: Tab = [0; 10];
    if kind < 3 { SUHAI_TABLE.get(index) } else { JIHAI_TABLE.get(index) }.unwrap_or(&EMPTY)
}

/// A 3n+1 hand prepared for asking about many single-tile draws. Agrees with
/// `calc_all` but only recomputes the kind that changed.
pub struct DrawShanten<'a> {
    tiles: &'a [u8; 34],
    m: usize,
    index: [usize; 4],
    rest: [Tab; 4],
    pairs: Option<u8>,
    pub shanten: i8,
}

impl<'a> DrawShanten<'a> {
    #[must_use]
    pub fn new(tiles: &'a [u8; 34], len_div3: u8) -> Self {
        let m = len_div3 as usize;
        let index = [
            sum_tiles(&tiles[..9]),
            sum_tiles(&tiles[9..18]),
            sum_tiles(&tiles[18..27]),
            sum_tiles(&tiles[27..]),
        ];
        let t = [0, 1, 2, 3].map(|k| *tab_of(k, index[k]));
        let ab = merge(&t[0], &t[1], m);
        let cd = merge(&t[2], &t[3], m);
        let rest = [
            merge(&t[1], &cd, m),
            merge(&t[0], &cd, m),
            merge(&ab, &t[3], m),
            merge(&ab, &t[2], m),
        ];
        let pairs = (m == 4).then(|| tiles.iter().map(|&c| c / 2).sum());
        let mut shanten = merge_last(&ab, &cd, m) as i8 - 1;
        if let Some(p) = pairs && shanten > 0 {
            shanten = shanten.min(6 - p as i8);
        }
        Self { tiles, m, index, rest, pairs, shanten }
    }

    /// Shanten after drawing `tile`.
    #[inline]
    #[must_use]
    pub fn draw(&self, tile: usize) -> i8 {
        let kind = tile / 9;
        let step = if kind < 3 { POW5[tile % 9] } else { POW5[tile - 27 + 2] };
        let tab = tab_of(kind, self.index[kind] + step);
        let mut s = merge_last(&self.rest[kind], tab, self.m) as i8 - 1;
        if let Some(p) = self.pairs && s > 0 {
            s = s.min(6 - (p + self.tiles[tile] % 2) as i8);
        }
        s
    }
}

/// Shanten when only one suit (plus honors if `honors`) may be used.
#[must_use]
pub fn calc_flush(tiles: &[u8; 34], len_div3: u8, suit: usize, honors: bool) -> i8 {
    let m = len_div3 as usize;
    let a = tab_of(suit, sum_tiles(&tiles[suit * 9..suit * 9 + 9]));
    if honors {
        merge_last(a, tab_of(3, sum_tiles(&tiles[27..])), m) as i8 - 1
    } else {
        a[5 + m] as i8 - 1
    }
}

/// Shanten of an all-pungs hand (every open meld is already a pung or kan).
#[must_use]
pub fn calc_toitoi(tiles: &[u8; 34], len_div3: u8) -> i8 {
    let need = len_div3 as i8;
    let trips = (tiles.iter().filter(|&&c| c >= 3).count() as i8).min(need);
    let extra = tiles.iter().filter(|&&c| c >= 2).count() as i8 - trips;
    2 * (need - trips) - extra.min(need - trips + 1)
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::hand::hand;

    #[test]
    fn calc_3n_plus_1() {
        let tehai = hand("1111m 333p 222s 444z").unwrap();
        assert_eq!(calc_all(&tehai, 4), 1);
        let tehai = hand("147m 258p 369s 1234z").unwrap();
        assert_eq!(calc_all(&tehai, 4), 6);
        let tehai = hand("468m 33346p 7s").unwrap();
        assert_eq!(calc_all(&tehai, 3), 2);
        let tehai = hand("147m 258p 3s").unwrap();
        assert_eq!(calc_all(&tehai, 2), 4);
        let tehai = hand("4455s").unwrap();
        assert_eq!(calc_all(&tehai, 1), 0);
        let tehai = hand("7z").unwrap();
        assert_eq!(calc_all(&tehai, 0), 0);
        let tehai = hand("15559m 19p 19s 1234z").unwrap();
        assert_eq!(calc_all(&tehai, 4), 5);
        let tehai = hand("9999m 6677p 88s 355z").unwrap();
        assert_eq!(calc_all(&tehai, 4), 0);
        let tehai = hand("19m 19p 159s 123456z").unwrap();
        assert_eq!(calc_all(&tehai, 4), 6);
    }

    #[test]
    fn calc_3n_plus_2() {
        let tehai = hand("2344456m 14p 127s 2z 7p").unwrap();
        assert_eq!(calc_all(&tehai, 4), 3);
        let tehai = hand("2344456m 14p 127s 2z 5p").unwrap();
        assert_eq!(calc_all(&tehai, 4), 2);
        let tehai = hand("344455667p 1139s 9m").unwrap();
        assert_eq!(calc_all(&tehai, 4), 2);
        let tehai = hand("344455667p 1139s 9p").unwrap();
        assert_eq!(calc_all(&tehai, 4), 1);
        let tehai = hand("122334m 678p 37s 22z 5s").unwrap();
        assert_eq!(calc_all(&tehai, 4), 0);
        let tehai = hand("122334m 678p 12s 22z 4s").unwrap();
        assert_eq!(calc_all(&tehai, 4), 0);
        let tehai = hand("12223456m 78889p 2m").unwrap();
        assert_eq!(calc_all(&tehai, 4), -1);
        let tehai = hand("34778p").unwrap();
        assert_eq!(calc_all(&tehai, 1), 0);
        let tehai = hand("34s").unwrap();
        assert_eq!(calc_all(&tehai, 0), 0);
        let tehai = hand("55m").unwrap();
        assert_eq!(calc_all(&tehai, 0), -1);
    }

    #[test]
    fn local_seven_pairs() {
        let tehai = hand("1111m 5599m 22p 77s 1z").unwrap();
        assert_eq!(calc_all(&tehai, 4), 0);
        let tehai = hand("1111m 5599m 22p 77s 11z").unwrap();
        assert_eq!(calc_all(&tehai, 4), -1);
        let tehai = hand("1111m 5555p 22p 77s 11z").unwrap();
        assert_eq!(calc_all(&tehai, 4), -1);
        let tehai = hand("111m 5599m 22p 77s 11z").unwrap();
        assert_eq!(calc_all(&tehai, 4), 0);
        let tehai = hand("1155m 99m 22p 77s 1177z").unwrap();
        assert_eq!(calc_all(&tehai, 4), -1);
    }

    #[test]
    fn local_no_kokushi() {
        let tehai = hand("19m 19p 19s 12345677z").unwrap();
        assert!(calc_all(&tehai, 4) > 0);
    }

    #[test]
    fn draw_shanten_matches_calc_all() {
        use rand::prelude::*;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        for i in 0..20_000 {
            let len_div3 = (i % 5) as u8;
            // Bias towards few kinds so that good hands are covered too.
            let kinds = 34 - i % 26;
            let mut tiles = [0; 34];
            for _ in 0..len_div3 * 3 + 1 {
                loop {
                    let t = (rng.random_range(0..kinds) + i) % 34;
                    if tiles[t] < 4 {
                        tiles[t] += 1;
                        break;
                    }
                }
            }
            let calc = DrawShanten::new(&tiles, len_div3);
            assert_eq!(calc.shanten, calc_all(&tiles, len_div3));
            for t in 0..34 {
                if tiles[t] < 4 {
                    let mut next = tiles;
                    next[t] += 1;
                    assert_eq!(calc.draw(t), calc_all(&next, len_div3), "{tiles:?} {t}");
                }
            }
        }
    }

    #[test]
    fn yaku_shanten() {
        let tehai = hand("111m 222p 333s 44z 55z").unwrap();
        assert_eq!(calc_toitoi(&tehai, 4), 0);
        let tehai = hand("111m 222p 333s 444z 55z").unwrap();
        assert_eq!(calc_toitoi(&tehai, 4), -1);
        let tehai = hand("1122m 33p 44s 556677z").unwrap();
        assert_eq!(calc_toitoi(&tehai, 4), 3);
        let tehai = hand("123456789m 1122z").unwrap();
        assert_eq!(calc_flush(&tehai, 4, 0, true), 0);
        let tehai = hand("12345678999m 11z").unwrap();
        assert_eq!(calc_flush(&tehai, 4, 0, false), 2);
        assert_eq!(calc_flush(&tehai, 4, 1, true), 11);
    }
}
