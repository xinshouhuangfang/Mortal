#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Point {
    pub ron: i32,
    pub tsumo_ko: i32,
    pub tsumo_oya: i32,
}

impl Point {
    #[inline]
    #[must_use]
    pub const fn tsumo_total(self) -> i32 {
        self.tsumo_ko * 3
    }

    #[inline]
    #[must_use]
    pub const fn simple(count: i32) -> Self {
        // Local rules: a win is worth +6 and each opponent pays -2, i.e. the
        // whole scoring system uses the 6/2 scale instead of 6000/2000.
        Self {
            ron: 6 * count,
            tsumo_ko: 2 * count,
            tsumo_oya: 2 * count,
        }
    }
}
