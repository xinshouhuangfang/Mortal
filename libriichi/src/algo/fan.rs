//! Local-rules hand value (fan) detection.
//!
//! Scoring is additive and has no cap:
//!   base 1
//!   all pungs (对对胡)            +1
//!   honitsu (混一色, one suit + honors, including all honors) +1
//!   chinitsu (清一色, one suit, no honors)                    +2
//!   seven pairs (七对)            +2
//!   luxury seven pairs (豪华七对, a quad kept as two pairs)    +1
//!
//! Chiitoi is only valid for closed hands (no open melds / ankans).

fn suit_bit(t: usize) -> Option<u8> {
    if t < 27 {
        Some(1 << (t / 9))
    } else {
        None
    }
}

fn chiitoi(counts: &[u8; 34]) -> Option<bool> {
    let mut pairs = 0;
    let mut has_quad = false;
    for &c in counts {
        if c % 2 != 0 {
            return None;
        }
        pairs += c / 2;
        if c == 4 {
            has_quad = true;
        }
    }
    if pairs == 7 {
        Some(has_quad)
    } else {
        None
    }
}

fn all_pungs(counts: &[u8; 34], fuuro: &[Vec<u8>]) -> bool {
    for set in fuuro {
        if set.len() < 3 || !set.iter().all(|&t| t == set[0]) {
            return false;
        }
    }
    fn rec(c: &mut [u8; 34], need_pair: bool) -> bool {
        let t = match c.iter().position(|&x| x > 0) {
            Some(t) => t,
            None => return !need_pair,
        };
        if need_pair && c[t] >= 2 {
            c[t] -= 2;
            if rec(c, false) {
                c[t] += 2;
                return true;
            }
            c[t] += 2;
        }
        if c[t] >= 3 {
            c[t] -= 3;
            if rec(c, need_pair) {
                c[t] += 3;
                return true;
            }
            c[t] += 3;
        }
        false
    }
    let mut c = *counts;
    rec(&mut c, true)
}

/// Returns the fan count (>= 1) for a winning hand.
///
/// `counts` must include the winning tile (3n+2 tiles), `fuuro` are open melds
/// (pon / daiminkan / kakan, each as tile ids), `ankans` are concealed kans.
pub fn local_fan(counts: &[u8; 34], fuuro: &[Vec<u8>], ankans: &[u8]) -> i32 {
    let closed = fuuro.is_empty() && ankans.is_empty();

    let mut has_honor = false;
    let mut suit_mask = 0u8;
    let mut add_tile = |t: usize| {
        if let Some(bit) = suit_bit(t) {
            suit_mask |= bit;
        } else {
            has_honor = true;
        }
    };
    for (t, &c) in counts.iter().enumerate() {
        if c > 0 {
            add_tile(t);
        }
    }
    for set in fuuro {
        for &t in set {
            add_tile(t as usize);
        }
    }
    for &t in ankans {
        add_tile(t as usize);
    }

    let mut fan = 1;

    let is_chiitoi = if closed { chiitoi(counts) } else { None };
    if let Some(has_quad) = is_chiitoi {
        fan += 2;
        if has_quad {
            fan += 1;
        }
    } else if all_pungs(counts, fuuro) {
        fan += 1;
    }

    if has_honor && suit_mask.count_ones() <= 1 {
        fan += 1; // honitsu (all-honors included)
    } else if !has_honor && suit_mask.count_ones() == 1 {
        fan += 2; // chinitsu
    }

    fan
}
