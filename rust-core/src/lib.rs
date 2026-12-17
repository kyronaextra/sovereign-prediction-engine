//! Deterministic fixed-point decision arithmetic; no venue or signing interface.
pub const Q32: i128 = 1_i128 << 32;
pub const MICROS: i128 = 1_000_000;

/// Net hypothetical EV in microcurrency units per share; round toward -infinity.
pub fn expected_value(p_q32: u64, price_micros: u64, cost_micros: u64) -> Result<i64, &'static str> {
    let p = i128::from(p_q32);
    let price = i128::from(price_micros);
    let cost = i128::from(cost_micros);
    if p > Q32 || price > MICROS || cost > MICROS {
        return Err("invalid probability, price or cost");
    }
    let numerator = p.checked_mul(MICROS)
        .and_then(|a| price.checked_add(cost).and_then(|b| b.checked_mul(Q32)).and_then(|b| a.checked_sub(b)))
        .ok_or("arithmetic overflow")?;
    i64::try_from(numerator.div_euclid(Q32)).map_err(|_| "range error")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn equal_edge() { assert_eq!(expected_value(1<<31, 490_000, 10_000), Ok(0)); }
    #[test] fn conservative_negative_rounding() { assert_eq!(expected_value(1, 1, 0), Ok(-1)); }
    #[test] fn zero_and_one() {
        assert_eq!(expected_value(0, 400_000, 1_000), Ok(-401_000));
        assert_eq!(expected_value(1_u64<<32, 400_000, 1_000), Ok(599_000));
    }
    #[test] fn reject_bad_probabilities() { assert!(expected_value((1_u64<<32)+1, 1, 0).is_err()); }
}
