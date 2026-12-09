//! Exact rational numbers for the geometry planner.
//!
//! The planner works with steps such as 3852/1920 and centres such as 477⅓.
//! Floating point would round them one way on the CPU and another in a
//! shader, and a tie (an origin exactly between two grid points) could fall
//! either way. Every value here is a reduced fraction of two `i128`, so sums,
//! comparisons, floors and ties are exact. The planner's numbers are frame
//! sizes (below 2^15) and their products, far inside `i128`.

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

use serde::{Serialize, Serializer};

/// A reduced fraction `num / den` with `den > 0`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ratio {
    num: i128,
    den: i128,
}

/// The greatest common divisor of `|a|` and `|b|` (0 when both are 0).
pub fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Ratio {
    pub const ZERO: Ratio = Ratio { num: 0, den: 1 };
    pub const ONE: Ratio = Ratio { num: 1, den: 1 };
    pub const HALF: Ratio = Ratio { num: 1, den: 2 };

    /// `num / den`, reduced; `None` when `den` is 0.
    pub fn new(num: i128, den: i128) -> Option<Ratio> {
        if den == 0 {
            return None;
        }
        Some(Self::reduced(num, den))
    }

    /// The integer `n`.
    pub const fn int(n: i128) -> Ratio {
        Ratio { num: n, den: 1 }
    }

    /// Reduces a fraction whose denominator is known to be non-zero.
    fn reduced(num: i128, den: i128) -> Ratio {
        let sign = if den < 0 { -1 } else { 1 };
        let g = gcd(num, den).max(1);
        Ratio {
            num: sign * num / g,
            den: sign * den / g,
        }
    }

    /// The numerator of the reduced fraction (carries the sign).
    pub fn num(self) -> i128 {
        self.num
    }

    /// The denominator of the reduced fraction (always positive).
    pub fn den(self) -> i128 {
        self.den
    }

    /// `self / rhs`; `None` when `rhs` is 0.
    pub fn checked_div(self, rhs: Ratio) -> Option<Ratio> {
        Self::new(self.num * rhs.den, self.den * rhs.num)
    }

    /// The largest integer at or below the value.
    pub fn floor(self) -> i128 {
        self.num.div_euclid(self.den)
    }

    /// The smallest integer at or above the value.
    pub fn ceil(self) -> i128 {
        -(-self).floor()
    }

    pub fn abs(self) -> Ratio {
        Ratio {
            num: self.num.abs(),
            den: self.den,
        }
    }

    pub fn is_integer(self) -> bool {
        self.den == 1
    }

    /// The nearest `f64`, for reports only: nothing is decided on it.
    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl Add for Ratio {
    type Output = Ratio;
    fn add(self, rhs: Ratio) -> Ratio {
        Ratio::reduced(self.num * rhs.den + rhs.num * self.den, self.den * rhs.den)
    }
}

impl Sub for Ratio {
    type Output = Ratio;
    fn sub(self, rhs: Ratio) -> Ratio {
        self + (-rhs)
    }
}

impl Mul for Ratio {
    type Output = Ratio;
    fn mul(self, rhs: Ratio) -> Ratio {
        Ratio::reduced(self.num * rhs.num, self.den * rhs.den)
    }
}

impl Neg for Ratio {
    type Output = Ratio;
    fn neg(self) -> Ratio {
        Ratio {
            num: -self.num,
            den: self.den,
        }
    }
}

impl Ord for Ratio {
    fn cmp(&self, other: &Ratio) -> Ordering {
        // Both denominators are positive, so cross-multiplying keeps the order.
        (self.num * other.den).cmp(&(other.num * self.den))
    }
}

impl PartialOrd for Ratio {
    fn partial_cmp(&self, other: &Ratio) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Ratio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl fmt::Debug for Ratio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Serialised as the exact fraction (`"321/320"`, or `"2"` for an integer):
/// a report reader gets the value the planner used, not a rounded float.
impl Serialize for Ratio {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[cfg(test)]
mod tests {
    use super::Ratio;

    fn r(num: i128, den: i128) -> Ratio {
        Ratio::new(num, den).unwrap()
    }

    #[test]
    fn reduces_and_keeps_the_sign_on_the_numerator() {
        assert_eq!(r(3852, 1920), r(321, 160));
        assert_eq!(r(6, -4), r(-3, 2));
        assert_eq!(r(-3, 2).den(), 2);
        assert!(Ratio::new(1, 0).is_none());
    }

    #[test]
    fn arithmetic_is_exact() {
        assert_eq!(r(1, 3) + r(1, 6), Ratio::HALF);
        assert_eq!(r(1, 3) - r(1, 2), r(-1, 6));
        assert_eq!(r(68, 15) * Ratio::int(640), r(8704, 3));
        assert_eq!(r(7, 4).checked_div(r(7, 2)), Some(Ratio::HALF));
        assert!(r(7, 4).checked_div(Ratio::ZERO).is_none());
    }

    #[test]
    fn floor_and_ceil_round_towards_the_right_side() {
        assert_eq!(r(7, 2).floor(), 3);
        assert_eq!(r(7, 2).ceil(), 4);
        assert_eq!(r(-7, 2).floor(), -4);
        assert_eq!(r(-7, 2).ceil(), -3);
        assert_eq!(Ratio::int(5).floor(), 5);
        assert_eq!(Ratio::int(5).ceil(), 5);
    }

    #[test]
    fn order_and_ties_are_exact() {
        assert!(r(1, 3) < r(334, 1000));
        assert_eq!(r(2, 4).cmp(&Ratio::HALF), std::cmp::Ordering::Equal);
        assert_eq!(Ratio::int(3).min(r(17, 6)), r(17, 6));
    }

    #[test]
    fn prints_the_exact_fraction() {
        assert_eq!(r(321, 320).to_string(), "321/320");
        assert_eq!(Ratio::int(2).to_string(), "2");
    }
}
