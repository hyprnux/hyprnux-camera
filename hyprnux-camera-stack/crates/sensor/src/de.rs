//! How a refusal keeps its place in the file. serde_yaml gives an error the
//! path and line of the value whose visit raised it; a check run after the
//! visit (serde's `try_from`) would land on the enclosing section instead.
//! So every check here runs inside the visit of the value it judges: a
//! scalar's range inside the scalar's, a structure's cross-checks inside its
//! mapping's (or sequence's).

use std::fmt;
use std::marker::PhantomData;

use serde::de::value::{MapAccessDeserializer, SeqAccessDeserializer};
use serde::de::{Error, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

/// Builds `T` from an unsigned integer scalar.
pub(crate) struct ViaU32<T, E>(pub fn(u32) -> Result<T, E>);

impl<'de, T, E: fmt::Display> Visitor<'de> for ViaU32<T, E> {
    type Value = T;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an unsigned integer")
    }

    fn visit_u64<X: Error>(self, v: u64) -> Result<T, X> {
        let v = u32::try_from(v).map_err(|_| X::custom(format!("{v} is above {}", u32::MAX)))?;
        (self.0)(v).map_err(X::custom)
    }

    fn visit_i64<X: Error>(self, v: i64) -> Result<T, X> {
        let v = u64::try_from(v).map_err(|_| X::custom(format!("{v} is negative")))?;
        self.visit_u64(v)
    }
}

/// Builds `T` from a number scalar.
pub(crate) struct ViaF64<T, E>(pub fn(f64) -> Result<T, E>);

impl<'de, T, E: fmt::Display> Visitor<'de> for ViaF64<T, E> {
    type Value = T;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a number")
    }

    fn visit_f64<X: Error>(self, v: f64) -> Result<T, X> {
        (self.0)(v).map_err(X::custom)
    }

    fn visit_u64<X: Error>(self, v: u64) -> Result<T, X> {
        self.visit_f64(v as f64)
    }

    fn visit_i64<X: Error>(self, v: i64) -> Result<T, X> {
        self.visit_f64(v as f64)
    }
}

/// Builds `T` from a string scalar.
pub(crate) struct ViaStr<T, E>(pub fn(&str) -> Result<T, E>);

impl<'de, T, E: fmt::Display> Visitor<'de> for ViaStr<T, E> {
    type Value = T;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string")
    }

    fn visit_str<X: Error>(self, v: &str) -> Result<T, X> {
        (self.0)(v).map_err(X::custom)
    }
}

/// Reads the mapping as `R`, then converts it to `T` before leaving the
/// mapping's visit.
pub(crate) fn checked_mapping<'de, D, R, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    R: Deserialize<'de>,
    T: TryFrom<R>,
    T::Error: fmt::Display,
{
    struct V<R, T>(PhantomData<(R, T)>);

    impl<'de, R: Deserialize<'de>, T: TryFrom<R>> Visitor<'de> for V<R, T>
    where
        T::Error: fmt::Display,
    {
        type Value = T;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a mapping")
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            let raw = R::deserialize(MapAccessDeserializer::new(map))?;
            T::try_from(raw).map_err(A::Error::custom)
        }
    }

    d.deserialize_map(V(PhantomData))
}

/// Reads the sequence as `Vec<I>`, then converts it to `T` before leaving
/// the sequence's visit.
pub(crate) fn checked_seq<'de, D, I, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    I: Deserialize<'de>,
    T: TryFrom<Vec<I>>,
    T::Error: fmt::Display,
{
    struct V<I, T>(PhantomData<(I, T)>);

    impl<'de, I: Deserialize<'de>, T: TryFrom<Vec<I>>> Visitor<'de> for V<I, T>
    where
        T::Error: fmt::Display,
    {
        type Value = T;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<T, A::Error> {
            let raw = Vec::<I>::deserialize(SeqAccessDeserializer::new(seq))?;
            T::try_from(raw).map_err(A::Error::custom)
        }
    }

    d.deserialize_seq(V(PhantomData))
}

/// `impl Deserialize for $t` through [`checked_mapping`] from `$raw`.
macro_rules! deserialize_checked {
    ($t:ty, $raw:ty) => {
        impl<'de> serde::Deserialize<'de> for $t {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                crate::de::checked_mapping::<D, $raw, $t>(d)
            }
        }
    };
}

pub(crate) use deserialize_checked;
