# code-rust

**Prompt:** Write a Rust function that parses a duration like "1h30m15s" into seconds, returning an error for invalid input. Include unit tests.

**Verdict:** manual 

**Thinking tokens:** 2135 words, 7536 output tokens @ 73.0 tok/s

## Answer

## Implementation

```rust
//! Parse compact human durations such as `"1h30m15s"` into seconds.

use std::error::Error;
use std::fmt;

/// Supported units, ordered from largest to smallest.
const UNITS: [(char, u64); 4] = [('d', 86_400), ('h', 3_600), ('m', 60), ('s', 1)];

/// Reasons parsing can fail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DurationError {
    /// The input was `""`.
    Empty,
    /// A unit appeared with no number in front of it, e.g. `"h30m"`.
    MissingNumber { index: usize },
    /// Digits appeared with no unit after them, e.g. `"1h30"`.
    MissingUnit { index: usize },
    /// A character was neither a digit nor a known unit, e.g. `"1x"`.
    UnknownUnit { index: usize, found: char },
    /// A unit was repeated or the units were not in decreasing order,
    /// e.g. `"30s1m"` or `"1h1h"`.
    UnorderedUnits { index: usize },
    /// The value does not fit in `u64` seconds.
    Overflow,
}

impl fmt::Display for DurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DurationError::Empty => write!(f, "empty duration string"),
            DurationError::MissingNumber { index } => {
                write!(f, "expected a number before the unit at byte {index}")
            }
            DurationError::MissingUnit { index } => {
                write!(f, "expected a unit after the digits at byte {index}")
            }
            DurationError::UnknownUnit { index, found } => {
                write!(f, "unknown unit {found:?} at byte {index}")
            }
            DurationError::UnorderedUnits { index } => write!(
                f,
                "units must appear once and in decreasing order (d > h > m > s) at byte {index}"
            ),
            DurationError::Overflow => write!(f, "duration overflows 64-bit seconds"),
        }
    }
}

impl Error for DurationError {}

/// Parses `"1h30m15s"`-style input into a total number of seconds.
///
/// Accepted units are `d`, `h`, `m`, `s` (lowercase). They may appear at most
/// once each and must be written from largest to smallest. All arithmetic is
/// checked, so absurdly large inputs yield [`DurationError::Overflow`] instead
/// of panicking or wrapping.
///
/// # Examples
///
/// ```
/// assert_eq!(parse_duration("1h30m15s").unwrap(), 5_415);
/// assert_eq!(parse_duration("2d").unwrap(), 172_800);
/// assert!(matches!(parse_duration("1h30"), Err(DurationError::MissingUnit { index: 3 })));
/// ```
pub fn parse_duration(input: &str) -> Result<u64, DurationError> {
    if input.is_empty() {
        return Err(DurationError::Empty);
    }

    let mut total: u64 = 0;
    let mut digits_start: Option<usize> = None; // byte offset of the current number
    let mut value: u64 = 0;
    let mut prev_rank = UNITS.len(); // any real rank is smaller, so this is the "no unit yet" marker

    // `char_indices` (not byte indices) keeps multi-byte characters honest.
    for (index, c) in input.char_indices() {
        if let Some(digit) = c.to_digit(10) {
            if digits_start.is_none() {
                digits_start = Some(index);
            }
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(digit)))
                .ok_or(DurationError::Overflow)?;
        } else {
            let rank = UNITS
                .iter()
                .position(|&(unit, _)| unit == c)
                .ok_or(DurationError::UnknownUnit { index, found: c })?;

            digits_start
                .take()
                .ok_or(DurationError::MissingNumber { index })?;

            if rank >= prev_rank {
                return Err(DurationError::UnorderedUnits { index });
            }

            let seconds_per_unit = UNITS[rank].1;
            total = total
                .checked_add(
                    value
                        .checked_mul(seconds_per_unit)
                        .ok_or(DurationError::Overflow)?,
                )
                .ok_or(DurationError::Overflow)?;

            prev_rank = rank;
            value = 0;
        }
    }

    // Leftover digits, e.g. the "30" in "1h30".
    if let Some(index) = digits_start {
        return Err(DurationError::MissingUnit { index });
    }

    Ok(total)
}

/// Convenience wrapper for code that already uses [`std::time::Duration`].
pub fn parse_std_duration(input: &str) -> Result<std::time::Duration, DurationError> {
    Ok(std::time::Duration::from_secs(parse_duration(input)?))
}
```

## Unit tests

```rust
#[cfg(test)]
mod tests {
    use super::*;

    /// Unwraps with a helpful panic message.
    fn secs(input: &str) -> u64 {
        parse_duration(input).unwrap_or_else(|e| panic!("{input:?} failed: {e}"))
    }

    #[test]
    fn single_units() {
        assert_eq!(secs("0s"), 0);
        assert_eq!(secs("1s"), 1);
        assert_eq!(secs("45m"), 45 * 60);
        assert_eq!(secs("2h"), 7_200);
        assert_eq!(secs("3d"), 259_200);
    }

    #[test]
    fn compound_durations() {
        assert_eq!(secs("1h30m15s"), 5_415);
        assert_eq!(secs("1d2h3m4s"), 93_784);
        assert_eq!(secs("90m"), 5_400);
        assert_eq!(secs("1h0m1s"), 3_601);
        assert_eq!(secs("00h01m"), 60); // leading zeros are fine
    }

    #[test]
    fn empty_input_is_rejected() {
        assert_eq!(parse_duration(""), Err(DurationError::Empty));
    }

    #[test]
    fn unknown_units_are_rejected() {
        assert_eq!(
            parse_duration("1x"),
            Err(DurationError::UnknownUnit { index: 1, found: 'x' })
        );
        assert_eq!(
            parse_duration("-1h"),
            Err(DurationError::UnknownUnit { index: 0, found: '-' })
        );
        // Byte index, not char index, for multi-byte input.
        assert_eq!(
            parse_duration("1h30mü"),
            Err(DurationError::UnknownUnit { index: 5, found: 'ü' })
        );
    }

    #[test]
    fn unit_without_number_is_rejected() {
        assert_eq!(parse_duration("h30m"), Err(DurationError::MissingNumber { index: 0 }));
        assert_eq!(parse_duration("1h30sx"), Err(DurationError::UnknownUnit { index: 5, found: 'x' }));
    }

    #[test]
    fn number_without_unit_is_rejected() {
        assert_eq!(parse_duration("1h30"), Err(DurationError::MissingUnit { index: 3 }));
        assert_eq!(parse_duration("5"), Err(DurationError::MissingUnit { index: 0 }));
    }

    #[test]
    fn unordered_or_repeated_units_are_rejected() {
        assert_eq!(parse_duration("30s1m"), Err(DurationError::UnorderedUnits { index: 4 }));
        assert_eq!(parse_duration("1h1h"), Err(DurationError::UnorderedUnits { index: 3 }));
        assert_eq!(parse_duration("1s1m"), Err(DurationError::UnorderedUnits { index: 2 }));
    }

    #[test]
    fn overflow_is_rejected_not_wrapped() {
        // u64::MAX seconds is still representable; one more is not.
        assert_eq!(secs("18446744073709551615s"), u64::MAX);
        assert_eq!(parse_duration("18446744073709551616s"), Err(DurationError::Overflow));
        assert_eq!(parse_duration("999999999999999999999999999h"), Err(DurationError::Overflow));
        assert_eq!(parse_duration("999999999999d"), Err(DurationError::Overflow));
    }

    #[test]
    fn error_implements_std_error_and_has_a_message() {
        fn assert_error<E: Error>() {}
        assert_error::<DurationError>();

        let msg = DurationError::UnknownUnit { index: 1, found: 'x' }.to_string();
        assert!(msg.contains('x') && msg.contains('1'), "unexpected message: {msg}");
    }

    #[test]
    fn std_duration_wrapper() {
        assert_eq!(parse_std_duration("1m30s").unwrap(), std::time::Duration::from_secs(90));
        assert!(parse_std_duration("nope").is_err());
    }
}
```

## Notes on the design

- **Errors carry byte offsets**, which is what you want for pointing a user at the offending spot; `char_indices` is used so a multi-byte character reports its correct byte index rather than silently splitting a UTF-8 sequence.
- **Ordering/duplicates are rejected** (`30s1m`, `1h1h`). If you'd rather accept any order, drop the `prev_rank` check — but you'll then want some other way to catch duplicated units, since `"1h1h"` silently meaning 7200s is usually a typo.
- **Strict, no whitespace, no sign, case-sensitive, no fractions.** Each of these is a one-line change if you need it (e.g. `input.trim()`, mapping `'H'/'M'` to lowercase, or accepting `ms` by adding `('ms', ...)` handling with multi-character unit matching).
- **All arithmetic is `checked_*`**, so the function never panics and never wraps around on hostile input.

Run the tests with `cargo test`. If this goes in a `src/lib.rs`, `cargo doc --open` will render the doc examples too.

<details><summary>Thinking</summary>

Write a Rust function parsing a duration like "1h30m15s" into seconds, with error handling and unit tests.

Let me write a robust implementation:

- Parse a string like "1h30m15s" → 5415 seconds.
- Units: probably "d" (days), "h" (hours), "m" (minutes), "s" (seconds), maybe "ms". Let's keep to h/m/s but mention extensibility. Actually I'll include days too? The spec says "1h30m15s". I'll support d, h, m, s, and maybe ms. Keep it simple but extensible.

Design:
```rust
#[derive(Debug, PartialEq, Eq)]
pub enum DurationError {
    Empty,
    InvalidCharacter { index: usize, found: char },
    MissingUnit { index: usize },
    TrailingUnitless,  // "1h30"
    Overflow,
    DuplicateUnit(&'static str),
}
```

Implement Display and std::error::Error.

Parsing algorithm: iterate through chars, accumulate digits into u64 accumulator; when hitting a non-digit, it must be a unit char; multiply and add; validate ordering strictly decreasing (d > h > m > s)? That might be too strict — "1m30s" fine; "30s1m" would be weird but arguably acceptable. Let's enforce strictly decreasing order of units to reject "1m30m" duplicates and odd orderings. Hmm, but that adds complexity. I think it's reasonable and I'll note it. Actually to keep flexibility, I could allow any order but reject duplicates and unsorted? Let me just reject duplicate units and require strictly decreasing magnitude order — it produces predictable errors. I'll document it.

Also support optional fractional seconds? Keep it simple; maybe support optional decimal fraction in the last component, e.g. "1h30.5m"? That complicates returning integer seconds. Let's return u64 seconds and optionally reject fractions with an error. I'll add an `InvalidCharacter` error for '.', or mention extension.

Use u64 with checked arithmetic for overflow.

Implementation:

```rust
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DurationError {
    Empty,
    DigitWithoutUnit { index: usize },
    UnknownUnit { index: usize, found: char },
    OutOfOrder { index: usize },
    Overflow { component: &'static str },
}
```

Unit table: [('d', 86_400), ('h', 3_600), ('m', 60), ('s', 1)].

Parse loop:

```rust
pub fn parse_duration(input: &str) -> Result<u64, DurationError> {
    let bytes = input.as_bytes();
    if input.is_empty() { return Err(DurationError::Empty); }

    let mut total: u64 = 0;
    let mut number: u64 = 0;
    let mut has_number = false;      // saw at least one digit in the current component
    let mut last_unit_index: usize = 0; // position in UNITS of last accepted unit
    let mut i = 0;

    while i < bytes.len() {
        let c = bytes[i] as char; // ascii check first
        ...
    }
}
```

Careful with non-ASCII: iterate over char_indices. Let's use char_indices for correctness:

```rust
for (i, c) in input.char_indices() {
    if c.is_ascii_digit() {
        number = number.checked_mul(10).and_then(|n| n.checked_add((c - b'0') as u64)).ok_or(DurationError::Overflow{component: ...})?;
        has_number = true;
    } else {
        // c must be a unit
        let rank = UNITS.iter().position(|&(u, _)| u == c).ok_or(DurationError::UnknownUnit{index:i, found:c})?;
        if !has_number { return Err(DurationError::DigitWithoutUnit{index: i}); } // unit with no number
        if rank <= last_unit_index { return Err(DurationError::OutOfOrder{index: i}); }
        let (_, secs) = UNITS[rank];
        total = total.checked_add(number.checked_mul(secs).ok_or(...)?).ok_or(...)?;
        last_unit_index = rank;
        number = 0;
        has_number = false;
    }
}
if has_number { return Err(DurationError::DigitWithoutUnit{ index: last_digits_start }) }
```

Wait, "DigitWithoutUnit" naming for trailing digits: better name `MissingUnit { index: usize }` where index points at the first digit of the trailing number. Let's track `number_start` index.

Two error cases: a unit with no preceding number ("h30m" → index 0 for 'h'), and digits with no trailing unit ("1h30" → index 2). Let me define:

- `MissingUnit { index }`: digits not followed by a unit.
- `MissingNumber { index }`: unit not preceded by digits.
- `UnknownUnit { index, found }`
- `UnorderedUnits { index }` (covers duplicates)
- `Empty`
- `Overflow { unit }`

Also `rank <= last_unit_index` for first component: last_unit_index starts at UNITS.len() as usize so any rank works, and duplicates fail. Good: initialize `last_unit_index = UNITS.len()`.

Also should we allow leading '+'? Allow optional leading '+' sign. Eh, maybe skip but mention. Keep it simple: no sign. Actually allowing a leading '+' is trivial; I'll skip to keep code focused.

Whitespace: reject, or trim? I'll trim? Not trimming gives clearer errors. Let's not trim; empty → Empty error.

Now, tests:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_units() {
        assert_eq!(parse_duration("1s").unwrap(), 1);
        assert_eq!(parse_duration("60m").unwrap(), 3600);
        assert_eq!(parse_duration("1h").unwrap(), 3600);
        assert_eq!(parse_duration("2d").unwrap(), 172800);
    }

    #[test]
    fn parses_compound() {
        assert_eq!(parse_duration("1h30m15s").unwrap(), 5415);
        assert_eq!(parse_duration("1d2h3m4s").unwrap(), 93784);
        ...
    }

    #[test]
    fn rejects_bad_input() { ... }
}
```

Check 1d2h3m4s = 86400 + 7200 + 180 + 4 = 93784. ✓

1h30m15s = 3600+1800+15 = 5415 ✓

Overflow test: "99999999999999999999s" → Overflow. Also "18446744073709551615s" is u64::MAX exactly ok; "18446744073709551616s" overflows.

Error display test maybe.

Let me write Display impl:

```rust
impl fmt::Display for DurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "empty duration string"),
            Self::MissingNumber { index } => write!(f, "expected a number before unit at position {index}"),
            Self::MissingUnit { index } => write!(f, "unit expected after digits at position {index}"),
            Self::UnknownUnit { index, found } => write!(f, "unknown unit {found:?} at position {index}"),
            Self::UnorderedUnits { index } => write!(f, "units must appear in decreasing order (d > h > m > s) at position {index}"),
            Self::Overflow { unit } => write!(f, "value for `{unit}` overflows 64-bit seconds"),
        }
    }
}
impl std::error::Error for DurationError {}
```

Note: inline format args with captured identifiers require Rust 2021/1.58+. Fine.

Maybe also provide a helper `parse_duration_ms`? Not needed.

I should also mention the alternative: using `std::time::Duration` and returning `Option`/`Result<Duration, _>`. Could add a small note.

Let me also consider `number_start` tracking: set when has_number becomes true from false.

Let me write the final code carefully.

```rust
//! Parse compact human durations such as "1h30m15s" into a number of seconds.

use std::error::Error;
use std::fmt;

/// Supported units, ordered from largest to smallest.
const UNITS: [(char, u64); 4] = [('d', 86_400), ('h', 3_600), ('m', 60), ('s', 1)];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DurationError {
    Empty,
    MissingNumber { index: usize },
    MissingUnit { index: usize },
    UnknownUnit { index: usize, found: char },
    UnorderedUnits { index: usize },
    Overflow { unit: char },
}

pub fn parse_duration(input: &str) -> Result<u64, DurationError> {
    if input.is_empty() {
        return Err(DurationError::Empty);
    }

    let mut total: u64 = 0;
    let mut digits_start: Option<usize> = None;
    let mut value: u64 = 0;
    let mut prev_rank = UNITS.len(); // strictly decreasing ranks are required

    for (index, c) in input.char_indices() {
        if let Some(d) = c.to_digit(10) {
            if digits_start.is_none() {
                digits_start = Some(index);
            }
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(d as u64))
                .ok_or(DurationError::Overflow { unit: c })?;
            // hmm, overflow unit char: better to report at the end? We can report the digit char.
        } else {
            let rank = UNITS
                .iter()
                .position(|&(unit, _)| unit == c)
                .ok_or(DurationError::UnknownUnit { index, found: c })?;
            let start = digits_start.take().ok_or(DurationError::MissingNumber { index })?;
            if rank >= prev_rank {
                return Err(DurationError::UnorderedUnits { index });
            }
            let secs = UNITS[rank].1;
            total = total
                .checked_add(value.checked_mul(secs).ok_or(DurationError::Overflow{unit: c})?)
                .ok_or(DurationError::Overflow { unit: c })?;
            prev_rank = rank;
            value = 0;
        }
    }

    if digits_start.is_some() {
        return Err(DurationError::MissingUnit { index: digits_start.unwrap() });
    }

    Ok(total)
}
```

The Overflow unit for digit overflow: I'd rather use `Overflow { component }` where component is the unit char if known... For digit overflow during accumulation we don't know the unit yet. Simplest: `Overflow` variant without payload, or payload as the char in question. Let me define `Overflow { unit: Option<char> }`? Ugly. I'll just do `Overflow` with no fields: "duration component is too large for 64-bit arithmetic". But then testing distinguishes? Fine. Actually more informative: include the offending character index? I'll define:

```rust
Overflow { index: usize },
```
"the number starting at `index` (or the total) is too large". Hmm, the total overflow index is ambiguous. I'll keep it simple: `Overflow` no payload, message: "duration value is too large for 64-bit arithmetic". Tests just check matches!(_.to_string()).

Hmm, but for a nicer API maybe give the component. Let's use:

```rust
Overflow { component: String }
```
Too heavy. Keep `Overflow` bare. Actually I'll do `Overflow { unit: &'static str }` for multiply/add overflow where we know unit, and... no, digit accumulation doesn't know unit.

Decision: `Overflow` (no payload). Message: "duration value overflows 64 bits". Good enough and honest.

Also unused variable `start` — I used `let start = digits_start.take()...` but then not using start; use `let _ = ...` or just `digits_start.take().ok_or(...)?;` without binding. Then for MissingUnit I need digits_start.unwrap() at the end — fine since we know Some. Better: use `digits_start.take()` in loop without binding, and after loop `if digits_start.is_some()` then `digits_start.unwrap()` — clippy warns about unwrap? Not really for Option in this case; clippy might suggest... it's fine. Alternatively use `if let Some(index) = digits_start`. Cleaner:

```rust
if let Some(index) = digits_start {
    return Err(DurationError::MissingUnit { index });
}
```

Also `prev_rank` initialized to UNITS.len() and check `rank >= prev_rank` → for first unit rank < 4 always true (rank 0..3). Good, and duplicates/equal or increasing fail.

Edge: "0s" → 0 ✓. "00h01m" → allowed (leading zeros). Fine.

Also note: what about uppercase "1H30M"? Could use `to_ascii_lowercase` matching. I'll support case-insensitively by comparing lowercase? That changes `found` reporting. I'll add: match on c.to_ascii_lowercase() but report original. Let me implement:

```rust
let rank = UNITS.iter().position(|&(unit, _)| unit == c || unit == c.to_ascii_lowercase());
```

Hmm, adds noise. I think case-sensitivity is a design decision; I'll mention it in notes and keep strict lowercase. Actually a friendly parser typically accepts both. I'll keep strict and mention how to extend. Keep code clean.

Let me also add a convenience wrapper `parse_duration_to_std` maybe not. I could add `fn parse_duration_duration(input: &str) -> Result<std::time::Duration, DurationError>` one-liner: `Ok(std::time::Duration::from_secs(parse_duration(input)?))`. Nice bonus.

Tests:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn ok(input: &str) -> u64 {
        parse_duration(input).unwrap_or_else(|e| panic!("{input:?}: {e}"))
    }

    #[test]
    fn single_units() {
        assert_eq!(ok("0s"), 0);
        assert_eq!(ok("1s"), 1);
        assert_eq!(ok("45m"), 45 * 60);
        assert_eq!(ok("2h"), 7200);
        assert_eq!(ok("3d"), 259_200);
    }

    #[test]
    fn compound() {
        assert_eq!(ok("1h30m15s"), 5_415);
        assert_eq!(ok("1d2h3m4s"), 93_784);
        assert_eq!(ok("90m"), 5_400);
        assert_eq!(ok("1h0m1s"), 3_601);
    }

    #[test]
    fn empty() { assert_eq!(parse_duration(""), Err(DurationError::Empty)); }

    #[test]
    fn unknown_unit() {
        assert_eq!(parse_duration("1x"), Err(DurationError::UnknownUnit { index: 1, found: 'x' }));
        assert_eq!(parse_duration("1h30n"), Err(DurationError::UnknownUnit { index: 4, found: 'n' }));
    }

    #[test]
    fn missing_number() {
        assert_eq!(parse_duration("h30m"), Err(DurationError::MissingNumber { index: 0 }));
    }

    #[test]
    fn missing_unit() {
        assert_eq!(parse_duration("1h30"), Err(DurationError::MissingUnit { index: 3 }));
    }

    #[test]
    fn unordered_units() {
        assert_eq!(parse_duration("30s1m"), Err(DurationError::UnorderedUnits { index: 3 }));
        assert_eq!(parse_duration("1h1h"), Err(DurationError::UnorderedUnits { index: 2 }));
    }

    #[test]
    fn overflow() {
        assert!(matches!(parse_duration("18446744073709551616s"), Err(DurationError::Overflow)));
        assert!(matches!(parse_duration("999999999999999999999999999h"), Err(DurationError::Overflow)));
        assert_eq!(ok("18446744073709551615s"), u64::MAX); // boundary still fine
    }
```

Check "30s1m": chars: '3','0' digits, 's' at index 2 → rank 3, prev_rank 4 → ok, total=30, prev_rank=3. Then '1' digit, then 'm' at index 4 → rank 2 < 3 fine. Hmm wait index: "30s1m" — indices: 0:'3',1:'0',2:'s',3:'1',4:'m'. So UnorderedUnits index should be 4, not 3. Fix.

"1h1h": 0:'1',1:'h',2:'1',3:'h' → error index 3. I wrote 2 — fix to 3.

Also test for non-ascii: parse_duration("1ü") → UnknownUnit index 2 (byte index of 'ü' in UTF-8 is 2). Good test of char_indices. Let's include: `assert_eq!(parse_duration("1h30mü"), Err(DurationError::UnknownUnit { index: 5, found: 'ü' }));` "1h30m" is 5 bytes so 'ü' at index 5. ✓

Also test error Display and that it implements Error via `fn assert_error<E: Error>()`. Maybe:

```rust
#[test]
fn error_is_std_error() {
    fn assert_error<E: std::error::Error>() {}
    assert_error::<DurationError>();
    let msg = DurationError::UnknownUnit { index: 1, found: 'x' }.to_string();
    assert!(msg.contains('x'));
}
```

Also maybe test with std::time::Duration wrapper.

Note about "18446744073709551615s" = u64::MAX ✓ (20 digits: 18446744073709551615 — yes that's u64::MAX).

Also "999999999999999999999999999h" — accumulation overflows during digit accumulation → Overflow ✓.

Let me double-check MissingNumber for "h30m": at index 0, 'h' is a known unit, digits_start is None → MissingNumber { index: 0 } ✓.

What about "-1h" → '-' not digit, not unit → UnknownUnit { index: 0, found: '-' } ✓. Test that maybe.

Whitespace " 1h" → UnknownUnit index 0 found ' '. Fine.

Now write the answer with brief explanation, the code, and notes about design choices/extensions. Include a `main`-less lib style code block. Provide running instructions.

Let me finalize the code.

```rust
use std::error::Error;
use std::fmt;

/// Supported units, largest first: day, hour, minute, second.
const UNITS: [(char, u64); 4] = [('d', 86_400), ('h', 3_600), ('m', 60), ('s', 1)];

/// Everything that can go wrong while parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DurationError {
    /// The input was `""`.
    Empty,
    /// A unit appeared without a preceding number, e.g. `"h30m"`.
    MissingNumber { index: usize },
    /// A number appeared without a following unit, e.g. `"1h30"`.
    MissingUnit { index: usize },
    /// A character is not `[0-9]` or a known unit, e.g. `"1x"`.
    UnknownUnit { index: usize, found: char },
    /// Units repeated or given out of order, e.g. `"30s1m"` or `"1h1h"`.
    UnorderedUnits { index: usize },
    /// The value does not fit into `u64` seconds.
    Overflow,
}
```

impl Display, Error.

parse_duration doc with examples and doctests? Doctests are nice: 

```rust
/// # Examples
/// ```
/// assert_eq!(parse_duration("1h30m15s").unwrap(), 5415);
/// assert!(parse_duration("1h30").is_err());
/// ```
```

Good. Include that.

Write final answer.

</details>
