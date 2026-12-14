# code-rust

**Prompt:** Write a Rust function that parses a duration like "1h30m15s" into seconds, returning an error for invalid input. Include unit tests.

**Verdict:** manual 

**Thinking tokens:** 1898 words, 6908 output tokens @ 74.9 tok/s

## Answer

## Implementation

```rust
//! Parsing of compact duration strings such as `"1h30m15s"`.
//!
//! Grammar (no whitespace, no separators, components in any order,
//! each of `h`, `m`, `s` at most once):
//!
//! ```text
//! duration := component+
//! component := DIGITS ( 'h' | 'm' | 's' )
//! DIGITS    := '0'..'9'+          (no sign, no decimal point)
//! ```

use std::fmt;
use std::time::Duration;

const SECS_PER_HOUR: u64 = 3_600;
const SECS_PER_MINUTE: u64 = 60;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseDurationError {
    /// The input string was empty.
    Empty,
    /// A digit was expected, but something else was found.
    ExpectedDigit { byte_index: usize, found: char },
    /// A number was not followed by a unit (e.g. `"1h30"`).
    ExpectedUnit,
    /// The character after a number is not a known unit.
    UnknownUnit { byte_index: usize, found: char },
    /// The same unit appeared more than once (e.g. `"1h30h"`).
    DuplicateUnit(&'static str),
    /// The value does not fit in a `u64` number of seconds.
    Overflow,
}

impl fmt::Display for ParseDurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "duration string is empty"),
            Self::ExpectedDigit { byte_index, found } => {
                write!(f, "expected a digit at byte {byte_index}, found {found:?}")
            }
            Self::ExpectedUnit => {
                write!(f, "expected a unit ('h', 'm' or 's') but input ended")
            }
            Self::UnknownUnit { byte_index, found } => {
                write!(f, "unknown unit {found:?} at byte {byte_index}")
            }
            Self::DuplicateUnit(unit) => write!(f, "duplicate unit '{unit}'"),
            Self::Overflow => write!(f, "duration overflows a u64 number of seconds"),
        }
    }
}

impl std::error::Error for ParseDurationError {}

/// Parses `"1h30m15s"` into `5415` seconds.
pub fn parse_duration_to_seconds(input: &str) -> Result<u64, ParseDurationError> {
    if input.is_empty() {
        return Err(ParseDurationError::Empty);
    }

    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut total: u64 = 0;
    let mut seen = [false; 3]; // index 0 = h, 1 = m, 2 = s

    while i < bytes.len() {
        // ---- number ----
        let num_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == num_start {
            // `i` is always on a char boundary here: we only ever advance past
            // ASCII digits and the single ASCII byte of a matched unit.
            let found = input[i..].chars().next().unwrap();
            return Err(ParseDurationError::ExpectedDigit { byte_index: i, found });
        }
        let amount: u64 = input[num_start..i]
            .parse()
            .map_err(|_| ParseDurationError::Overflow)?;

        // ---- unit ----
        if i == bytes.len() {
            return Err(ParseDurationError::ExpectedUnit);
        }
        let unit_index = match bytes[i] {
            b'h' => 0,
            b'm' => 1,
            b's' => 2,
            other => {
                let found = input[i..].chars().next().unwrap();
                let _ = other;
                return Err(ParseDurationError::UnknownUnit { byte_index: i, found });
            }
        };
        i += 1;

        if seen[unit_index] {
            return Err(ParseDurationError::DuplicateUnit(unit_name(unit_index)));
        }
        seen[unit_index] = true;

        let multiplier = match unit_index {
            0 => SECS_PER_HOUR,
            1 => SECS_PER_MINUTE,
            _ => 1,
        };
        total = amount
            .checked_mul(multiplier)
            .and_then(|secs| total.checked_add(secs))
            .ok_or(ParseDurationError::Overflow)?;
    }

    Ok(total)
}

/// Convenience wrapper returning [`std::time::Duration`].
pub fn parse_duration(input: &str) -> Result<Duration, ParseDurationError> {
    Ok(Duration::from_secs(parse_duration_to_seconds(input)?))
}

fn unit_name(index: usize) -> &'static str {
    ["h", "m", "s"][index]
}
```

## Unit tests

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_components() {
        assert_eq!(parse_duration_to_seconds("1h30m15s").unwrap(), 5_415);
        assert_eq!(parse_duration_to_seconds("1h0m0s").unwrap(), 3_600);
    }

    #[test]
    fn parses_single_components() {
        assert_eq!(parse_duration_to_seconds("1h").unwrap(), 3_600);
        assert_eq!(parse_duration_to_seconds("45m").unwrap(), 2_700);
        assert_eq!(parse_duration_to_seconds("90s").unwrap(), 90);
        assert_eq!(parse_duration_to_seconds("0s").unwrap(), 0);
        assert_eq!(parse_duration_to_seconds("000042s").unwrap(), 42);
    }

    #[test]
    fn components_may_appear_in_any_order() {
        assert_eq!(parse_duration_to_seconds("15s30m1h").unwrap(), 5_415);
    }

    #[test]
    fn handles_boundary_value() {
        assert_eq!(
            parse_duration_to_seconds("18446744073709551615s").unwrap(),
            u64::MAX
        );
    }

    #[test]
    fn empty_input_is_an_error() {
        assert_eq!(parse_duration_to_seconds(""), Err(ParseDurationError::Empty));
    }

    #[test]
    fn missing_unit_is_an_error() {
        assert_eq!(parse_duration_to_seconds("1"), Err(ParseDurationError::ExpectedUnit));
        assert_eq!(parse_duration_to_seconds("1h30"), Err(ParseDurationError::ExpectedUnit));
    }

    #[test]
    fn missing_number_is_an_error() {
        assert_eq!(
            parse_duration_to_seconds("h"),
            Err(ParseDurationError::ExpectedDigit { byte_index: 0, found: 'h' })
        );
        assert_eq!(
            parse_duration_to_seconds("1h30m"),
            Err(ParseDurationError::ExpectedDigit { byte_index: 5, found: 'm' })
        );
    }

    #[test]
    fn whitespace_is_rejected() {
        assert_eq!(
            parse_duration_to_seconds(" 1h"),
            Err(ParseDurationError::ExpectedDigit { byte_index: 0, found: ' ' })
        );
        assert_eq!(
            parse_duration_to_seconds("1h 30m"),
            Err(ParseDurationError::ExpectedDigit { byte_index: 3, found: ' ' })
        );
    }

    #[test]
    fn unknown_units_are_rejected() {
        assert_eq!(
            parse_duration_to_seconds("1h30x"),
            Err(ParseDurationError::UnknownUnit { byte_index: 4, found: 'x' })
        );
        assert_eq!(
            parse_duration_to_seconds("1H30M"), // case-sensitive
            Err(ParseDurationError::UnknownUnit { byte_index: 1, found: 'H' })
        );
        assert_eq!(
            parse_duration_to_seconds("1ms"),
            Err(ParseDurationError::UnknownUnit { byte_index: 2, found: 'm' })
        );
    }

    #[test]
    fn non_ascii_input_is_rejected_without_panicking() {
        assert_eq!(
            parse_duration_to_seconds("1日"),
            Err(ParseDurationError::UnknownUnit { byte_index: 2, found: '日' })
        );
        assert_eq!(
            parse_duration_to_seconds("1h30m15s💥"),
            Err(ParseDurationError::ExpectedDigit { byte_index: 8, found: '💥' })
        );
    }

    #[test]
    fn duplicate_units_are_rejected() {
        assert_eq!(
            parse_duration_to_seconds("1h30h"),
            Err(ParseDurationError::DuplicateUnit("h"))
        );
        assert_eq!(
            parse_duration_to_seconds("1h1h1h"),
            Err(ParseDurationError::DuplicateUnit("h"))
        );
        assert_eq!(
            parse_duration_to_seconds("5s5s"),
            Err(ParseDurationError::DuplicateUnit("s"))
        );
    }

    #[test]
    fn overflow_is_detected() {
        // The literal itself does not fit in u64.
        assert_eq!(
            parse_duration_to_seconds("18446744073709551616s"),
            Err(ParseDurationError::Overflow)
        );
        // Fits as a number, but not after multiplying by 3600.
        assert_eq!(
            parse_duration_to_seconds("4611686018427387904h"),
            Err(ParseDurationError::Overflow)
        );
        // Accumulation overflow.
        assert_eq!(
            parse_duration_to_seconds("18446744073709551615s1s"),
            Err(ParseDurationError::Overflow)
        );
    }

    #[test]
    fn error_messages_are_human_readable() {
        let err = parse_duration_to_seconds("1h30x").unwrap_err();
        assert_eq!(err.to_string(), "unknown unit 'x' at byte 4");
        // Errors implement std::error::Error, so they work with Box<dyn Error>, anyhow, etc.
        fn assert_error<E: std::error::Error>(e: &E) {}
        assert_error(&err);
    }

    #[test]
    fn std_duration_wrapper() {
        assert_eq!(parse_duration("1h30m15s").unwrap(), Duration::new(5_415, 0));
        assert!(parse_duration("nope").is_err());
    }
}
```

## Notes on the design

- **Strictness:** whitespace, signs, decimal points, and separators (`1h 30m`, `+1h`, `1,5h`) are rejected; a bare number without a unit (`"90"`) is rejected rather than silently meaning seconds. Change the `is_ascii_digit`/unit matching if you want a more lenient grammar.
- **No panics:** the parser never indexes out of bounds or unwraps user input — `i` is only advanced past ASCII digits and one matched ASCII unit byte, so it always sits on a UTF‑8 char boundary, and `input[i..].chars().next().unwrap()` is therefore safe.
- **Overflow-safe:** `checked_mul` + `checked_add` plus `parse::<u64>()` error mapping mean huge inputs yield `Overflow` instead of wrapping (release builds included).
- **Rich errors:** the enum carries the offending byte index and character, and implements `Display` + `std::error::Error`. For a quick-and-dirty API you can collapse it to `Result<u64, String>`, but the enum is testable and composable.
- **Extensions:** to add `ms` you need one character of lookahead (`b'm'` followed by `b's'`); fractional values (`1.5h`) need a `f64` accumulator or scaled integer arithmetic.

Run with `cargo test`.

<details><summary>Thinking</summary>

Write a Rust function that parses duration like "1h30m15s" into seconds (u64), returning Result with error for invalid input. Include unit tests.

Let me design carefully.

Grammar: sequence of (number, unit) pairs. Units: h, m, s (maybe ms too). Numbers: decimal digits, possibly with underscores? Keep simple: digits only. Empty string → error. Repeated units → error? Allow but maybe error on duplicate for strictness. Let's allow duplicates? Better to be strict-ish: reject duplicates as ambiguous? Actually ISO 8601 style "1h1h" is invalid. I'll reject duplicates and document.

Empty component like "h" → error. Missing unit at end → error. Consecutive numbers "12" → error.

Overflow: use checked arithmetic, return error on overflow.

Let me write:

```rust
use std::fmt;

#[derive(Debug, PartialEq, Eq)]
pub enum ParseDurationError {
    Empty,
    UnexpectedEnd,
    ExpectedDigit { position: usize, found: char },
    UnknownUnit { position: usize, unit: char },
    DuplicateUnit(&'static str),
    Overflow,
}
```

Implement Display and std::error::Error.

Parsing: iterate over chars with byte indices. Use a peekable approach.

Implementation plan:

```rust
pub fn parse_duration_to_seconds(input: &str) -> Result<u64, ParseDurationError> {
    let bytes = input.as_bytes();
    if input.is_empty() { return Err(Empty); }
    let mut total: u64 = 0;
    let mut seen = [false; 3];
    let mut i = 0;
    while i < bytes.len() {
        // parse number
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
        if i == start {
            return Err(match bytes.get(i) {
                Some(&c) => ExpectedDigit { position: start, found: c as char },
                None => UnexpectedEnd,
            });
        }
        let value: u64 = input[start..i].parse().map_err(|_| Overflow)?;
        // parse unit
        let unit_start = i;
        if i >= bytes.len() { return Err(UnexpectedEnd) } // missing unit
        let unit = bytes[i] as char;
        i += 1;
        let idx = match unit { 'h' => 0, 'm' => 1, 's' => 2, _ => return Err(UnknownUnit{...}) };
        ...
    }
    Ok(total)
}
```

Wait, need to handle number overflow via parse error → Overflow. Fine, but map_err needs closure; `input[start..i].parse::<u64>()`.

Also handle duplicates: check `seen[idx]`, set true.

Multiplier seconds per unit: h=3600, m=60, s=1.

Checked: `value.checked_mul(mult).and_then(|p| total.checked_add(p))` else Overflow.

Note: for non-ASCII input, `bytes[i] as char` is wrong for multi-byte chars; use chars with byte offset. Let's handle: use `input[i..].chars().next()` and advance by utf8 len. Simpler: iterate manually with `char_indices`-like. Let me write with a helper index loop using `char_indices`:

```rust
let mut chars = input.char_indices().peekable();
```

But we need to consume digits while also reading. Approach: convert to Vec<char> plus offsets? Simpler: work on bytes but detect non-ascii: check `b.is_ascii_digit()` else error with char decoded. Actually we can produce `found` char via `input[i..].chars().next().unwrap()`. Since we only ever increment i past ascii digits (safe boundaries) and past a single ASCII unit char, i always lands on a char boundary. Good — because we only advance i by 1 after confirming bytes[i] is an ASCII unit char.

So: at unit position, `let unit_byte = bytes[i]`; if not one of h/m/s, produce error with the char at that position decoded properly: `input[i..].chars().next().unwrap()` — but if it's a multibyte char, then the unknown unit char is that char. Fine, store as char or String? Let's store `char`. Use decode.

Hmm but careful: if i is a char boundary and the byte is >= 0x80, `input[i..].chars().next()` gives the char. Good.

Also, leading whitespace? Let's not allow; maybe trim? I'd say be strict, but tests could include " 1h" → error. Or allow surrounding whitespace via trim. I'll be strict and mention it.

Add also support for optional "ms" and fractional? Keep to h/m/s but mention extension. Maybe include ms? The prompt says "1h30m15s". Keep h, m, s. I could add "ms" as bonus but then 'm' followed by 's' parsing ambiguity — "1ms" would parse as 1 m then "s" missing number → error. To support ms you need lookahead. Skip.

Also might allow a bare number meaning seconds? Not specified; reject (missing unit → error). Document.

Tests: use #[cfg(test)] mod tests with several cases: valid, ordering, zero, large values, errors for empty, missing unit, trailing unit-less, unknown unit, duplicate, invalid char, overflow.

Maybe also add a `Duration::from_str`-like alternative or show a simpler version returning Result<u64, String>? The question says "returning an error for invalid input". A custom error type is nicer. Also maybe implement `std::str::FromStr`.

Let me write final code with good comments.

Also consider overflow test: "99999999999999999999h" → number itself doesn't fit u64 → Overflow. And "1000000000000000000h" fits u64 (1e18 < 1.8e19) but multiplied by 3600 overflows → Overflow.

Let me write tests:

```rust
#[test] fn parses_components() {
    assert_eq!(parse_duration_to_seconds("1h30m15s").unwrap(), 5415);
    assert_eq!(parse_duration_to_seconds("1h").unwrap(), 3600);
    assert_eq!(parse_duration_to_seconds("90s").unwrap(), 90);
    assert_eq!(parse_duration_to_seconds("0s").unwrap(), 0);
    assert_eq!(parse_duration_to_seconds("1h0m1s").unwrap(), 3601);
    assert_eq!(parse_duration_to_seconds("2h45m").unwrap(), 9900);
}

#[test] fn order_and_repeats() {
    assert_eq!(parse_duration_to_seconds("15s30m1h").unwrap(), 5415); // order flexible
    assert!(matches!(parse_duration_to_seconds("1h1h"), Err(ParseDurationError::DuplicateUnit("h"))));
}
```

DuplicateUnit holding &'static str — need to map unit char to &str.

Error test:

```rust
#[test] fn invalid_inputs() {
    assert_eq!(parse_duration_to_seconds(""), Err(ParseDurationError::Empty));
    assert_eq!(parse_duration_to_seconds("1"), Err(ParseDurationError::MissingUnit));
    assert_eq!(parse_duration_to_seconds("1h30"), Err(ParseDurationError::MissingUnit));
    assert_eq!(parse_duration_to_seconds("h"), Err(...ExpectedDigit));
    assert_eq!(parse_duration_to_seconds("1h30x"), Err(UnknownUnit...));
    assert_eq!(parse_duration_to_seconds("1 h"), Err(ExpectedDigit with found ' '));
    assert_eq!(parse_duration_to_seconds("1h30m15s1h") ...) dup
}
```

Note: `ExpectedDigit` needs Debug/Eq for assert_eq — derive PartialEq, Eq, Debug, Clone.

Missing unit vs UnexpectedEnd: when digits are followed by end-of-input, error = MissingUnit (or "expected unit"). Let's name it `ExpectedUnit`. And for empty string → Empty. And when the first char is not a digit → ExpectedDigit.

Actually if input ends right after digits, we detect i >= bytes.len() → ExpectedUnit. Good.

Now, error for input like "1h30x": after "30", unit 'x' unknown → UnknownUnit { position: 4, unit: 'x' }.

Display impl:

```rust
impl fmt::Display for ParseDurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Empty => write!(f, "duration string is empty"),
            ExpectedDigit { position, found } => write!(f, "expected a digit at byte {position}, found {found:?}"),
            ExpectedUnit { .. } => write!(f, "expected a unit (h, m, or s) at end of input"),
            UnknownUnit { position, unit } => write!(f, "unknown unit {unit:?} at byte {position}"),
            DuplicateUnit(u) => write!(f, "duplicate unit '{u}'"),
            Overflow => write!(f, "duration overflows u64 seconds"),
        }
    }
}
impl std::error::Error for ParseDurationError {}
```

Position: maybe report character position instead of byte? Byte index is fine but let's report byte offset; document it. Actually for messages, char index may be friendlier. I'll keep byte offset and mention ASCII-only in practice. Hmm, could compute char position easily. Let's just keep bytes and name field `byte_index`.

Also implement FromStr.

Also maybe include a bonus: parsing returns `Result<u64, ...>`; alternative helper returning `std::time::Duration`. I can add a small wrapper function `fn parse_to_std_duration`. Keep it optional but nice.

Let me also handle plus sign / negative? No.

Write the full code with explanation and test commands. Also mention using cargo test.

One more consideration: allow underscores in numbers? No.

Let me finalize the code.

```rust
//! Parsing of compact duration strings such as `"1h30m15s"`.

use std::fmt;
use std::str::FromStr;

/// Seconds in one hour / minute.
const SECS_PER_HOUR: u64 = 3_600;
const SECS_PER_MINUTE: u64 = 60;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseDurationError {
    Empty,
    ExpectedDigit { byte_index: usize, found: Option<char> },
    ExpectedUnit,
    UnknownUnit { byte_index: usize, found: char },
    DuplicateUnit(&'static str),
    Overflow,
}
```

ExpectedDigit with Option<char>: found None means reached end (e.g. "1h" trailing? no that's ExpectedUnit). Hmm, if input is "1h" we detect after digits i>=len → ExpectedUnit. ExpectedDigit found None can't happen because we only check at loop top when i < len. So make found: char.

Actually careful: could i == len at loop top? After parsing a component we always consumed a unit char, so i could equal len → loop condition `while i < len` fails, exit. So at loop top i < len always. Good, found: char.

Now code:

```rust
pub fn parse_duration_to_seconds(input: &str) -> Result<u64, ParseDurationError> {
    if input.is_empty() {
        return Err(ParseDurationError::Empty);
    }

    let bytes = input.as_bytes();
    let mut i = 0;
    let mut total: u64 = 0;
    let mut seen = [false; 3]; // h, m, s

    while i < bytes.len() {
        // --- number ---
        let num_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == num_start {
            // Not a digit (or input exhausted, handled by loop condition).
            let found = input[i..].chars().next().unwrap();
            return Err(ParseDurationError::ExpectedDigit { byte_index: i, found });
        }
        let amount: u64 = input[num_start..i]
            .parse()
            .map_err(|_| ParseDurationError::Overflow)?;

        // --- unit ---
        let unit_index = match bytes[i] {
            b'h' => 0,
            b'm' => 1,
            b's' => 2,
            _ => {
                let found = input[i..].chars().next().unwrap();
                return Err(ParseDurationError::UnknownUnit { byte_index: i, found });
            }
        };
        i += 1; // every accepted unit is a single ASCII byte

        let multiplier = match unit_index {
            0 => SECS_PER_HOUR,
            1 => SECS_PER_MINUTE,
            _ => 1,
        };

        if seen[unit_index] {
            return Err(ParseDurationError::DuplicateUnit(unit_name(unit_index)));
        }
        seen[unit_index] = true;

        total = amount
            .checked_mul(multiplier)
            .and_then(|secs| total.checked_add(secs))
            .ok_or(ParseDurationError::Overflow)?;
    }

    // Reaching here means every component ended with a unit, so nothing is dangling.
    Ok(total)
}
```

Wait: Missing unit at end, e.g. "1h30" → after digits "30", i == len, then `match bytes[i]` panics (index out of bounds)! Need to check i < bytes.len() before indexing bytes[i]. Add:

```rust
if i == bytes.len() {
    return Err(ParseDurationError::ExpectedUnit);
}
```

Good.

Helper:
```rust
fn unit_name(index: usize) -> &'static str {
    ["h", "m", "s"][index]
}
```

FromStr impl:
```rust
impl FromStr for u64? // can't, orphan-ish? Actually u64 is foreign, FromStr is foreign trait, but the type... `impl FromStr for u64` — both foreign → error. So define newtype or provide free function only. Provide `parse_duration` free fn alias and a function taking &str. Skip FromStr to avoid complexity, or define `pub struct DurationSecs(pub u64)`. I'll skip FromStr; keep free functions.
```

I'll add:
```rust
pub fn parse_duration(input: &str) -> Result<u64, ParseDurationError> { parse_duration_to_seconds(input) }
```
Maybe not necessary. Instead add a std::time::Duration wrapper:

```rust
pub fn parse_to_std_duration(input: &str) -> Result<std::time::Duration, ParseDurationError> {
    Ok(std::time::Duration::from_secs(parse_duration_to_seconds(input)?))
}
```

Nice addition.

Now tests, including a doctest maybe. Let's write thorough tests.

Tests list:
- basic
- single components
- zero
- flexible order
- no separator/whitespace allowed
- unknown unit
- missing unit
- duplicate
- empty
- non-ascii char (e.g., "1日" → UnknownUnit with '日')
- overflow (number too big; multiplication overflow)
- max value fits: u64::MAX seconds = "18446744073709551615s" parses to u64::MAX.
- error Display smoke test.
- std duration wrapper.

Let me verify "18446744073709551615s" = u64::MAX = 18446744073709551615. Yes.

Multiplication overflow test: "4611686018427387904h" → amount * 3600 overflows? u64::MAX/3600 ≈ 5.124e15. 4.6e18 > that, so overflow. Good.

Number parse overflow: "18446744073709551616h" → parse fails → Overflow.

Test for whitespace: " 1h" → ExpectedDigit at 0 found ' '. "1h " → after 1h, i=2 <len, digits: none → ExpectedDigit found ' '. Good.

Non-ASCII: "1日" → bytes[2] is 0xE6, not h/m/s → UnknownUnit found '日'. Good.

Also test that "1H30M" uppercase is rejected (UnknownUnit) — document case sensitivity, or make it case-insensitive? Keep case-sensitive and test.

Also mention: "1h30m15s" = 3600+1800+15 = 5415. ✔

Write the answer with code block and brief explanation, plus how to run tests. Keep it reasonably concise but complete.

Let me produce final code file `duration.rs` style.

Double-check `input[i..].chars().next().unwrap()` where i is a char boundary: we only advance i over ascii digits (each 1 byte, boundaries) and over the single ASCII unit byte after we've matched it. So i is always a char boundary. ✔ Also initial num_start=0. ✔

Edge: input that's all digits like "90" → after digits i==len → ExpectedUnit. ✔

Edge: "1h30m15s1s" → duplicate 's'. ✔

Let me write the tests using assert_matches-like via matches! macro (std, no crate needed).

Final answer.

</details>
