// SPDX-License-Identifier: Apache-2.0
//! Number and string formatting that matches the Python reference report, so the
//! Rust report can be compared with it line by line.

/// Python `format(x, f".{prec}f")`. Rust's fixed-precision formatting is
/// correctly rounded with ties to even on the exact binary value, as Python's is.
pub fn fixed(x: f64, prec: usize) -> String {
    format!("{x:.prec$}")
}

/// Python `format(x, "g")` (6 significant digits, trailing zeros removed).
pub fn g(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    const P: i32 = 6;
    // exponent after rounding to P significant digits
    let sci = format!("{:.*e}", (P - 1) as usize, x);
    let (mant, exp) = sci
        .split_once('e')
        .expect("Rust {:e} always has an exponent");
    let exp: i32 = exp.parse().expect("integer exponent");
    if (-4..P).contains(&exp) {
        let s = fixed(x, (P - 1 - exp) as usize);
        strip_zeros(&s)
    } else {
        let m = strip_zeros(mant);
        format!("{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

fn strip_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}

/// Python `repr(list_of_ints)`, e.g. `[8]`.
pub fn int_list<T: std::fmt::Display>(v: &[T]) -> String {
    let items: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("[{}]", items.join(", "))
}

/// Python `repr(str)` for ASCII text without quotes or backslashes inside.
pub fn str_repr(s: &str) -> String {
    format!("'{s}'")
}

/// Python `repr(list_of_str)`.
pub fn str_list(v: &[String]) -> String {
    let items: Vec<String> = v.iter().map(|s| str_repr(s)).collect();
    format!("[{}]", items.join(", "))
}

/// Python `str(bool)`.
pub fn bool_(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_rounds_ties_to_even_like_python() {
        // exact binary ties: Python gives 3.438, 12.062, 0.2, 2
        assert_eq!(fixed(3.4375, 3), "3.438");
        assert_eq!(fixed(12.0625, 3), "12.062");
        assert_eq!(fixed(0.25, 1), "0.2");
        assert_eq!(fixed(2.5, 0), "2");
        assert_eq!(fixed(0.333333333333, 9), "0.333333333");
    }

    #[test]
    fn g_matches_python() {
        assert_eq!(g(25000.0), "25000");
        assert_eq!(g(1234567.0), "1.23457e+06");
        assert_eq!(g(0.0001), "0.0001");
        assert_eq!(g(0.00001), "1e-05");
        assert_eq!(g(2.5), "2.5");
        assert_eq!(g(999999.5), "1e+06");
    }

    #[test]
    fn reprs() {
        assert_eq!(int_list(&[8u16]), "[8]");
        assert_eq!(
            str_list(&["a.tif".to_string(), "b".to_string()]),
            "['a.tif', 'b']"
        );
        assert_eq!(bool_(true), "True");
    }
}
