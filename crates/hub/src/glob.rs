//! fnmatch-style globs for `source.include`, like `hf download --include`: `*` matches any run of
//! characters (also `/`), `?` one character. Patterns are matched against the whole path in the repo.

pub fn glob_match(pattern: &str, path: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let s: Vec<char> = path.chars().collect();
    let (mut pi, mut si) = (0, 0);
    // Last `*` seen and the path position it currently covers up to (for backtracking).
    let mut star: Option<(usize, usize)> = None;
    while si < s.len() {
        match p.get(pi) {
            Some('*') => {
                star = Some((pi, si));
                pi += 1;
            }
            Some(&c) if c == '?' || c == s[si] => {
                pi += 1;
                si += 1;
            }
            _ => match star {
                Some((star_pi, star_si)) => {
                    pi = star_pi + 1;
                    si = star_si + 1;
                    star = Some((star_pi, star_si + 1));
                }
                None => return false,
            },
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

#[cfg(test)]
mod tests {
    use super::glob_match;

    #[test]
    fn globs() {
        let shard = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
        assert!(glob_match("UD-Q4_K_XL/*", shard));
        assert!(glob_match("*UD-Q4_K_XL*", shard));
        assert!(!glob_match("UD-Q6_K_XL/*", shard));
        assert!(glob_match("mmproj-BF16.gguf", "mmproj-BF16.gguf"));
        assert!(!glob_match("mmproj-BF16.gguf", "x/mmproj-BF16.gguf"));
        assert!(glob_match(
            "*.Q4_K_M.gguf",
            "Huihui-Qwen4-35B-A3B-abliterated.Q4_K_M.gguf"
        ));
        assert!(glob_match("a?c", "abc"));
        assert!(!glob_match("a?c", "ac"));
        assert!(glob_match("*", ""));
        assert!(!glob_match("", "a"));
    }
}
