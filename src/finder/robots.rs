//! Minimal robots.txt (RFC 9309) parser and matcher.

/// Product token we identify as in robots.txt groups.
pub const UA_TOKEN: &str = "smeggingtrack";

#[derive(Debug, Clone)]
struct Rule {
    allow: bool,
    pattern: String,
}

#[derive(Debug, Clone, Default)]
pub struct Robots {
    rules: Vec<Rule>,
    /// Everything disallowed (e.g. robots.txt unreachable).
    deny_all: bool,
}

impl Robots {
    pub fn allow_all() -> Self {
        Self::default()
    }

    pub fn deny_all() -> Self {
        Self { rules: Vec::new(), deny_all: true }
    }

    /// Keeps the rules of the most specific group: ours if present, else "*".
    pub fn parse(text: &str) -> Self {
        let mut ours: Vec<Rule> = Vec::new();
        let mut star: Vec<Rule> = Vec::new();
        let mut have_ours: bool = false;
        // Agents of the current group; a new UA line after rules starts a new group.
        let mut agents: Vec<String> = Vec::new();
        let mut in_rules: bool = false;
        for raw in text.lines() {
            let line: &str = raw.split('#').next().unwrap_or("").trim();
            let Some((key, value)) = line.split_once(':') else { continue };
            let key: String = key.trim().to_ascii_lowercase();
            let value: &str = value.trim();
            match key.as_str() {
                "user-agent" => {
                    if in_rules {
                        agents.clear();
                        in_rules = false;
                    }
                    let a: String = value.to_ascii_lowercase();
                    if a == UA_TOKEN {
                        have_ours = true;
                    }
                    agents.push(a);
                }
                "allow" | "disallow" => {
                    in_rules = true;
                    // Empty Disallow means "allow everything": no rule needed.
                    if value.is_empty() {
                        continue;
                    }
                    let rule: Rule = Rule { allow: key == "allow", pattern: value.to_owned() };
                    if agents.iter().any(|a| a == UA_TOKEN) {
                        ours.push(rule.clone());
                    }
                    if agents.iter().any(|a| a == "*") {
                        star.push(rule);
                    }
                }
                _ => {}
            }
        }
        Self { rules: if have_ours { ours } else { star }, deny_all: false }
    }

    /// `path` is path + optional query, starting with '/'.
    pub fn allowed(&self, path: &str) -> bool {
        if path == "/robots.txt" {
            return true;
        }
        if self.deny_all {
            return false;
        }
        // Longest match wins; on tie Allow wins.
        let mut best: Option<(usize, bool)> = None;
        for r in &self.rules {
            if pattern_matches(&r.pattern, path) {
                let len: usize = r.pattern.len();
                best = match best {
                    Some((l, a)) if l > len || (l == len && a) => Some((l, a)),
                    _ => Some((len, r.allow)),
                };
            }
        }
        best.is_none_or(|(_, allow)| allow)
    }
}

/// Prefix match with `*` wildcards and optional trailing `$` anchor.
fn pattern_matches(pattern: &str, path: &str) -> bool {
    let (pat, anchored): (&str, bool) = match pattern.strip_suffix('$') {
        Some(p) => (p, true),
        None => (pattern, false),
    };
    let parts: Vec<&str> = pat.split('*').collect();
    let mut pos: usize = 0;
    for (i, part) in parts.iter().enumerate() {
        if i == 0 {
            if !path.starts_with(part) {
                return false;
            }
            pos = part.len();
            continue;
        }
        let last: bool = i == parts.len() - 1;
        if last && anchored {
            // Final segment must sit at the end.
            return path.len() >= pos + part.len() && path.ends_with(part);
        }
        match path[pos..].find(part) {
            Some(off) => pos += off + part.len(),
            None => return false,
        }
    }
    !anchored || pos == path.len() || pat.ends_with('*')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn star_group_and_longest_match() {
        let r: Robots = Robots::parse("User-agent: *\nDisallow: /private/\nAllow: /private/ok/\nDisallow: /*.php$\n");
        assert!(r.allowed("/tabs/a.gp5"));
        assert!(!r.allowed("/private/a.gp5"));
        assert!(r.allowed("/private/ok/a.gp5"));
        assert!(!r.allowed("/x/index.php"));
        assert!(r.allowed("/x/index.php?y=1"));
    }

    #[test]
    fn specific_group_wins() {
        let txt: &str = "User-agent: *\nDisallow: /\n\nUser-agent: SmeggingTrack\nDisallow: /nope/\n";
        let r: Robots = Robots::parse(txt);
        assert!(r.allowed("/tabs/a.gp5"));
        assert!(!r.allowed("/nope/a"));
    }

    #[test]
    fn grouped_agents_and_empty_disallow() {
        let r: Robots = Robots::parse("User-agent: googlebot\nUser-agent: *\nDisallow:\n");
        assert!(r.allowed("/anything"));
        let r: Robots = Robots::parse("User-agent: googlebot\nDisallow: /\n");
        assert!(r.allowed("/anything"), "other bots' rules don't apply");
        let r: Robots = Robots::parse("User-agent: *\nDisallow: /\n# comment\nAllow: /robots.txt\n");
        assert!(!r.allowed("/a"));
        assert!(Robots::deny_all().allowed("/robots.txt"));
        assert!(!Robots::deny_all().allowed("/a"));
    }

    #[test]
    fn wildcards() {
        assert!(pattern_matches("/a*/b", "/a/x/b/c"));
        assert!(pattern_matches("/*.gp5$", "/x/y.gp5"));
        assert!(!pattern_matches("/*.gp5$", "/x/y.gp5?dl=1"));
        assert!(pattern_matches("/", "/anything"));
    }
}
