//! URL handling, link extraction and ASCII-tab detection without an HTML parser.

/// Tab file extensions in download preference order.
pub const FILE_EXT: [&str; 9] = ["gp", "gp5", "gpx", "gp4", "gp3", "mxl", "musicxml", "xml", "mscz"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Url {
    pub scheme: String,
    /// Host with optional port, lower case.
    pub host: String,
    /// Path + query, starts with '/'.
    pub path: String,
}

impl Url {
    pub fn parse(s: &str) -> Option<Self> {
        let s: &str = s.trim();
        let (scheme, rest) = s.split_once("://")?;
        let scheme: String = scheme.to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return None;
        }
        let rest: &str = rest.split('#').next().unwrap_or("");
        let split: usize = rest.find(['/', '?']).unwrap_or(rest.len());
        let host: String = rest[..split].to_ascii_lowercase();
        // Reject userinfo and empty hosts.
        if host.is_empty() || host.contains('@') {
            return None;
        }
        let mut path: String = rest[split..].to_owned();
        if !path.starts_with('/') {
            path.insert(0, '/');
        }
        Some(Self { scheme, host, path: normalize(&path) })
    }

    /// Host without port and leading "www.".
    pub fn domain(&self) -> String {
        let h: &str = self.host.rsplit_once(':').filter(|(_, p)| p.chars().all(|c| c.is_ascii_digit())).map_or(self.host.as_str(), |(h, _)| h);
        h.trim_start_matches("www.").to_owned()
    }

    pub fn origin(&self) -> String {
        format!("{}://{}", self.scheme, self.host)
    }

    /// Path without query.
    pub fn file_path(&self) -> &str {
        self.path.split('?').next().unwrap_or("/")
    }

    /// Lower-case extension of the last path segment.
    pub fn extension(&self) -> Option<String> {
        let last: &str = self.file_path().rsplit('/').next()?;
        let (_, ext) = last.rsplit_once('.')?;
        Some(ext.to_ascii_lowercase())
    }

    pub fn resolve(&self, href: &str) -> Option<Self> {
        let href: &str = href.trim();
        if href.is_empty() || href.starts_with('#') {
            return None;
        }
        if href.contains("://") {
            return Self::parse(href);
        }
        if let Some(rest) = href.strip_prefix("//") {
            return Self::parse(&format!("{}://{rest}", self.scheme));
        }
        let lower: String = href.to_ascii_lowercase();
        if lower.starts_with("javascript:") || lower.starts_with("mailto:") || lower.starts_with("data:") {
            return None;
        }
        let path: String = if href.starts_with('/') {
            href.to_owned()
        } else if href.starts_with('?') {
            format!("{}{href}", self.file_path())
        } else {
            let dir: &str = self.file_path().rsplit_once('/').map_or("", |(d, _)| d);
            format!("{dir}/{href}")
        };
        Self::parse(&format!("{}{path}", self.origin()))
    }
}

impl std::fmt::Display for Url {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}://{}{}", self.scheme, self.host, self.path)
    }
}

/// Resolve "." and ".." segments.
fn normalize(path: &str) -> String {
    let (p, q): (&str, Option<&str>) = match path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (path, None),
    };
    let mut out: Vec<&str> = Vec::new();
    for seg in p.split('/').skip(1) {
        match seg {
            "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    let mut s: String = format!("/{}", out.join("/"));
    if let Some(q) = q {
        s.push('?');
        s.push_str(q);
    }
    s
}

pub fn decode_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&nbsp;", " ")
}

/// All href values in the document.
fn hrefs(html: &str) -> Vec<String> {
    let lower: String = html.to_ascii_lowercase();
    let mut out: Vec<String> = Vec::new();
    let mut from: usize = 0;
    while let Some(i) = lower[from..].find("href") {
        let mut j: usize = from + i + 4;
        from = j;
        let bytes: &[u8] = lower.as_bytes();
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b'=' {
            continue;
        }
        j += 1;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        let Some(&q) = bytes.get(j) else { break };
        let (start, end): (usize, usize) = if q == b'"' || q == b'\'' {
            let start: usize = j + 1;
            let Some(len) = lower[start..].find(q as char) else { break };
            (start, start + len)
        } else {
            let len: usize = lower[j..].find(|c: char| c.is_ascii_whitespace() || c == '>').unwrap_or(lower.len() - j);
            (j, j + len)
        };
        // Use original casing for the URL.
        out.push(decode_entities(&html[start..end]));
        from = end;
    }
    out
}

/// Links to tab files, best format first.
pub fn tab_links(html: &str, base: &Url) -> Vec<Url> {
    let mut found: Vec<(usize, Url)> = Vec::new();
    for h in hrefs(html) {
        let Some(u) = base.resolve(&h) else { continue };
        let Some(ext) = u.extension() else { continue };
        if let Some(rank) = FILE_EXT.iter().position(|e| *e == ext) {
            if !found.iter().any(|(_, f)| *f == u) {
                found.push((rank, u));
            }
        }
    }
    found.sort_by_key(|(r, _)| *r);
    found.into_iter().map(|(_, u)| u).collect()
}

/// Text of the first `<pre>` block that looks like ASCII tab.
pub fn ascii_tab(html: &str) -> Option<String> {
    let lower: String = html.to_ascii_lowercase();
    let mut from: usize = 0;
    while let Some(i) = lower[from..].find("<pre") {
        let open: usize = from + i;
        let content_start: usize = open + lower[open..].find('>')? + 1;
        let end: usize = content_start + lower[content_start..].find("</pre>")?;
        from = end + 6;
        let text: String = decode_entities(&strip_tags(&html[content_start..end]));
        if looks_like_tab(&text) {
            return Some(text.trim_matches('\n').to_owned());
        }
    }
    None
}

fn strip_tags(s: &str) -> String {
    let mut out: String = String::with_capacity(s.len());
    let mut in_tag: bool = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out
}

/// At least one run of 4+ consecutive string lines like "e|--3--|".
pub fn looks_like_tab(text: &str) -> bool {
    let is_string_line = |l: &str| -> bool {
        let t: &str = l.trim();
        let Some((name, rest)) = t.split_once('|') else { return false };
        let name_ok: bool = (1..=3).contains(&name.len()) && name.chars().all(|c| c.is_ascii_alphabetic() || c == '#');
        let dashes: usize = rest.chars().filter(|c| *c == '-').count();
        name_ok && dashes >= 4 && dashes * 2 >= rest.chars().count()
    };
    let mut run: usize = 0;
    let mut best: usize = 0;
    for l in text.lines() {
        if is_string_line(l) {
            run += 1;
            best = best.max(run);
        } else {
            run = 0;
        }
    }
    best >= 4
}

/// Safe file stem from arbitrary text.
pub fn sanitize(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let trimmed: String = cleaned.trim_matches('_').chars().take(60).collect();
    if trimmed.is_empty() { "tab".into() } else { trimmed }
}

/// Percent-encode a query value (space as '+').
pub fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            b' ' => "+".into(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_resolve() {
        let b: Url = Url::parse("https://www.Example.com:8080/a/b/page.html?x=1#frag").unwrap();
        assert_eq!(b.host, "www.example.com:8080");
        assert_eq!(b.domain(), "example.com");
        assert_eq!(b.path, "/a/b/page.html?x=1");
        assert_eq!(b.resolve("../f/t.gp5").unwrap().to_string(), "https://www.example.com:8080/a/f/t.gp5");
        assert_eq!(b.resolve("t.gp5").unwrap().path, "/a/b/t.gp5");
        assert_eq!(b.resolve("/root.gp").unwrap().path, "/root.gp");
        assert_eq!(b.resolve("//cdn.x.org/z.gpx").unwrap().to_string(), "https://cdn.x.org/z.gpx");
        assert!(b.resolve("javascript:void(0)").is_none());
        assert!(Url::parse("ftp://x/y").is_none());
        assert!(Url::parse("http://user@evil/").is_none());
        assert_eq!(Url::parse("http://h/x/y.GP5?dl=1").unwrap().extension().as_deref(), Some("gp5"));
    }

    #[test]
    fn extracts_tab_links_in_preference_order() {
        let html: &str = r#"<a href="score.musicxml">xml</a> <A HREF='/dl/Song.GP5'>gp5</A>
            <a href=other.html>x</a> <a href="https://cdn.example.org/t.gp?a=1&amp;b=2">gp</a>"#;
        let base: Url = Url::parse("http://site.test/tabs/song.html").unwrap();
        let links: Vec<String> = tab_links(html, &base).iter().map(Url::to_string).collect();
        assert_eq!(
            links,
            vec!["https://cdn.example.org/t.gp?a=1&b=2", "http://site.test/dl/Song.GP5", "http://site.test/tabs/score.musicxml"]
        );
    }

    #[test]
    fn detects_ascii_tab_in_pre() {
        let tab: &str = "e|-----0-----|\nB|---1---1---|\nG|-2-------2-|\nD|-----------|\nA|-----------|\nE|-----------|";
        let html: String = format!("<pre>not a tab</pre><p>x</p><pre class=\"t\"><span>{tab}</span></pre>");
        assert_eq!(ascii_tab(&html).as_deref(), Some(tab));
        assert!(ascii_tab("<pre>hello\nworld</pre>").is_none());
        let bass: &str = "G|-----|-----|\nD|--2--|-----|\nA|-----|--0--|\nE|-3---|-----|";
        assert!(looks_like_tab(bass));
    }

    #[test]
    fn sanitize_names() {
        assert_eq!(sanitize("AC/DC - Back in Black.gp5"), "AC_DC_-_Back_in_Black_gp5");
        assert_eq!(sanitize("///"), "tab");
    }
}
