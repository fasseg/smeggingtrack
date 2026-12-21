//! Song identification and browser search links (no scraping).

use std::path::Path;

pub struct Site {
    pub label: &'static str,
    pub url: fn(&str) -> String,
}

pub const SITES: [Site; 4] = [
    Site { label: "Songsterr", url: |q| format!("https://www.songsterr.com/?pattern={}", enc(q)) },
    Site {
        label: "Ultimate Guitar",
        url: |q| format!("https://www.ultimate-guitar.com/search.php?search_type=title&value={}", enc(q)),
    },
    Site { label: "Guitar Pro files", url: |q| format!("https://duckduckgo.com/?q={}", enc(&format!("{q} guitar pro tab gp5"))) },
    Site { label: "Drum notation", url: |q| format!("https://duckduckgo.com/?q={}", enc(&format!("{q} drum tab musicxml"))) },
];

fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            b' ' => "+".into(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Search query from tags, else "Artist - Title" style file name.
pub fn query_for(path: &Path, tags: Option<(Option<String>, Option<String>)>) -> String {
    if let Some((artist, Some(title))) = tags {
        return match artist {
            Some(a) => format!("{a} {title}"),
            None => title,
        };
    }
    let stem: String = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    // Drop leading track numbers like "01 - " / "01. ".
    let trimmed: &str = stem.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ' || c == '-');
    let base: &str = if trimmed.is_empty() { &stem } else { trimmed };
    base.replace(['_', '-'], " ").split_whitespace().collect::<Vec<&str>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_from_tags_or_filename() {
        let p: &Path = Path::new("/m/03 - Some_Band - Cool Song.flac");
        assert_eq!(query_for(p, Some((Some("A".into()), Some("B".into())))), "A B");
        assert_eq!(query_for(p, Some((None, None))), "Some Band Cool Song");
        assert_eq!(query_for(Path::new("/x/1999.mp3"), None), "1999");
        assert_eq!(enc("AC/DC & Co"), "AC%2FDC+%26+Co");
    }
}
