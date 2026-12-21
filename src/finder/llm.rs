//! Ranking search results with a local OpenAI-compatible model, plus heuristic fallback.

use super::SearchResult;
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq)]
pub struct Rank {
    /// 0-based index into the search results.
    pub index: usize,
    pub score: f32,
    pub instrument: String,
    pub format: String,
    pub reason: String,
}

const SYSTEM: &str = "You pick downloadable guitar/bass/drum tablature or music notation for a song from web search \
results. Prefer Guitar Pro files (.gp, .gp5, .gpx), then MusicXML, then plain-text ASCII tabs. \
Results must match the requested song (artist and title). Reply with strict JSON only.";

pub fn prompt(query: &str, instruments: &[String], results: &[SearchResult]) -> String {
    let mut s: String = format!(
        "Song: {query}\nWanted instruments: {}\n\nSearch results:\n",
        if instruments.is_empty() { "any".to_owned() } else { instruments.join(", ") }
    );
    for (i, r) in results.iter().enumerate() {
        let snippet: String = r.content.chars().take(200).collect();
        s.push_str(&format!("{}. {}\n   {}\n   {}\n", i + 1, r.title, r.url, snippet.replace('\n', " ")));
    }
    s.push_str(
        "\nRank the results that most likely contain a usable tab/notation for this exact song. \
Respond as {\"ranking\":[{\"index\":<result number>,\"score\":<0..1>,\"instrument\":\"guitar|bass|drums|full score|unknown\",\
\"format\":\"gp|gp5|gpx|musicxml|ascii|unknown\",\"reason\":\"<short>\"}]}. Omit irrelevant results.",
    );
    s
}

/// Ask the model; returns the raw assistant text.
pub fn complete(agent: &ureq::Agent, llm_url: &str, model: &str, user: &str) -> Result<String> {
    anyhow::ensure!(!model.trim().is_empty(), "no local model selected (see Settings)");
    let url: String = format!("{}/chat/completions", llm_url.trim_end_matches('/'));
    let mut body: Value = json!({
        "model": model,
        "temperature": 0,
        "stream": false,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
    });
    let send = |b: &Value| -> std::result::Result<String, ureq::Error> {
        agent
            .post(&url)
            .content_type("application/json")
            .send(b.to_string())?
            .body_mut()
            .with_config()
            .limit(8 << 20)
            .read_to_string()
    };
    let text: String = match send(&body) {
        // Some servers reject response_format; retry without it.
        Err(ureq::Error::StatusCode(400)) => {
            if let Some(o) = body.as_object_mut() {
                o.remove("response_format");
            }
            send(&body)
        }
        r => r,
    }
    .with_context(|| format!("local model request to {url}"))?;
    let v: Value = serde_json::from_str(&text).context("model reply is not JSON")?;
    v.pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("model reply has no message content"))
}

/// First balanced JSON object in `text`, skipping <think> blocks and code fences.
pub fn extract_json(text: &str) -> Option<Value> {
    let mut t: String = text.to_owned();
    while let Some(start) = t.find("<think>") {
        let end: usize = t[start..].find("</think>").map_or(t.len(), |e| start + e + "</think>".len());
        t.replace_range(start..end, "");
    }
    let bytes: &[u8] = t.as_bytes();
    let mut from: usize = 0;
    while let Some(off) = t[from..].find('{') {
        let start: usize = from + off;
        let (mut depth, mut in_str, mut esc): (i32, bool, bool) = (0, false, false);
        for (i, &b) in bytes.iter().enumerate().skip(start) {
            if in_str {
                match b {
                    _ if esc => esc = false,
                    b'\\' => esc = true,
                    b'"' => in_str = false,
                    _ => {}
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        if let Ok(v) = serde_json::from_str::<Value>(&t[start..=i]) {
                            return Some(v);
                        }
                        break;
                    }
                }
                _ => {}
            }
        }
        from = start + 1;
    }
    None
}

/// Parse the model's ranking; indices are 1-based in the prompt.
pub fn parse_ranking(text: &str, n_results: usize) -> Result<Vec<Rank>> {
    let v: Value = extract_json(text).ok_or_else(|| anyhow!("no JSON in model reply"))?;
    let list: &Vec<Value> = v
        .get("ranking")
        .or_else(|| v.get("results"))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("model reply lacks a \"ranking\" array"))?;
    let s = |item: &Value, k: &str| item.get(k).and_then(Value::as_str).unwrap_or("").to_owned();
    let mut out: Vec<Rank> = Vec::new();
    for item in list {
        let idx: Option<usize> = item
            .get("index")
            .and_then(|x| x.as_u64().or_else(|| x.as_str().and_then(|s| s.trim().parse().ok())))
            .map(|x| x as usize);
        let Some(idx) = idx.filter(|i| (1..=n_results).contains(i)) else { continue };
        if out.iter().any(|r| r.index == idx - 1) {
            continue;
        }
        let score: f32 = item
            .get("score")
            .and_then(|x| x.as_f64().or_else(|| x.as_str().and_then(|s| s.trim().parse().ok())))
            .unwrap_or(0.5) as f32;
        out.push(Rank {
            index: idx - 1,
            score: score.clamp(0.0, 1.0),
            instrument: s(item, "instrument"),
            format: s(item, "format"),
            reason: s(item, "reason"),
        });
    }
    Ok(out)
}

/// Fallback score from query words, file extensions and instrument words.
pub fn heuristic(query: &str, instruments: &[String], results: &[SearchResult]) -> Vec<Rank> {
    let words: Vec<String> = query.split_whitespace().map(|w| w.to_lowercase()).filter(|w| w.len() > 1).collect();
    let mut ranks: Vec<Rank> = results
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let hay: String = format!("{} {} {}", r.title, r.url, r.content).to_lowercase();
            let hits: usize = words.iter().filter(|w| hay.contains(w.as_str())).count();
            let mut score: f32 = if words.is_empty() { 0.3 } else { 0.6 * hits as f32 / words.len() as f32 };
            let url: String = r.url.to_lowercase();
            let format: &str = if [".gp5", ".gpx", ".gp4", ".gp3", ".gp"].iter().any(|e| url.split('?').next().unwrap_or("").ends_with(e)) {
                score += 0.25;
                "gp"
            } else if url.contains(".mxl") || url.contains("musicxml") {
                score += 0.2;
                "musicxml"
            } else if hay.contains("guitar pro") || hay.contains("tab") {
                score += 0.1;
                "unknown"
            } else {
                "unknown"
            };
            let inst: String = instruments.iter().find(|w| hay.contains(&w.to_lowercase())).cloned().unwrap_or_default();
            if !inst.is_empty() {
                score += 0.05;
            }
            Rank {
                index: i,
                score: score.min(1.0),
                instrument: inst,
                format: format.to_owned(),
                reason: format!("heuristic: {hits}/{} query words", words.len()),
            }
        })
        .collect();
    ranks.sort_by(|a, b| b.score.total_cmp(&a.score));
    ranks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn res(title: &str, url: &str) -> SearchResult {
        SearchResult { title: title.into(), url: url.into(), content: String::new() }
    }

    #[test]
    fn extracts_json_from_wrapped_replies() {
        let think: &str = "<think>maybe {\"ranking\": nope}</think>\nHere you go:\n```json\n{\"ranking\":[{\"index\":2,\"score\":0.9}]}\n```";
        let v: Value = extract_json(think).unwrap();
        assert_eq!(v["ranking"][0]["index"], 2);
        let braces: &str = r#"{"ranking":[{"index":1,"reason":"has } and { in text"}]} trailing"#;
        assert_eq!(extract_json(braces).unwrap()["ranking"][0]["reason"], "has } and { in text");
        assert!(extract_json("no json here").is_none());
    }

    #[test]
    fn parses_ranking_tolerantly() {
        let txt: &str = r#"{"ranking":[{"index":"2","score":"0.8","format":"gp5"},{"index":9},{"index":1},{"index":2}]}"#;
        let r: Vec<Rank> = parse_ranking(txt, 3).unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].index, r[0].score, r[0].format.as_str()), (1, 0.8, "gp5"));
        assert_eq!((r[1].index, r[1].score), (0, 0.5));
        assert!(parse_ranking("{\"other\":1}", 3).is_err());
    }

    #[test]
    fn heuristic_prefers_matching_files() {
        let results: Vec<SearchResult> = vec![
            res("Unrelated page", "http://a/x.html"),
            res("Demo Band - Midnight Riff (Guitar Pro)", "http://b/midnight-riff.gp5"),
        ];
        let r: Vec<Rank> = heuristic("Demo Band Midnight Riff", &["guitar".into()], &results);
        assert_eq!(r[0].index, 1);
        assert!(r[0].score > r[1].score);
    }
}
