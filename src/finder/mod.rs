//! Local-model tab finder: SearXNG search → local LLM ranking → polite, robots-aware download.
//! Only fetches from sites that permit it; everything else is left for the browser.

mod html;
mod llm;
mod robots;

use anyhow::{anyhow, bail, Context, Result};
use html::Url;
use robots::Robots;
use serde_json::Value;
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Sites whose terms forbid automated access; matched with subdomains.
const BLOCKLIST: [&str; 3] = ["songsterr.com", "ultimate-guitar.com", "musescore.com"];
const MAX_DOWNLOAD: u64 = 32 << 20;
const MAX_PAGE: u64 = 2 << 20;
const MAX_RESULTS: usize = 20;
const HOST_DELAY: Duration = Duration::from_millis(300);

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FinderConfig {
    /// OpenAI-compatible API base (Ollama, llama.cpp server, LM Studio).
    pub llm_url: String,
    pub llm_model: String,
    /// SearXNG base URL (JSON format must be enabled).
    pub search_url: String,
}

impl Default for FinderConfig {
    fn default() -> Self {
        Self {
            llm_url: "http://localhost:11434/v1".into(),
            llm_model: String::new(),
            search_url: "http://localhost:8888".into(),
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub enum CandidateStatus {
    Pending,
    Downloaded(PathBuf),
    BrowserOnly(String),
    Failed(String),
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct Candidate {
    pub title: String,
    pub url: String,
    pub domain: String,
    pub score: f32,
    pub instrument: String,
    pub format: String,
    pub reason: String,
    pub status: CandidateStatus,
}

#[allow(dead_code)]
#[derive(Default)]
pub struct FinderStatus {
    pub stage: String,
    pub candidates: Vec<Candidate>,
    pub done: bool,
    pub error: Option<String>,
    /// First successfully downloaded and parsed tab file.
    pub chosen: Option<PathBuf>,
}

#[allow(dead_code)]
pub struct FinderJob {
    pub status: Arc<Mutex<FinderStatus>>,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Clone, Debug)]
pub(crate) struct SearchResult {
    pub title: String,
    pub url: String,
    pub content: String,
}

impl FinderJob {
    #[allow(dead_code)]
    pub fn spawn(cfg: FinderConfig, query: String, instruments: Vec<String>, ctx: eframe::egui::Context) -> Self {
        let status: Arc<Mutex<FinderStatus>> = Arc::new(Mutex::new(FinderStatus::default()));
        let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        let (st, cn) = (status.clone(), cancel.clone());
        std::thread::spawn(move || {
            let notify = || ctx.request_repaint();
            let dir: Result<PathBuf> = download_dir();
            match dir {
                Ok(d) => run(&cfg, &query, &instruments, &d, &st, &cn, &notify),
                Err(e) => {
                    let mut s = st.lock().unwrap();
                    s.error = Some(format!("{e:#}"));
                    s.done = true;
                }
            }
            notify();
        });
        Self { status, cancel }
    }
}

fn download_dir() -> Result<PathBuf> {
    Ok(dirs::cache_dir().context("no cache dir")?.join("smeggingtrack").join("downloads"))
}

fn user_agent() -> String {
    format!("SmeggingTrack/{} (local tab finder)", env!("CARGO_PKG_VERSION"))
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .user_agent(user_agent())
        .max_redirects(5)
        .build()
        .into()
}

/// GET with a byte cap; errors include the HTTP status.
fn get_bytes(agent: &ureq::Agent, url: &str, cap: u64) -> std::result::Result<Vec<u8>, ureq::Error> {
    let mut resp = agent.get(url).header("Accept-Encoding", "identity").call()?;
    let mut buf: Vec<u8> = Vec::new();
    resp.body_mut().as_reader().take(cap + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > cap {
        return Err(ureq::Error::BodyExceedsLimit(cap));
    }
    Ok(buf)
}

#[allow(dead_code)]
pub fn list_models(llm_url: &str) -> Result<Vec<String>> {
    let url: String = format!("{}/models", llm_url.trim_end_matches('/'));
    let body: Vec<u8> = get_bytes(&agent(Duration::from_secs(10)), &url, 4 << 20).with_context(|| format!("GET {url}"))?;
    let v: Value = serde_json::from_slice(&body).context("models list is not JSON")?;
    let mut ids: Vec<String> = v
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("unexpected models response (no \"data\" array)"))?
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect();
    ids.sort();
    Ok(ids)
}

/// Connectivity test for the settings dialog.
#[allow(dead_code)]
pub fn check(cfg: &FinderConfig) -> Result<String> {
    let search: Result<usize> = search(&agent(Duration::from_secs(15)), &cfg.search_url, "test").map(|r| r.len());
    let models: Result<Vec<String>> = list_models(&cfg.llm_url);
    let mut lines: Vec<String> = Vec::new();
    match &search {
        Ok(n) => lines.push(format!("✔ Search OK ({n} results for \"test\")")),
        Err(e) => lines.push(format!("✖ Search: {e:#}")),
    }
    match &models {
        Ok(m) if cfg.llm_model.is_empty() => lines.push(format!("⚠ Model server OK ({} models) but no model selected", m.len())),
        Ok(m) if m.iter().any(|x| *x == cfg.llm_model) => lines.push(format!("✔ Model server OK, \"{}\" available", cfg.llm_model)),
        Ok(m) => lines.push(format!("⚠ Model server OK but \"{}\" not among {} models", cfg.llm_model, m.len())),
        Err(e) => lines.push(format!("✖ Model server: {e:#}")),
    }
    let text: String = lines.join("\n");
    if search.is_ok() && models.is_ok() { Ok(text) } else { Err(anyhow!(text)) }
}

fn search(agent: &ureq::Agent, base: &str, q: &str) -> Result<Vec<SearchResult>> {
    let url: String = format!("{}/search?q={}&format=json", base.trim_end_matches('/'), html::enc(q));
    let body: Vec<u8> = match get_bytes(agent, &url, 8 << 20) {
        Ok(b) => b,
        Err(ureq::Error::StatusCode(403)) => {
            bail!("SearXNG refused JSON output (HTTP 403): enable it with `search: formats: [html, json]` in settings.yml")
        }
        Err(e) => return Err(anyhow!(e)).with_context(|| format!("search request to {base}")),
    };
    let v: Value = serde_json::from_slice(&body).context("search response is not JSON")?;
    let list: &Vec<Value> = v.get("results").and_then(Value::as_array).ok_or_else(|| anyhow!("search response has no results array"))?;
    let s = |r: &Value, k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").trim().to_owned();
    Ok(list
        .iter()
        .map(|r| SearchResult { title: s(r, "title"), url: s(r, "url"), content: s(r, "content") })
        .filter(|r| Url::parse(&r.url).is_some())
        .collect())
}

fn blocked(domain: &str) -> bool {
    BLOCKLIST.iter().any(|b| domain == *b || domain.ends_with(&format!(".{b}")))
}

/// Per-run network state: robots cache and per-host politeness.
struct Net {
    agent: ureq::Agent,
    robots: HashMap<String, Robots>,
    last: HashMap<String, Instant>,
}

impl Net {
    fn wait_host(&mut self, host: &str) {
        if let Some(t) = self.last.get(host) {
            let since: Duration = t.elapsed();
            if since < HOST_DELAY {
                std::thread::sleep(HOST_DELAY - since);
            }
        }
        self.last.insert(host.to_owned(), Instant::now());
    }

    fn allowed(&mut self, u: &Url) -> bool {
        if !self.robots.contains_key(&u.host) {
            self.wait_host(&u.host);
            let r: Robots = match get_bytes(&self.agent, &format!("{}/robots.txt", u.origin()), 512 << 10) {
                Ok(b) => Robots::parse(&String::from_utf8_lossy(&b)),
                // RFC 9309: 4xx = no restrictions; 5xx / network failure = assume full disallow.
                Err(ureq::Error::StatusCode(c)) if (400..500).contains(&c) => Robots::allow_all(),
                Err(_) => Robots::deny_all(),
            };
            self.robots.insert(u.host.clone(), r);
        }
        self.robots[&u.host].allowed(&u.path)
    }

    fn fetch(&mut self, u: &Url, cap: u64) -> Result<Vec<u8>> {
        self.wait_host(&u.host);
        get_bytes(&self.agent, &u.to_string(), cap).with_context(|| format!("GET {u}"))
    }
}

enum Outcome {
    Got(PathBuf),
    Browser(String),
}

/// Try to obtain a validated tab file from one candidate URL.
fn try_candidate(net: &mut Net, url: &Url, title: &str, dir: &Path, cancel: &AtomicBool) -> Result<Outcome> {
    if blocked(&url.domain()) {
        return Ok(Outcome::Browser("site forbids automated downloads".into()));
    }
    if !net.allowed(url) {
        return Ok(Outcome::Browser("robots.txt disallows".into()));
    }
    let ext: Option<String> = url.extension().filter(|e| html::FILE_EXT.contains(&e.as_str()));
    if let Some(ext) = ext {
        return save_and_validate(&net.fetch(url, MAX_DOWNLOAD)?, url, title, &ext, dir).map(Outcome::Got);
    }
    let page: String = String::from_utf8_lossy(&net.fetch(url, MAX_PAGE)?).into_owned();
    let mut last_err: Option<anyhow::Error> = None;
    let mut disallowed: bool = false;
    for link in html::tab_links(&page, url).into_iter().take(5) {
        anyhow::ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        if blocked(&link.domain()) || !net.allowed(&link) {
            disallowed = true;
            continue;
        }
        let ext: String = link.extension().unwrap_or_default();
        match net.fetch(&link, MAX_DOWNLOAD).and_then(|b| save_and_validate(&b, &link, title, &ext, dir)) {
            Ok(p) => return Ok(Outcome::Got(p)),
            Err(e) => last_err = Some(e),
        }
    }
    if let Some(text) = html::ascii_tab(&page) {
        return save_and_validate(text.as_bytes(), url, title, "txt", dir).map(Outcome::Got);
    }
    match last_err {
        Some(e) => Err(e),
        None if disallowed => Ok(Outcome::Browser("file link not permitted for download".into())),
        None => bail!("no tab file or ASCII tab found on page"),
    }
}

fn save_and_validate(bytes: &[u8], url: &Url, title: &str, ext: &str, dir: &Path) -> Result<PathBuf> {
    use sha2::{Digest, Sha256};
    std::fs::create_dir_all(dir)?;
    let digest = Sha256::digest(url.to_string().as_bytes());
    let tag: String = digest.iter().take(4).map(|b| format!("{b:02x}")).collect();
    let path: PathBuf = dir.join(format!("{}-{tag}.{ext}", html::sanitize(title)));
    std::fs::write(&path, bytes)?;
    match crate::tab::load::load(&path) {
        Ok(_) => Ok(path),
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            Err(e.context("downloaded file is not a readable tab"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    cfg: &FinderConfig,
    query: &str,
    instruments: &[String],
    dir: &Path,
    status: &Mutex<FinderStatus>,
    cancel: &AtomicBool,
    notify: &dyn Fn(),
) {
    let set = |f: &dyn Fn(&mut FinderStatus)| {
        f(&mut status.lock().unwrap());
        notify();
    };
    let cancelled = || cancel.load(Ordering::Relaxed);
    let finish = |err: Option<String>| {
        set(&|s: &mut FinderStatus| {
            s.done = true;
            if err.is_some() {
                s.error = err.clone();
            }
            s.stage = if s.chosen.is_some() { "Tab found".into() } else { "Finished".into() };
        })
    };

    // 1. Search.
    set(&|s: &mut FinderStatus| s.stage = "Searching the web…".into());
    let web: ureq::Agent = agent(Duration::from_secs(20));
    let mut results: Vec<SearchResult> = Vec::new();
    let mut search_err: Option<anyhow::Error> = None;
    for q in [format!("{query} guitar pro tab"), format!("{query} tab musicxml")] {
        if cancelled() {
            return finish(Some("cancelled".into()));
        }
        match search(&web, &cfg.search_url, &q) {
            Ok(rs) => {
                for r in rs {
                    if results.len() < MAX_RESULTS && !results.iter().any(|x| x.url == r.url) {
                        results.push(r);
                    }
                }
            }
            Err(e) => search_err = Some(e),
        }
    }
    if results.is_empty() {
        let msg: String = search_err.map_or_else(|| "no search results".to_owned(), |e| format!("{e:#}"));
        return finish(Some(msg));
    }

    // 2. Rank with the local model, heuristic fallback.
    set(&|s: &mut FinderStatus| s.stage = format!("Asking local model to rank {} results…", results.len()));
    let mut note: Option<String> = None;
    let ranks: Vec<llm::Rank> = match llm::complete(
        &agent(Duration::from_secs(120)),
        &cfg.llm_url,
        &cfg.llm_model,
        &llm::prompt(query, instruments, &results),
    )
    .and_then(|t| llm::parse_ranking(&t, results.len()))
    {
        Ok(r) if !r.is_empty() => r,
        Ok(_) => {
            note = Some("local model found no matching result; using heuristic ranking".into());
            llm::heuristic(query, instruments, &results)
        }
        Err(e) => {
            note = Some(format!("local model unavailable ({e:#}); using heuristic ranking"));
            llm::heuristic(query, instruments, &results)
        }
    };
    if cancelled() {
        return finish(Some("cancelled".into()));
    }
    let mut order: Vec<llm::Rank> = ranks;
    order.sort_by(|a, b| b.score.total_cmp(&a.score));
    let candidates: Vec<Candidate> = order
        .iter()
        .map(|r| {
            let res: &SearchResult = &results[r.index];
            let domain: String = Url::parse(&res.url).map(|u| u.domain()).unwrap_or_default();
            let status: CandidateStatus = if blocked(&domain) {
                CandidateStatus::BrowserOnly("site forbids automated downloads".into())
            } else {
                CandidateStatus::Pending
            };
            Candidate {
                title: res.title.clone(),
                url: res.url.clone(),
                domain,
                score: r.score,
                instrument: r.instrument.clone(),
                format: r.format.clone(),
                reason: r.reason.clone(),
                status,
            }
        })
        .collect();
    let note_c: Option<String> = note.clone();
    set(&|s: &mut FinderStatus| {
        s.candidates = candidates.clone();
        s.error = note_c.clone();
    });

    // 3. Try candidates in rank order.
    let mut net: Net = Net { agent: web, robots: HashMap::new(), last: HashMap::new() };
    for i in 0..candidates.len() {
        if cancelled() {
            return finish(Some("cancelled".into()));
        }
        if candidates[i].status != CandidateStatus::Pending {
            continue;
        }
        let Some(url) = Url::parse(&candidates[i].url) else { continue };
        let title: String = candidates[i].title.clone();
        set(&|s: &mut FinderStatus| s.stage = format!("Checking {}…", url.domain()));
        let st: CandidateStatus = match try_candidate(&mut net, &url, &title, dir, cancel) {
            Ok(Outcome::Got(p)) => CandidateStatus::Downloaded(p),
            Ok(Outcome::Browser(why)) => CandidateStatus::BrowserOnly(why),
            Err(e) => CandidateStatus::Failed(format!("{e:#}")),
        };
        let got: Option<PathBuf> = match &st {
            CandidateStatus::Downloaded(p) => Some(p.clone()),
            _ => None,
        };
        set(&|s: &mut FinderStatus| {
            s.candidates[i].status = st.clone();
            if s.chosen.is_none() {
                s.chosen = got.clone();
            }
        });
        if got.is_some() {
            break;
        }
    }
    let none: bool = status.lock().unwrap().chosen.is_none();
    finish(none.then(|| {
        let msg: &str = "no downloadable tab found; open a result in your browser";
        note.map_or_else(|| msg.to_owned(), |n| format!("{n}; {msg}"))
    }));
}

#[cfg(test)]
mod tests;
