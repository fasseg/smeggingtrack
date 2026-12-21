//! End-to-end finder test against a local mock of SearXNG, the model server and a tab site.

use super::*;
use guitarpro::{Beat, BeatStatus, Measure, MeasureHeader, Note, NoteType, Song, Track, Voice};
use std::io::Write;
use std::net::{TcpListener, TcpStream};

fn gp5_bytes() -> Vec<u8> {
    let mut song: Song = Song::default();
    song.name = "Midnight Riff".into();
    song.tracks.clear();
    song.measure_headers.clear();
    song.measure_headers.push(MeasureHeader::default());
    let mut t: Track = Track::default();
    t.name = "Guitar".into();
    t.strings = vec![(1, 64), (2, 59), (3, 55), (4, 50), (5, 45), (6, 40)];
    t.measures.clear();
    let mut b: Beat = Beat::default();
    b.duration.value = 1;
    b.status = BeatStatus::Normal;
    let mut n: Note = Note::default();
    n.string = 6;
    n.value = 3;
    n.kind = NoteType::Normal;
    b.notes.push(n);
    let mut v: Voice = Voice::default();
    v.beats.push(b);
    let mut m: Measure = Measure::default();
    m.voices = vec![v];
    t.measures.push(m);
    song.tracks.push(t);
    song.write((5, 1, 0), None).unwrap()
}

fn respond(mut s: TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let head: String = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
}

/// Reads one request; returns (method, path).
fn read_request(s: &mut TcpStream) -> (String, String) {
    let mut buf: Vec<u8> = Vec::new();
    let mut byte: [u8; 1] = [0];
    while !buf.ends_with(b"\r\n\r\n") {
        if s.read(&mut byte).unwrap_or(0) == 0 {
            break;
        }
        buf.push(byte[0]);
    }
    let head: String = String::from_utf8_lossy(&buf).into_owned();
    let len: usize = head
        .lines()
        .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
        .unwrap_or(0);
    let mut body: Vec<u8> = vec![0; len];
    let _ = s.read_exact(&mut body);
    let mut first = head.lines().next().unwrap_or("").split_whitespace();
    (first.next().unwrap_or("").to_owned(), first.next().unwrap_or("").to_owned())
}

/// Mock server; returns (base URL, request log).
fn serve() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener: TcpListener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base: String = format!("http://{}", listener.local_addr().unwrap());
    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let (b, l) = (base.clone(), log.clone());
    let gp5: Vec<u8> = gp5_bytes();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { continue };
            let (method, path) = read_request(&mut s);
            l.lock().unwrap().push(format!("{method} {path}"));
            match (method.as_str(), path.split('?').next().unwrap_or("")) {
                ("GET", "/search") => {
                    let json: String = serde_json::json!({"results": [
                        {"title": "Midnight Riff tab - Songsterr", "url": "https://www.songsterr.com/a/wsa/demo-band-midnight-riff-tab-s1", "content": "tab"},
                        {"title": "Midnight Riff (members only)", "url": format!("{b}/private/midnight.gp5"), "content": "Guitar Pro"},
                        {"title": "Demo Band - Midnight Riff Guitar Pro tab", "url": format!("{b}/tabs/midnight.html"), "content": "Download GP5"},
                        {"title": "Unrelated", "url": format!("{b}/other.html"), "content": "nothing"}
                    ]})
                    .to_string();
                    respond(s, "200 OK", "application/json", json.as_bytes());
                }
                ("GET", "/v1/models") => respond(s, "200 OK", "application/json", br#"{"data":[{"id":"qwen3:8b"}]}"#),
                ("POST", "/v1/chat/completions") => {
                    let content: &str = "<think>songsterr looks best</think>```json\n{\"ranking\":[\
                        {\"index\":1,\"score\":0.95,\"instrument\":\"guitar\",\"format\":\"gp\",\"reason\":\"official\"},\
                        {\"index\":2,\"score\":0.9,\"format\":\"gp5\",\"reason\":\"direct file\"},\
                        {\"index\":3,\"score\":0.8,\"instrument\":\"guitar\",\"format\":\"gp5\",\"reason\":\"page with download\"}]}\n```";
                    let json: String = serde_json::json!({"choices": [{"message": {"role": "assistant", "content": content}}]}).to_string();
                    respond(s, "200 OK", "application/json", json.as_bytes());
                }
                ("GET", "/robots.txt") => respond(s, "200 OK", "text/plain", b"User-agent: *\nDisallow: /private/\n"),
                ("GET", "/tabs/midnight.html") => respond(
                    s,
                    "200 OK",
                    "text/html",
                    b"<html><body><a href=\"../files/Midnight%20Riff.gp5\">Download GP5</a></body></html>",
                ),
                ("GET", "/files/Midnight%20Riff.gp5") => respond(s, "200 OK", "application/octet-stream", &gp5),
                _ => respond(s, "404 Not Found", "text/plain", b"nope"),
            }
        }
    });
    (base, log)
}

#[test]
fn finds_permitted_tab_end_to_end() {
    let (base, log) = serve();
    let cfg: FinderConfig = FinderConfig { llm_url: format!("{base}/v1"), llm_model: "qwen3:8b".into(), search_url: base.clone() };
    let dir: PathBuf = std::env::temp_dir().join(format!("smeggingtrack-finder-{}", std::process::id()));
    let status: Mutex<FinderStatus> = Mutex::new(FinderStatus::default());
    let cancel: AtomicBool = AtomicBool::new(false);
    run(&cfg, "Demo Band Midnight Riff", &["guitar".into()], &dir, &status, &cancel, &|| {});

    let s = status.lock().unwrap();
    assert!(s.done);
    assert_eq!(s.error, None, "stage: {}", s.stage);
    let chosen: &PathBuf = s.chosen.as_ref().expect("a tab should be chosen");
    assert!(chosen.starts_with(&dir) && chosen.extension().is_some_and(|e| e == "gp5"), "{chosen:?}");
    assert!(matches!(crate::tab::load::load(chosen).unwrap(), crate::tab::TabDoc::Score(_)));

    let by_title = |t: &str| s.candidates.iter().find(|c| c.title.starts_with(t)).unwrap();
    assert!(matches!(&by_title("Midnight Riff tab - Songsterr").status, CandidateStatus::BrowserOnly(w) if w.contains("forbids")));
    assert!(matches!(&by_title("Midnight Riff (members").status, CandidateStatus::BrowserOnly(w) if w.contains("robots")));
    assert!(matches!(&by_title("Demo Band").status, CandidateStatus::Downloaded(_)));
    assert_eq!(by_title("Demo Band").reason, "page with download");
    assert_eq!(s.candidates[0].domain, "songsterr.com", "LLM order kept");

    let reqs: Vec<String> = log.lock().unwrap().clone();
    assert!(!reqs.iter().any(|r| r.contains("/private/")), "disallowed path fetched: {reqs:?}");
    assert_eq!(reqs.iter().filter(|r| r.ends_with("/robots.txt")).count(), 1, "robots cached: {reqs:?}");
    assert_eq!(reqs.iter().filter(|r| r.starts_with("GET /search")).count(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn falls_back_to_heuristic_without_model() {
    let (base, _log) = serve();
    // No model selected → heuristic ranking, still downloads.
    let cfg: FinderConfig = FinderConfig { llm_url: format!("{base}/v1"), llm_model: String::new(), search_url: base.clone() };
    let dir: PathBuf = std::env::temp_dir().join(format!("smeggingtrack-finder-h-{}", std::process::id()));
    let status: Mutex<FinderStatus> = Mutex::new(FinderStatus::default());
    run(&cfg, "Demo Band Midnight Riff", &[], &dir, &status, &AtomicBool::new(false), &|| {});
    let s = status.lock().unwrap();
    assert!(s.chosen.is_some(), "error: {:?}", s.error);
    assert!(s.error.as_deref().is_some_and(|e| e.contains("heuristic")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_and_models() {
    let (base, _log) = serve();
    assert_eq!(list_models(&format!("{base}/v1")).unwrap(), vec!["qwen3:8b".to_owned()]);
    let cfg: FinderConfig = FinderConfig { llm_url: format!("{base}/v1"), llm_model: "qwen3:8b".into(), search_url: base };
    let text: String = check(&cfg).unwrap();
    assert!(text.contains("Search OK") && text.contains("available"), "{text}");
    let bad: FinderConfig = FinderConfig { search_url: "http://127.0.0.1:1".into(), ..cfg };
    assert!(check(&bad).is_err());
}

#[test]
fn blocklist_matches_subdomains() {
    assert!(blocked("songsterr.com"));
    assert!(blocked("tabs.ultimate-guitar.com"));
    assert!(blocked("musescore.com"));
    assert!(!blocked("notsongsterr.com"));
    assert!(!blocked("example.org"));
}
