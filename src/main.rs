mod app;
mod decode;
mod engine;
mod mixer;
mod pipeline;
mod player;
mod separate;
mod settings;
mod store;
mod tab;

use eframe::egui;
use std::path::PathBuf;

fn main() -> eframe::Result {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if args.get(1).is_some_and(|a| a == "--separate") {
        let (Some(input), Some(out)) = (args.get(2), args.get(3)) else {
            eprintln!("usage: smeggingtrack --separate <input> <output-dir>");
            std::process::exit(2);
        };
        if let Err(e) = pipeline::run_cli(PathBuf::from(input).as_path(), PathBuf::from(out).as_path()) {
            eprintln!("error: {e:#}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.get(1).is_some_and(|a| a == "--list-devices") {
        for host in player::host_names() {
            println!("[{host}]");
            match player::output_devices(Some(&host)) {
                Ok(devs) => devs.iter().for_each(|(id, name)| println!("  {name}  ({id})")),
                Err(e) => println!("  error: {e:#}"),
            }
        }
        return Ok(());
    }
    if args.get(1).is_some_and(|a| a == "--play-test") {
        debug_play_test(args.get(2).map(PathBuf::from), args.get(3).and_then(|h| h.to_str()).map(str::to_owned));
        return Ok(());
    }
    let initial: Option<PathBuf> = args.get(1).map(PathBuf::from);
    let options: eframe::NativeOptions = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SmeggingTrack – Backing Track Creator")
            .with_app_id("smeggingtrack")
            .with_inner_size([900.0, 560.0])
            .with_min_inner_size([640.0, 420.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "smeggingtrack",
        options,
        Box::new(move |cc| Ok(Box::new(app::App::new(cc, initial)))),
    )
}

/// Debug: play 2 s, stop 2 s, play 2 s; prints position.
fn debug_play_test(input: Option<PathBuf>, host: Option<String>) {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;
    let input: PathBuf = input.expect("input");
    let dir: PathBuf = store::cache_dir(&store::hash_file(&input).unwrap()).unwrap();
    let set: mixer::StemSet = store::load_stems(&dir).unwrap().expect("not cached");
    let mx: Arc<mixer::Mixer> = Arc::new(mixer::Mixer::new());
    mx.set_stems(Some(Arc::new(set)));
    let settings: player::AudioSettings = player::AudioSettings { host, ..Default::default() };
    let p: player::Player = player::Player::start(mx.clone(), &settings).unwrap();
    eprintln!("host {} dev {} {}Hz {}", p.info.host, p.info.device, p.info.sample_rate, p.info.format);
    let step = |label: &str, ms: u64| {
        for _ in 0..(ms / 500) {
            std::thread::sleep(std::time::Duration::from_millis(500));
            eprintln!("{label}: pos {} playing {} err {:?}", mx.position_frames(), mx.playing.load(Ordering::Relaxed), p.error.lock().unwrap());
        }
    };
    mx.playing.store(true, Ordering::Relaxed);
    step("play1", 2000);
    mx.playing.store(false, Ordering::Relaxed);
    mx.seek_frames(0);
    step("stopped", 2000);
    mx.playing.store(true, Ordering::Relaxed);
    step("play2", 2000);
}
