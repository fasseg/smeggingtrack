mod app;
mod decode;
mod engine;
mod mixer;
mod muscriptor;
mod pipeline;
mod player;
mod separate;
mod settings;
mod store;
mod tab;
mod theme;
mod toast;
mod transcribe;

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
    if args.get(1).is_some_and(|a| a == "--transcribe") {
        if let Err(e) = transcribe::run_cli(&args[2..]) {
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
    let files: Vec<PathBuf> = args.iter().skip(1).map(PathBuf::from).collect();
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
        Box::new(move |cc| Ok(Box::new(app::App::new(cc, files)))),
    )
}

