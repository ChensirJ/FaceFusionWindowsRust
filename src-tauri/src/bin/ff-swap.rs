//! Dev/CI entry point; the installer only includes the GUI.
use anyhow::{ensure, Context, Result};
use facefusion_win::{
    engine::session,
    jobs::{self, Request, Resources},
};
use std::{
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc},
};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        args.len() == 5,
        "Usage: ff-swap <ort library> <models> <ffmpeg> <ffprobe> <request.json>"
    );
    let request: Request =
        serde_json::from_slice(&std::fs::read(&args[4])?).context("Invalid job request")?;
    session::init_library(&std::fs::canonicalize(&args[0])?)?;
    let resources = Resources {
        models: PathBuf::from(&args[1]),
        ffmpeg: PathBuf::from(&args[2]),
        ffprobe: PathBuf::from(&args[3]),
    };
    let result = jobs::run(
        request,
        resources,
        Arc::new(AtomicBool::new(false)),
        |val| {
            if let Ok(line) = serde_json::to_string(&val) {
                eprintln!("{line}");
            }
        },
    )?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
