use anyhow::{Context, Result};
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::{fs, io::{Read, Write}, path::Path, process::Command, time::Duration};

const MODELS: &[(&str, &str)] = &[
    ("yunet_2023_mar.onnx", "https://huggingface.co/facefusion/models-3.6.0/resolve/main/yunet_2023_mar.onnx"),
    ("arcface_w600k_r50.onnx", "https://huggingface.co/facefusion/models-3.6.0/resolve/main/arcface_w600k_r50.onnx"),
    ("hyperswap_1a_256.onnx", "https://huggingface.co/facefusion/models-3.6.0/resolve/main/hyperswap_1a_256.onnx"),
    ("NSFWGuard.onnx", "https://huggingface.co/facefusion/models-3.6.0/resolve/main/NSFWGuard.onnx"),
    ("fran.onnx", "https://huggingface.co/facefusion/models-3.6.0/resolve/main/fran.onnx"),
    ("styleganex_age.onnx", "https://huggingface.co/facefusion/models-3.1.0/resolve/main/styleganex_age.onnx"),
];

pub fn download_models(root: &Path) -> Result<Vec<String>> {
    fs::create_dir_all(root)?;
    let client = Client::builder().timeout(Duration::from_secs(120)).build()?;
    let mut downloaded = Vec::new();
    for (name, remote) in MODELS {
        let destination = root.join(name);
        if destination.is_file() { continue; }
        let temporary = destination.with_extension("download");
        let offset = temporary.metadata().map(|m| m.len()).unwrap_or(0);
        let mut request = client.get(*remote);
        if offset > 0 { request = request.header(reqwest::header::RANGE, format!("bytes={offset}-")); }
        let mut response = request.send().with_context(|| format!("下载模型失败：{name}"))?;
        if offset > 0 && response.status() == reqwest::StatusCode::OK { fs::remove_file(&temporary)?; return download_models(root); }
        response.error_for_status_ref().with_context(|| format!("模型源不可用：{name}"))?;
        let mut file = fs::OpenOptions::new().create(true).append(true).open(&temporary)?;
        let mut buffer = [0u8; 1024 * 1024];
        loop { let count = response.read(&mut buffer)?; if count == 0 { break; } file.write_all(&buffer[..count])?; }
        file.sync_all()?;
        fs::rename(&temporary, &destination)?;
        let mut hash = Sha256::new(); let mut input = fs::File::open(&destination)?; let mut chunk = [0u8; 1024 * 1024];
        loop { let count = input.read(&mut chunk)?; if count == 0 { break; } hash.update(&chunk[..count]); }
        downloaded.push(format!("{name}: {:x}", hash.finalize()));
    }
    Ok(downloaded)
}

pub fn download_windows_runtime(bin: &Path) -> Result<()> {
    if !cfg!(windows) { return Ok(()); }
    fs::create_dir_all(bin)?;
    let client = Client::builder().timeout(Duration::from_secs(300)).build()?;
    let files = [
        ("ffmpeg.zip", "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"),
        ("onnxruntime.zip", "https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-win-x64-1.24.4.zip"),
    ];
    for (archive, url) in files {
        let path = bin.join(archive);
        if !path.is_file() {
            let mut response = client.get(url).send()?.error_for_status()?;
            let mut file = fs::File::create(&path)?;
            response.copy_to(&mut file)?;
        }
        let input = fs::File::open(&path)?;
        let mut archive = zip::ZipArchive::new(input)?;
        for index in 0..archive.len() {
            let mut entry = archive.by_index(index)?;
            let name = entry.name().replace('\\', "/");
            let target = if name.ends_with("/ffmpeg.exe") || name.ends_with("/ffprobe.exe") {
                Some(bin.join(name.rsplit('/').next().unwrap_or_default()))
            } else if name.ends_with("/onnxruntime.dll") {
                Some(bin.join("onnxruntime.dll"))
            } else { None };
            if let Some(target) = target {
                let mut output = fs::File::create(target)?;
                std::io::copy(&mut entry, &mut output)?;
            }
        }
    }
    Ok(())
}

pub fn download_python_runtime(root: &Path) -> Result<()> {
    if !cfg!(windows) { return Ok(()); }
    fs::create_dir_all(root)?;
    let python = root.join("python.exe");
    if !python.is_file() {
        let archive = root.join("python-embed.zip");
        if !archive.is_file() {
            let mut response = Client::new().get("https://www.python.org/ftp/python/3.12.8/python-3.12.8-embed-amd64.zip").send()?.error_for_status()?;
            let mut file = fs::File::create(&archive)?;
            response.copy_to(&mut file)?;
        }
        let input = fs::File::open(&archive)?;
        let mut zip = zip::ZipArchive::new(input)?;
        for index in 0..zip.len() {
            let mut entry = zip.by_index(index)?;
            let target = root.join(entry.name());
            if let Some(parent) = target.parent() { fs::create_dir_all(parent)?; }
            let mut output = fs::File::create(target)?;
            std::io::copy(&mut entry, &mut output)?;
        }
        if let Some(pth) = fs::read_dir(root)?.filter_map(Result::ok).map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "_pth")) {
            let mut text = fs::read_to_string(&pth)?;
            if !text.lines().any(|line| line.trim() == "import site") { text.push_str("\nimport site\n"); fs::write(pth, text)?; }
        }
    }
    let get_pip = root.join("get-pip.py");
    if !get_pip.is_file() {
        let mut response = Client::new().get("https://bootstrap.pypa.io/get-pip.py").send()?.error_for_status()?;
        let mut file = fs::File::create(&get_pip)?;
        response.copy_to(&mut file)?;
    }
    let pip = Command::new(&python).args([get_pip.to_str().unwrap_or_default()]).status()?;
    anyhow::ensure!(pip.success(), "Python pip 安装失败");
    let packages = Command::new(&python).args(["-m", "pip", "install", "--disable-pip-version-check", "numpy", "opencv-python-headless", "onnxruntime"]).status()?;
    anyhow::ensure!(packages.success(), "Python worker 依赖安装失败");
    Ok(())
}
