use anyhow::{ensure, Result};
use image::RgbImage;
use serde::Serialize;
use std::{env, path::PathBuf};
use tempfile::TempDir;
use super::head_worker::HeadWorker;

/// FRAN is hosted by FaceFusionMac's native_onnx_bridge worker rather than a
/// stable standalone ONNX graph. Keep the contract explicit until a compatible
/// worker and weights are supplied.
pub struct FranRuntime {
    pub root: PathBuf,
    pub python: PathBuf,
    pub worker: PathBuf,
    pub model: PathBuf,
}

impl FranRuntime {
    pub fn resolve() -> Result<Self> {
        let root = env::var_os("FACEFUSION_FRAN_RUNTIME").map(PathBuf::from)
            .or_else(|| env::var_os("FACEFUSION_PYTHON").map(|p| PathBuf::from(p).parent().unwrap_or(std::path::Path::new(".")).to_path_buf()))
            .ok_or_else(|| anyhow::anyhow!("未配置 FRAN 年龄修改运行时（需要 FACEFUSION_FRAN_RUNTIME）"))?;
        Self::validate(&root)
    }

    pub fn validate(root: &std::path::Path) -> Result<Self> {
        let python = [root.join("python"), root.join("venv/bin/python"), root.join("venv/Scripts/python.exe")]
            .into_iter().find(|path| path.is_file()).unwrap_or_else(|| root.join("python"));
        let worker = root.join("native_onnx_bridge.py");
        let model = [root.join("FRAN.onnx"), root.join("fran.onnx"), root.join("styleganex_age.onnx"), root.join("models/fran.onnx"), root.join("models/styleganex_age.onnx"), root.parent().unwrap_or(root).join("models/fran.onnx"), root.parent().unwrap_or(root).join("models/styleganex_age.onnx")]
            .into_iter().find(|path| path.is_file()).unwrap_or_else(|| root.join("fran.onnx"));
        ensure!(python.is_file(), "FRAN 运行时缺少 python");
        ensure!(worker.is_file(), "FRAN 运行时缺少 native_onnx_bridge.py");
        ensure!(model.is_file(), "年龄运行时缺少 fran.onnx 或 styleganex_age.onnx");
        Ok(Self { root: root.to_path_buf(), python, worker, model })
    }
}

#[derive(Serialize)]
struct AgeRequest<'a> { op: &'a str, input_path: &'a str, output_path: &'a str, faces: Vec<[[f32; 2]; 5]>, direction: f32 }

pub struct FranSession { _work: TempDir, input: PathBuf, output: PathBuf, worker: HeadWorker }

impl FranSession {
    pub fn new(runtime: &FranRuntime) -> Result<Self> {
        let work = tempfile::tempdir()?;
        let input = work.path().join("input.png");
        let output = work.path().join("output.png");
        let worker = HeadWorker::spawn_with_env(&runtime.python, &runtime.worker, &[], &[("FACEFUSION_MODELS_SRC", runtime.model.parent().unwrap_or(&runtime.root).to_str().unwrap_or_default()), ("FACEFUSION_AGE_MODEL", runtime.model.file_name().and_then(|v| v.to_str()).unwrap_or("fran.onnx"))])?;
        Ok(Self { _work: work, input, output, worker })
    }

    pub fn apply(&mut self, image: &RgbImage, faces: Vec<[[f32; 2]; 5]>, direction: f32) -> Result<RgbImage> {
        image.save(&self.input)?;
        let response: serde_json::Value = self.worker.request(&AgeRequest { op: "age", input_path: self.input.to_str().unwrap_or_default(), output_path: self.output.to_str().unwrap_or_default(), faces, direction })?;
        anyhow::ensure!(response.get("ok").and_then(serde_json::Value::as_bool) == Some(true), "FRAN 年龄修改失败：{}", response.get("error").and_then(serde_json::Value::as_str).unwrap_or("unknown error"));
        Ok(image::open(&self.output)?.into_rgb8())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_fran_runtime_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        assert!(FranRuntime::validate(dir.path()).is_err());
    }

    #[test]
    fn styleganex_runtime_is_accepted_as_an_age_model() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("python"), b"").unwrap();
        std::fs::write(dir.path().join("native_onnx_bridge.py"), b"").unwrap();
        std::fs::write(dir.path().join("styleganex_age.onnx"), b"onnx").unwrap();
        let runtime = FranRuntime::validate(dir.path()).unwrap();
        assert_eq!(runtime.model.file_name().unwrap(), "styleganex_age.onnx");
    }
}
