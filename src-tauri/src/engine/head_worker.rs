use anyhow::{Context, Result};
use serde::{de::DeserializeOwned, Serialize};
use std::{io::{BufRead, BufReader, Write}, process::{Child, ChildStdin, ChildStdout, Command, Stdio}};

pub struct HeadWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl HeadWorker {
    pub fn spawn(python: &std::path::Path, script: &std::path::Path, args: &[(&str, &str)]) -> Result<Self> {
        Self::spawn_with_env(python, script, args, &[])
    }

    pub fn spawn_with_env(python: &std::path::Path, script: &std::path::Path, args: &[(&str, &str)], envs: &[(&str, &str)]) -> Result<Self> {
        let mut command = Command::new(python);
        command.arg("-u").arg(script);
        for (key, value) in args { command.arg(key).arg(value); }
        for (key, value) in envs { command.env(key, value); }
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().context("无法启动 HeadRuntime worker")?;
        let stdin = child.stdin.take().context("HeadRuntime worker 缺少 stdin")?;
        let stdout = child.stdout.take().context("HeadRuntime worker 缺少 stdout")?;
        Ok(Self { child, stdin, stdout: BufReader::new(stdout) })
    }

    pub fn request<T: Serialize, R: DeserializeOwned>(&mut self, request: &T) -> Result<R> {
        let mut line = serde_json::to_vec(request)?; line.push(b'\n');
        self.stdin.write_all(&line).context("写入 HeadRuntime worker 失败")?;
        self.stdin.flush()?;
        let mut response = String::new();
        let count = self.stdout.read_line(&mut response).context("读取 HeadRuntime worker 失败")?;
        anyhow::ensure!(count > 0, "HeadRuntime worker 已退出");
        let mut value: serde_json::Value = serde_json::from_str(&response).context("HeadRuntime worker 返回无效 JSON")?;
        if value.get("ready").and_then(serde_json::Value::as_bool) == Some(true) {
            response.clear();
            let count = self.stdout.read_line(&mut response).context("读取 HeadRuntime worker 失败")?;
            anyhow::ensure!(count > 0, "HeadRuntime worker 已退出");
            value = serde_json::from_str(&response).context("HeadRuntime worker 返回无效 JSON")?;
        }
        let value = serde_json::from_value(value)?;
        Ok(value)
    }

    pub fn stop(&mut self) { let _ = self.stdin.write_all(b"{\"quit\":true}\n"); let _ = self.stdin.flush(); let _ = self.child.kill(); let _ = self.child.wait(); }
}

impl Drop for HeadWorker { fn drop(&mut self) { self.stop(); } }

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    #[derive(Serialize)] struct Request { value: u32 }
    #[derive(Deserialize, Debug, PartialEq)] struct Response { value: u32 }
    #[test]
    fn json_lines_worker_round_trip() {
        let python = std::path::Path::new("/usr/bin/python3");
        if !python.is_file() { return; }
        let dir = tempfile::tempdir().unwrap(); let script = dir.path().join("worker.py");
        std::fs::write(&script, "import sys,json\nfor line in sys.stdin:\n r=json.loads(line)\n if r.get('quit'): break\n print(json.dumps({'value':r['value']+1}),flush=True)\n").unwrap();
        let mut worker = HeadWorker::spawn(python, &script, &[]).unwrap();
        assert_eq!(worker.request::<_, Response>(&Request { value: 41 }).unwrap(), Response { value: 42 });
    }
}
