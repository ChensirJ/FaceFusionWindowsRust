#!/usr/bin/env python3
"""Run the model-dependent Rust tests with externally supplied weights."""
import argparse
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ort", required=True)
    parser.add_argument("--models", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["FACEFUSION_RUST_ORT"] = str(Path(args.ort).resolve())
    env["FACEFUSION_RUST_MODELS"] = str(Path(args.models).resolve())
    command = [
        "cargo", "test", "--locked", "--manifest-path",
        str(root / "src-tauri/Cargo.toml"), "--no-default-features", "--", "--ignored",
    ]
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env, cwd=root)


if __name__ == "__main__":
    main()
