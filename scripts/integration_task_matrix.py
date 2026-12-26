#!/usr/bin/env python3
"""Run the local real-model task matrix without copying weights into the repo."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def run(cmd, **kwargs):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def request(path, operation, kind, target, output, references=(), pixel_boost=False, backend="cpu"):
    path.write_text(json.dumps({
        "jobId": f"matrix-{operation}-{kind}", "kind": kind,
        "references": [str(p) for p in references], "target": str(target),
        "output": str(output), "operation": operation, "pixelBoost": pixel_boost,
        "backend": backend, "deviceId": 0, "threads": 1, "blend": 1.0,
        "feather": 0.28, "videoQuality": 80, "backgroundFill": "black",
    }))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ort", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--optional-models", default="")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--backend", choices=("cpu", "directml", "auto"), default="cpu")
    parser.add_argument("--fran-runtime", help="Age runtime directory containing python, native_onnx_bridge.py and fran/styleganex_age.onnx")
    args = parser.parse_args()
    if args.fran_runtime:
        runtime = Path(args.fran_runtime)
        required = [runtime / "python", runtime / "native_onnx_bridge.py"]
        if not all(path.is_file() for path in required):
            raise SystemExit("--fran-runtime must contain python and native_onnx_bridge.py")
    root = Path(__file__).resolve().parents[1]
    binary = root / "src-tauri" / "target" / "debug" / "ff-swap"
    if not binary.exists():
        raise SystemExit("build ff-swap first")
    with tempfile.TemporaryDirectory(prefix="facefusion-matrix-") as tmp:
        tmp = Path(tmp)
        models = tmp / "models"; models.mkdir()
        names = ["yunet_2023_mar.onnx", "hyperswap_1a_256.onnx", "arcface_w600k_r50.onnx", "NSFWGuard.onnx"]
        names += ["DeOldify.onnx", "MODNet.onnx", "gfpgan_1.4.onnx", "BiSeNet.onnx", "RealESRGANx2.onnx", "wav2lip_96.onnx", "live_portrait_feature_extractor.onnx", "live_portrait_motion_extractor.onnx", "live_portrait_generator.onnx", "live_portrait_stitcher.onnx"]
        optional = Path(args.optional_models) if args.optional_models else None
        for name in names:
            source = Path(args.models) / name
            if not source.exists(): source = optional / name
            if optional and not source.exists():
                matches = list(optional.rglob(name))
                source = matches[0] if matches else source
            if source.exists(): (models / name).symlink_to(source)
        source = root.parent / "head-swap-source-head.png"
        target = root.parent / "head-swap-target-light.png"
        if not source.exists() or not target.exists(): raise SystemExit("real face fixtures are missing")
        image = tmp / "target.png"; shutil.copyfile(target, image)
        reference = tmp / "reference.png"; shutil.copyfile(source, reference)
        video = tmp / "input.mp4"
        run([args.ffmpeg, "-y", "-loop", "1", "-i", str(target), "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:d=1", "-vf", "scale=416:738", "-t", "1", "-r", "2", "-shortest", "-pix_fmt", "yuv420p", str(video)], stdout=subprocess.DEVNULL)
        def execute(operation, kind, target_path, output_path, refs=(), boost=False):
            job = tmp / f"{operation}-{kind}.json"
            request(job, operation, kind, target_path, output_path, refs, boost, args.backend)
            env = None
            if args.fran_runtime:
                env = {**(env or __import__("os").environ), "FACEFUSION_FRAN_RUNTIME": args.fran_runtime}
            run([str(binary), args.ort, str(models), args.ffmpeg, args.ffprobe, str(job)], env=env)
            assert output_path.is_file() and output_path.stat().st_size > 0
        for operation in ("colorize", "background", "upscale", "enhance", "semantic"):
            execute(operation, "image", image, tmp / f"{operation}.png")
            execute(operation, "video", video, tmp / f"{operation}.mp4")
        execute("swap", "image", image, tmp / "swap.png", (reference,))
        execute("swap", "image", image, tmp / "swap-pixel-boost.png", (reference,), True)
        execute("swap", "video", video, tmp / "swap.mp4", (reference,), True)
        execute("liveportrait", "image", image, tmp / "live.png", (reference,))
        execute("liveportrait", "video", video, tmp / "live.mp4", (reference,))
        if args.fran_runtime:
            execute("age", "image", image, tmp / "age.png")
            execute("age", "video", video, tmp / "age.mp4")
        if (models / "wav2lip_96.onnx").exists():
            execute("wav2lip", "video", video, tmp / "wav2lip.mp4")
    print("task matrix passed")


if __name__ == "__main__": main()
