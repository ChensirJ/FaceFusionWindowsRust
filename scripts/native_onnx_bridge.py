#!/usr/bin/env python3
"""
Persistent local stdin/stdout bridge for the 3 FaceFusion processors whose ONNX ops exceed CoreML's
rank-5 / opset-18 limits:
  1. Frame Colorizer (DDColor 512x512 LAB colorization)
  2. Age Modifier (FRAN 512x512 / StyleGANEX age editing)
  3. Face Editor & Expression Restorer (LivePortrait 3D neural face editing)

Spawned lazily by FaceFusionMac.app only when one of these 3 processors is enabled.
"""
import json
import os
import sys
import numpy as np
import cv2
import onnxruntime as ort

MODELS_DIR = os.environ.get("FACEFUSION_MODELS_SRC", os.path.expanduser("~/facefusion/.assets/models"))
SESSIONS = {}

FFHQ_512 = np.array([
    [0.37691676, 0.46864664],
    [0.62285697, 0.46912813],
    [0.50123859, 0.61331904],
    [0.39308822, 0.72541100],
    [0.61150205, 0.72490465],
], dtype=np.float32)


def get_session(filename: str) -> ort.InferenceSession:
    if filename not in SESSIONS:
        path = os.path.join(MODELS_DIR, filename)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        SESSIONS[filename] = ort.InferenceSession(path, sess_options=opts, providers=providers)
    return SESSIONS[filename]


def warp_face(img: np.ndarray, pts5: np.ndarray, size: int, scale: float = 1.0):
    dst = FFHQ_512 * float(size)
    if scale != 1.0:
        center = np.mean(pts5, axis=0)
        pts5 = center + (pts5 - center) * scale
    M, _ = cv2.estimateAffinePartial2D(pts5.astype(np.float32), dst, method=cv2.LMEDS)
    if M is None:
        M = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    crop = cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REPLICATE)
    return crop, M


def paste_back(base: np.ndarray, crop: np.ndarray, M: np.ndarray, blur: float = 0.25, alpha: float = 1.0) -> np.ndarray:
    h, w = base.shape[:2]
    s = crop.shape[0]
    inv_M = cv2.invertAffineTransform(M)
    warped = cv2.warpAffine(crop, inv_M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # Soft feathered mask
    mask = np.ones((s, s), dtype=np.float32)
    pad = max(4, int(s * blur * 0.5))
    mask[:pad, :] = 0
    mask[-pad:, :] = 0
    mask[:, :pad] = 0
    mask[:, -pad:] = 0
    k = max(3, int(s * blur) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0) * float(alpha)
    warped_mask = cv2.warpAffine(mask, inv_M, (w, h))[:, :, np.newaxis]
    out = warped.astype(np.float32) * warped_mask + base.astype(np.float32) * (1.0 - warped_mask)
    return np.clip(out, 0, 255).astype(np.uint8)


def run_ddcolor(img: np.ndarray, blend: float) -> np.ndarray:
    sess = get_session("ddcolor.onnx")
    orig_h, orig_w = img.shape[:2]
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
    lab_in = cv2.cvtColor((gray / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB)[:, :, :1]
    zeros = np.zeros_like(lab_in)
    rgb_l = cv2.cvtColor(np.concatenate([lab_in, zeros, zeros], axis=-1), cv2.COLOR_LAB2RGB)
    inp = cv2.resize(rgb_l, (512, 512)).transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

    ab = sess.run(None, {"input": inp})[0][0].transpose(1, 2, 0)
    ab = cv2.resize(ab, (orig_w, orig_h))

    orig_lab_l = cv2.cvtColor((img / 255.0).astype(np.float32), cv2.COLOR_BGR2LAB)[:, :, :1]
    merged_lab = np.concatenate([orig_lab_l, ab], axis=-1)
    colored = np.clip(cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR) * 255.0, 0, 255).astype(np.uint8)
    if blend < 0.99:
        colored = cv2.addWeighted(colored, blend, img, 1.0 - blend, 0)
    return colored


def run_age_modifier(img: np.ndarray, faces_pts: list, direction: float) -> np.ndarray:
    model_name = os.environ.get("FACEFUSION_AGE_MODEL", "fran.onnx")
    sess = get_session(model_name)
    if "styleganex" in model_name.lower():
        return run_styleganex_age(sess, img, faces_pts, direction)
    # direction in [-100, 100] -> FRAN expects [source_age, target_age] in [0.18, 0.85]
    out = img.copy()
    target_age = float(np.clip(0.45 + (direction / 100.0) * 0.35, 0.18, 0.85))
    dir_vec = np.array([0.45, target_age], dtype=np.float32)
    for pts in faces_pts:
        pts5 = np.array(pts, dtype=np.float32)
        crop, M = warp_face(out, pts5, 1024, scale=1.0)
        inp = (crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[np.newaxis, ...]
        res = sess.run(None, {"target": inp, "direction": dir_vec})[0][0]
        res = np.clip((res.transpose(1, 2, 0) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
        out = paste_back(out, res, M, blur=0.28, alpha=1.0)
    return out


def run_styleganex_age(sess, img: np.ndarray, faces_pts: list, direction: float) -> np.ndarray:
    out = img.copy()
    value = np.array(np.interp(direction, [-100, 100], [2.5, -2.5]), dtype=np.float32)
    for pts in faces_pts:
        face, matrix = warp_face(out, np.array(pts, dtype=np.float32), 256, scale=0.875)
        background, background_matrix = warp_face(out, np.array(pts, dtype=np.float32), 384, scale=1.0)
        target = (face[:, :, ::-1].astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None].astype(np.float32)
        target_background = (background[:, :, ::-1].astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None].astype(np.float32)
        feeds = {item.name: target if item.name == "target" else target_background if item.name == "target_with_background" else value for item in sess.get_inputs()}
        result = sess.run(None, feeds)[0][0]
        result = np.clip((result.transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8)[:, :, ::-1]
        result = cv2.resize(result, (1536, 1536), interpolation=cv2.INTER_AREA)
        scaled_matrix = background_matrix.copy()
        scaled_matrix[:, :2] *= 4.0
        out = paste_back(out, result, scaled_matrix, blur=0.28, alpha=1.0)
    return out


def create_rotation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    p = np.radians(pitch)
    y = np.radians(yaw)
    r = np.radians(roll)
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]], dtype=np.float32)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]], dtype=np.float32)
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]], dtype=np.float32)
    return (rz @ ry @ rx).astype(np.float32)


def run_live_portrait_editor(img: np.ndarray, faces_pts: list, params: dict) -> np.ndarray:
    feat_sess = get_session("live_portrait_feature_extractor.onnx")
    mot_sess = get_session("live_portrait_motion_extractor.onnx")
    gen_sess = get_session("live_portrait_generator.onnx")
    stitch_sess = get_session("live_portrait_stitcher.onnx")

    smile = float(params.get("smile", 0.0))
    eyebrow = float(params.get("eyebrow", 0.0))
    gaze_h = float(params.get("gaze_h", 0.0))
    gaze_v = float(params.get("gaze_v", 0.0))
    mouth_open = float(params.get("mouth_open", 0.0))
    head_pitch = float(params.get("head_pitch", 0.0))
    head_yaw = float(params.get("head_yaw", 0.0))
    head_roll = float(params.get("head_roll", 0.0))

    out = img.copy()
    for pts in faces_pts:
        pts5 = np.array(pts, dtype=np.float32)
        crop512, M = warp_face(out, pts5, 512, scale=1.5)
        crop256 = cv2.resize(crop512, (256, 256), interpolation=cv2.INTER_AREA)
        inp = (crop256[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]

        fv = feat_sess.run(None, {"input": inp})[0]
        pitch, yaw, roll, scale, translation, expression, motion_points = mot_sess.run(None, {"input": inp})
        pitch = float(np.squeeze(pitch))
        yaw = float(np.squeeze(yaw))
        roll = float(np.squeeze(roll))

        rot_orig = create_rotation(pitch, yaw, roll)
        kp_target = scale * (motion_points @ rot_orig.T + expression) + translation

        expr = expression.copy()
        # Smile
        if smile > 0:
            expr[0, 20, 1] -= smile * 0.015
            expr[0, 14, 1] -= smile * 0.025
            expr[0, 17, 1] += smile * 0.010
            expr[0, 17, 2] += smile * 0.004
            expr[0, 3, 1] -= smile * 0.0045
            expr[0, 7, 1] -= smile * 0.0045
        elif smile < 0:
            expr[0, 14, 1] -= smile * 0.020
            expr[0, 17, 1] += smile * 0.003
            expr[0, 19, 1] += smile * 0.020
            expr[0, 19, 2] -= smile * 0.005
            expr[0, 20, 2] += smile * 0.010
            expr[0, 3, 1] += smile * 0.0045
            expr[0, 7, 1] += smile * 0.0045

        # Eyebrow
        if eyebrow > 0:
            expr[0, 1, 1] += eyebrow * 0.015
            expr[0, 2, 1] -= eyebrow * 0.020
        elif eyebrow < 0:
            expr[0, 1, 0] -= eyebrow * 0.015
            expr[0, 2, 0] += eyebrow * 0.020
            expr[0, 1, 1] += eyebrow * 0.005
            expr[0, 2, 1] -= eyebrow * 0.005

        # Eye gaze
        if gaze_h != 0:
            expr[0, 11, 0] += gaze_h * (0.015 if gaze_h > 0 else 0.020)
            expr[0, 15, 0] += gaze_h * (0.020 if gaze_h > 0 else 0.015)
        if gaze_v != 0:
            expr[0, 1, 1] += gaze_v * 0.0025
            expr[0, 2, 1] -= gaze_v * 0.0025
            expr[0, 11, 1] -= gaze_v * 0.010
            expr[0, 13, 1] -= gaze_v * 0.005
            expr[0, 15, 1] -= gaze_v * 0.010
            expr[0, 16, 1] -= gaze_v * 0.005

        # Mouth open / vertical
        if mouth_open != 0:
            expr[0, 19, 1] += mouth_open * 0.045
            expr[0, 20, 1] += mouth_open * 0.025

        # Head rotation
        rot_edit = create_rotation(
            pitch + head_pitch * -20.0,
            yaw + head_yaw * -45.0,
            roll + head_roll * 15.0,
        )
        kp_source = scale * (motion_points @ rot_edit.T + expr) + translation
        kp_source = stitch_sess.run(None, {"target": kp_target.astype(np.float32), "source": kp_source.astype(np.float32)})[0]

        gen = gen_sess.run(None, {
            "feature_volume": fv.astype(np.float32),
            "source": kp_source.astype(np.float32),
            "target": kp_target.astype(np.float32),
        })[0][0]
        gen_bgr = np.clip(gen.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
        out = paste_back(out, gen_bgr, M, blur=0.25, alpha=1.0)
    return out


def main():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            in_path = req["input_path"]
            out_path = req["output_path"]
            img = cv2.imread(in_path, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read {in_path}")

            if op == "colorize":
                res = run_ddcolor(img, float(req.get("blend", 1.0)))
            elif op == "age":
                res = run_age_modifier(img, req.get("faces", []), float(req.get("direction", 0.0)))
            elif op == "face_edit":
                res = run_live_portrait_editor(img, req.get("faces", []), req.get("params", {}))
            else:
                raise RuntimeError(f"Unknown op: {op}")

            cv2.imwrite(out_path, res)
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"ok": False, "error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
