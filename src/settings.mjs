export const defaults = Object.freeze({
  backend: 'auto',
  deviceId: 0,
  threads: 4,
  // YuNet score threshold. Keep the conservative engine default while making
  // the detector sensitivity explicit (FaceFusion calls this face detector
  // score).
  confidence: 0.75,
  // Face selection mirrors the options already implemented by the Rust
  // detector.  The index is zero based (0 is the first face after sorting).
  faceIndex: 0,
  faceMode: 'one',
  faceOrder: 'largest',
  maskMode: 'oval',
  colorTransfer: false,
  colorTransferStrength: 0.65,
  videoCodec: 'h264',
  videoQuality: 80,
  blend: 1,
  feather: 0.28,
  hardwareEncode: true,
  pixelBoost: false,
  livePortraitPitch: 0,
  livePortraitYaw: 0,
  livePortraitRoll: 0,
  livePortraitSmile: 0,
  livePortraitMouthOpen: 0,
  livePortraitEyebrow: 0,
  livePortraitGazeH: 0,
  livePortraitGazeV: 0,
  maskScale: 1,
  maskPadding: [0, 0, 0, 0],
  ageDirection: 0,
  operation: 'swap',
  backgroundFill: 'black',
  trimStart: 0,
  trimEnd: 0,
});
export const presets = Object.freeze({
  basic: Object.freeze({ blend: 1, feather: 0.28 }),
  soft: Object.freeze({ blend: 0.9, feather: 0.42 }),
  light: Object.freeze({ blend: 0.7, feather: 0.32 }),
  portrait: Object.freeze({ blend: 0.92, feather: 0.24, confidence: 0.78, maskMode: 'oval', colorTransfer: true, colorTransferStrength: 0.45 }),
  group: Object.freeze({ blend: 0.88, feather: 0.34, faceMode: 'many', confidence: 0.7, maskMode: 'oval', colorTransfer: true, colorTransferStrength: 0.55 }),
  vintagePhoto: Object.freeze({ blend: 0.82, feather: 0.46, confidence: 0.65, maskMode: 'box', colorTransfer: true, colorTransferStrength: 0.8 }),
  smoothVideo: Object.freeze({ blend: 0.9, feather: 0.38, confidence: 0.72, colorTransfer: true, colorTransferStrength: 0.5, videoQuality: 82, hardwareEncode: true }),
  transitionVideo: Object.freeze({ blend: 0.84, feather: 0.44, confidence: 0.62, faceMode: 'many', colorTransfer: true, colorTransferStrength: 0.65, videoQuality: 86, hardwareEncode: true }),
  highQualityVideo: Object.freeze({ blend: 0.96, feather: 0.3, confidence: 0.78, colorTransfer: true, colorTransferStrength: 0.4, videoQuality: 94, hardwareEncode: false }),
});
export const backends = Object.freeze(['auto', 'cpu', 'directml']);
export const faceModes = Object.freeze(['one', 'many']);
export const faceOrders = Object.freeze(['largest', 'left-to-right', 'top-to-bottom']);
export const maskModes = Object.freeze(['oval', 'box']);

function bounded(value, min, max, fallback, integer = false) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
  const result = Math.min(max, Math.max(min, value));
  return integer ? Math.round(result) : result;
}

export function sanitizeSettings(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new Error('Invalid settings.');
  return {
    backend: backends.includes(raw.backend) ? raw.backend : defaults.backend,
    operation: ['swap', 'colorize', 'background', 'upscale', 'enhance', 'semantic', 'liveportrait', 'wav2lip', 'debugger', 'age'].includes(raw.operation) ? raw.operation : defaults.operation,
    backgroundFill: ['transparent', 'black', 'white', 'green'].includes(raw.backgroundFill) ? raw.backgroundFill : defaults.backgroundFill,
    deviceId: bounded(raw.deviceId, 0, 63, defaults.deviceId, true),
    threads: bounded(raw.threads, 1, 4, defaults.threads, true),
    confidence: bounded(raw.confidence, 0.2, 1, defaults.confidence),
    faceIndex: bounded(raw.faceIndex, 0, 63, defaults.faceIndex, true),
    faceMode: faceModes.includes(raw.faceMode) ? raw.faceMode : defaults.faceMode,
    faceOrder: faceOrders.includes(raw.faceOrder) ? raw.faceOrder : defaults.faceOrder,
    maskMode: maskModes.includes(raw.maskMode) ? raw.maskMode : defaults.maskMode,
    colorTransfer: typeof raw.colorTransfer === 'boolean' ? raw.colorTransfer : defaults.colorTransfer,
    colorTransferStrength: bounded(raw.colorTransferStrength, 0, 1, defaults.colorTransferStrength),
    videoCodec: ['h264', 'hevc'].includes(raw.videoCodec) ? raw.videoCodec : defaults.videoCodec,
    videoQuality: bounded(raw.videoQuality, 10, 100, defaults.videoQuality, true),
    blend: bounded(raw.blend, 0, 1, defaults.blend),
    feather: bounded(raw.feather, 0, 1, defaults.feather),
    hardwareEncode: typeof raw.hardwareEncode === 'boolean' ? raw.hardwareEncode : defaults.hardwareEncode,
    pixelBoost: typeof raw.pixelBoost === 'boolean' ? raw.pixelBoost : defaults.pixelBoost,
    livePortraitPitch: bounded(raw.livePortraitPitch, -1, 1, defaults.livePortraitPitch),
    livePortraitYaw: bounded(raw.livePortraitYaw, -1, 1, defaults.livePortraitYaw),
    livePortraitRoll: bounded(raw.livePortraitRoll, -1, 1, defaults.livePortraitRoll),
    livePortraitSmile: bounded(raw.livePortraitSmile, -1, 1, defaults.livePortraitSmile),
    livePortraitMouthOpen: bounded(raw.livePortraitMouthOpen, -1, 1, defaults.livePortraitMouthOpen),
    livePortraitEyebrow: bounded(raw.livePortraitEyebrow, -1, 1, defaults.livePortraitEyebrow),
    livePortraitGazeH: bounded(raw.livePortraitGazeH, -1, 1, defaults.livePortraitGazeH),
    livePortraitGazeV: bounded(raw.livePortraitGazeV, -1, 1, defaults.livePortraitGazeV),
    maskScale: bounded(raw.maskScale, 0.5, 1.5, defaults.maskScale),
    maskPadding: Array.isArray(raw.maskPadding) && raw.maskPadding.length === 4 ? raw.maskPadding.map(v => bounded(v, -1, 1, 0)) : defaults.maskPadding,
    ageDirection: bounded(raw.ageDirection, -100, 100, defaults.ageDirection),
    trimStart: bounded(raw.trimStart, 0, 86400, defaults.trimStart),
    trimEnd: bounded(raw.trimEnd, 0, 86400, defaults.trimEnd),
  };
}

// Convert UI settings into the strict Tauri request shape. `faceMode` is a
// presentation choice in the Vue form; the Rust engine receives a boolean so
// that older request JSON can continue to default to one face.
export function requestSettings(raw) {
  const { faceMode, ...safe } = sanitizeSettings(raw);
  return { ...safe, allFaces: faceMode === 'many' };
}

export function parsePreset(text) {
  const envelope = JSON.parse(text);
  if (envelope?.schema !== 'facefusion-origin-settings-v1') throw new Error('Unsupported settings version.');
  return sanitizeSettings(envelope.settings);
}

export function encodePreset(settings) {
  return JSON.stringify({ schema: 'facefusion-origin-settings-v1', settings: sanitizeSettings(settings) }, null, 2) + '\n';
}

export function basename(path) {
  return (path ?? '').split(/[\\/]+/).at(-1) || '';
}
export function suggestedName(path, kind) {
  const safeStem = basename(path).replace(/\.[^.]+$/, '').trim() || 'facefusion';
  return safeStem + '_facefusion.' + (kind === 'video' ? 'mp4' : 'png');
}
export function sameFile(a, b) {
  if (!a || !b) return false;
  return a.replaceAll('\\', '/').toLowerCase() === b.replaceAll('\\', '/').toLowerCase();
}
