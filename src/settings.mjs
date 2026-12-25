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
  videoResolution: 'original',
  keepAudio: true,
  mattingModel: 'none',
  backgroundFill: 'blur',
  colorizerModel: 'none',
  colorizerBlend: 1,
  livePortraitModel: 'none',
  faceEditorEnabled: false,
  editSmile: 0, editMouthOpen: 0, editEyebrow: 0, editGazeH: 0, editGazeV: 0, editHeadPitch: 0, editHeadYaw: 0, editHeadRoll: 0,
  faceEnhancerModel: 'none', enhancerBlend: 0.8, frameEnhancerModel: 'none', frameEnhancerBlend: 0.85,
  blend: 1,
  feather: 0.28,
  hardwareEncode: true,
});
export const presets = Object.freeze({
  basic: Object.freeze({ blend: 1, feather: 0.28 }),
  soft: Object.freeze({ blend: 0.9, feather: 0.42 }),
  light: Object.freeze({ blend: 0.7, feather: 0.32 }),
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
    videoResolution: ['original', 'p1080', 'p720', 'p480'].includes(raw.videoResolution) ? raw.videoResolution : defaults.videoResolution,
    keepAudio: typeof raw.keepAudio === 'boolean' ? raw.keepAudio : defaults.keepAudio,
    mattingModel: ['none', 'modnet', 'rmbg'].includes(raw.mattingModel) ? raw.mattingModel : defaults.mattingModel,
    backgroundFill: ['blur', 'black', 'white', 'green'].includes(raw.backgroundFill) ? raw.backgroundFill : defaults.backgroundFill,
    colorizerModel: ['none', 'deoldify'].includes(raw.colorizerModel) ? raw.colorizerModel : defaults.colorizerModel,
    colorizerBlend: bounded(raw.colorizerBlend, 0, 1, defaults.colorizerBlend),
    livePortraitModel: ['none', 'onnx'].includes(raw.livePortraitModel) ? raw.livePortraitModel : defaults.livePortraitModel,
    faceEditorEnabled: typeof raw.faceEditorEnabled === 'boolean' ? raw.faceEditorEnabled : defaults.faceEditorEnabled,
    faceEnhancerModel: ['none', 'gfpgan'].includes(raw.faceEnhancerModel) ? raw.faceEnhancerModel : defaults.faceEnhancerModel, enhancerBlend: bounded(raw.enhancerBlend, 0, 1, defaults.enhancerBlend), frameEnhancerModel: ['none', 'realesrgan'].includes(raw.frameEnhancerModel) ? raw.frameEnhancerModel : defaults.frameEnhancerModel, frameEnhancerBlend: bounded(raw.frameEnhancerBlend, 0, 1, defaults.frameEnhancerBlend),
    editSmile: bounded(raw.editSmile, -1, 1, defaults.editSmile), editMouthOpen: bounded(raw.editMouthOpen, -1, 1, defaults.editMouthOpen), editEyebrow: bounded(raw.editEyebrow, -1, 1, defaults.editEyebrow), editGazeH: bounded(raw.editGazeH, -1, 1, defaults.editGazeH), editGazeV: bounded(raw.editGazeV, -1, 1, defaults.editGazeV), editHeadPitch: bounded(raw.editHeadPitch, -1, 1, defaults.editHeadPitch), editHeadYaw: bounded(raw.editHeadYaw, -1, 1, defaults.editHeadYaw), editHeadRoll: bounded(raw.editHeadRoll, -1, 1, defaults.editHeadRoll),
    blend: bounded(raw.blend, 0, 1, defaults.blend),
    feather: bounded(raw.feather, 0, 1, defaults.feather),
    hardwareEncode: typeof raw.hardwareEncode === 'boolean' ? raw.hardwareEncode : defaults.hardwareEncode,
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
