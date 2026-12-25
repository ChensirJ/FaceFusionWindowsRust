import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { encodePreset, parsePreset, requestSettings, sanitizeSettings, suggestedName, sameFile, defaults } from './settings.mjs';

test('JSON preset round-trip and unknown fields are excluded', () => {
  const x = {
    ...defaults,
    backend: 'cpu',
    blend: 0.6,
    faceIndex: 2,
    faceMode: 'many',
    faceOrder: 'left-to-right',
    maskMode: 'box',
    colorTransfer: true,
    colorTransferStrength: 0.8,
    videoCodec: 'hevc',
    videoQuality: 92,
    videoResolution: 'p720',
    keepAudio: false,
    mattingModel: 'modnet',
    backgroundFill: 'green',
    colorizerModel: 'deoldify',
    colorizerBlend: 0.75,
    path: '/local/file',
  };
  assert.deepEqual(parsePreset(encodePreset(x)), {
    ...defaults, backend: 'cpu', blend: 0.6, faceIndex: 2, faceMode: 'many',
    faceOrder: 'left-to-right', maskMode: 'box', colorTransfer: true, colorTransferStrength: 0.8, videoCodec: 'hevc', videoQuality: 92, videoResolution: 'p720', keepAudio: false, mattingModel: 'modnet', backgroundFill: 'green', colorizerModel: 'deoldify', colorizerBlend: 0.75,
  });
  assert.throws(() => parsePreset('{"schema":"old"}'));
});
test('values are bounded with conservative CPU thread limits', () => {
  assert.deepEqual(sanitizeSettings({ backend: 'invalid', blend: 3, feather: -2, threads: 32, deviceId: -1 }), {
    ...defaults, blend: 1, feather: 0, threads: 4, deviceId: 0,
  });
  assert.throws(() => sanitizeSettings([]));
});
test('face selector and mask settings reject unknown values', () => {
  assert.deepEqual(sanitizeSettings({ faceIndex: 99, faceOrder: 'diagonal', maskMode: 'region' }), {
    ...defaults, faceIndex: 63,
  });
});
test('face selection settings are constrained to engine-supported values', () => {
  assert.deepEqual(sanitizeSettings({ faceIndex: 99, faceOrder: 'invalid', maskMode: 'invalid' }), {
    ...defaults, faceIndex: 63,
  });
  assert.deepEqual(sanitizeSettings({ faceIndex: -4, faceOrder: 'left-to-right', maskMode: 'box' }), {
    ...defaults, faceIndex: 0, faceOrder: 'left-to-right', maskMode: 'box',
  });
});
test('all-face mode survives preset round-trip and unknown values fall back', () => {
  assert.equal(parsePreset(encodePreset({ ...defaults, faceMode: 'many' })).faceMode, 'many');
  assert.equal(sanitizeSettings({ faceMode: 'unsupported' }).faceMode, 'one');
});
test('detector confidence is bounded to the YuNet engine range', () => {
  assert.equal(sanitizeSettings({ confidence: 0.2 }).confidence, 0.2);
  assert.equal(sanitizeSettings({ confidence: 3 }).confidence, 1);
  assert.equal(sanitizeSettings({ confidence: -1 }).confidence, 0.2);
});
test('request payload maps UI face mode to strict Rust allFaces field', () => {
  const one = requestSettings({ ...defaults, faceMode: 'one' });
  const many = requestSettings({ ...defaults, faceMode: 'many' });
  assert.equal(one.allFaces, false);
  assert.equal(many.allFaces, true);
  assert(!('faceMode' in one));
  assert(!('faceMode' in many));
});
test('color transfer settings are sanitized and preserved in requests', () => {
  const value = sanitizeSettings({ colorTransfer: true, colorTransferStrength: 4 });
  assert.equal(value.colorTransfer, true);
  assert.equal(value.colorTransferStrength, 1);
  const request = requestSettings(value);
  assert.equal(request.colorTransfer, true);
  assert.equal(request.colorTransferStrength, 1);
});
test('video output settings are constrained', () => {
  const value = sanitizeSettings({ videoResolution: 'p720', keepAudio: false, mattingModel: 'modnet', backgroundFill: 'green' });
  assert.equal(value.videoResolution, 'p720');
  assert.equal(value.keepAudio, false);
  assert.equal(value.mattingModel, 'modnet');
  assert.equal(value.backgroundFill, 'green');
  assert.equal(sanitizeSettings({ colorizerModel: 'deoldify', colorizerBlend: 2 }).colorizerBlend, 1);
  assert.equal(sanitizeSettings({ videoResolution: '4k' }).videoResolution, 'original');
});
test('video codec and quality settings are bounded', () => {
  const value = sanitizeSettings({ videoCodec: 'hevc', videoQuality: 120 });
  assert.equal(value.videoCodec, 'hevc');
  assert.equal(value.videoQuality, 100);
  assert.equal(sanitizeSettings({ videoCodec: 'vp9', videoQuality: 1 }).videoCodec, 'h264');
  assert.equal(sanitizeSettings({ videoCodec: 'vp9', videoQuality: 1 }).videoQuality, 10);
});
test('Windows and macOS paths produce usable output defaults', () => {
  assert.equal(suggestedName('D:\\素材\\first.edit.MOV', 'video'), 'first.edit_facefusion.mp4');
  assert.equal(suggestedName('/tmp/my file.jpeg', 'image'), 'my file_facefusion.png');
  assert(sameFile('A:\\Input.JPG', 'a:/input.jpg'));
});
