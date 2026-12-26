<script setup>
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue';
import {
  Aperture, ArrowDownToLine, ArrowUpFromLine, Check, ChevronDown, CircuitBoard, CircleAlert, CircleDot,
  Clapperboard, Cpu, FolderOpen, Image as ImageIcon, Layers3, LoaderCircle, Plus, RotateCcw, ScanFace,
  ShieldCheck, SlidersHorizontal, Sparkles, Square, X,
} from 'lucide-vue-next';
import MediaPreview from './MediaPreview.vue';
import { invoke, native, subscribe } from './bridge.js';
import { strings } from './locale.js';
import { basename, defaults, encodePreset, faceModes, faceOrders, maskModes, parsePreset, presets, requestSettings, sameFile, sanitizeSettings, suggestedName } from './settings.mjs';

function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem('facefusion.win.' + key);
    localStorage.setItem('facefusion.win.' + key, value);
  } catch { /* a disabled webview store should not prevent use */ }
  return null;
}
const language = ref(store('locale') === 'en' ? 'en' : 'zh');
const l = computed(() => strings[language.value]);
watch(language, (next) => {
  document.documentElement.lang = next === 'zh' ? 'zh-CN' : 'en';
  store('locale', next);
}, { immediate: true });

const kind = ref('image');
const blank = () => ({ references: [], target: '', output: '', result: null });
const drafts = reactive({ image: blank(), video: blank() });
const draft = computed(() => drafts[kind.value]);
const tabName = computed(() => kind.value === 'image' ? l.value.photo : l.value.video);
const video = computed(() => kind.value === 'video');
const previewMode = ref('result');
const compareAmount = ref(50);
const status = ref(null);
const statusError = ref('');
const environmentPreparing = ref(false);
const checking = ref(native);
const isPicking = ref(false);
const running = ref(null);
const fullPreview = ref(false);
const screen = ref('waiting');
const detail = ref('');
const settings = reactive({ ...defaults });
const presetFile = ref(null);
const presetName = computed(() => Object.keys(presets).find((key) =>
  settings.blend === presets[key].blend && settings.feather === presets[key].feather) ?? 'custom');
try { Object.assign(settings, sanitizeSettings(JSON.parse(store('settings') ?? '{}'))); } catch { /* defaults */ }
watch(settings, (value) => store('settings', JSON.stringify(sanitizeSettings(value))), { deep: true });

let mounted = false;
let unlisten = null;
const inProgress = computed(() => !!running.value);
const busy = computed(() => inProgress.value || isPicking.value);
const targetTitle = computed(() => video.value ? l.value.targetVideo : l.value.targetImage);
const outputFormat = computed(() => {
  if (video.value) return 'MP4';
  return /\.jpe?g$/i.test(draft.value.output || draft.value.result?.output || '') ? 'JPEG' : 'PNG';
});
const runtimeIndicator = computed(() => {
  if (!native) return ['neutral', l.value.browser];
  if (checking.value) return ['neutral', l.value.checking];
  if (statusError.value) return ['warn', l.value.unavailable];
  if (!status.value?.modelsReady) return ['warn', l.value.missing];
  if (video.value && !status.value.videoReady) return ['warn', l.value.missingVideo];
  return ['ok', l.value.ready];
});
const canStart = computed(() => native && !busy.value && status.value?.modelsReady &&
  (!video.value || status.value.videoReady) &&
  !!draft.value.target && (settings.operation !== 'swap' || draft.value.references.length > 0));
const progress = computed(() => {
  const job = running.value;
  if (!job || !Number.isFinite(job.done) || !Number.isFinite(job.total) || job.total <= 0) return null;
  return Math.max(0, Math.min(100, Math.round(100 * job.done / job.total)));
});
const progressMessage = computed(() => {
  const job = running.value;
  if (!job) return '';
  if (job.cancelRequested) return l.value.canceling;
  if (job.message) return job.message;
  return ({
    preparing: l.value.prepared,
    loading: l.value.modelLoad,
    detecting: l.value.detect,
    encoding: l.value.encodePhase,
  })[job.phase] || l.value.waitingBackend;
});
const screenText = computed(() => !native ? l.value.browserHelp :
  screen.value === 'waiting' && canStart.value ? l.value.readyRun :
    (screen.value === 'saved' ? l.value.completed : screen.value === 'error' ? l.value.error :
      screen.value === 'canceled' ? l.value.canceled : l.value.waiting));

function clearNotices() {
  screen.value = draft.value.result ? 'saved' : 'waiting';
  detail.value = '';
}
function switchTab(next) {
  if (busy.value || kind.value === next) return;
  kind.value = next;
  previewMode.value = 'result';
  compareAmount.value = 50;
  clearNotices();
}
function changePreview(mode) {
  previewMode.value = mode;
  compareAmount.value = 50;
}
function describeError(error) {
  if (typeof error === 'string') return error;
  return error?.message ?? l.value.unknown;
}
function reportError(error) {
  screen.value = 'error';
  detail.value = describeError(error);
}
async function checkStatus() {
  if (!native) return;
  checking.value = true;
  statusError.value = '';
  try { status.value = await invoke('get_status'); }
  catch (error) { statusError.value = describeError(error); status.value = null; }
  finally { checking.value = false; }
}
async function prepareEnvironment() {
  environmentPreparing.value = true;
  statusError.value = '';
  try { await invoke('prepare_environment'); await checkStatus(); }
  catch (error) { statusError.value = describeError(error); }
  finally { environmentPreparing.value = false; }
}
onMounted(async () => {
  mounted = true;
  prepareEnvironment();
  try {
    const stop = await subscribe('job-progress', (event) => {
      if (!running.value || event.jobId !== running.value.id) return;
      Object.assign(running.value, {
        phase: event.phase ?? running.value.phase,
        done: event.done ?? running.value.done,
        total: event.total ?? running.value.total,
        message: event.message ?? '',
      });
    });
    if (mounted) unlisten = stop;
    else stop();
  } catch {
    // Processing is still possible; indeterminate progress reflects missing events.
  }
  checkStatus();
});
onBeforeUnmount(() => { mounted = false; unlisten?.(); });

async function pick(which) {
  if (!native || busy.value) return;
  const tab = kind.value;
  const current = drafts[tab];
  isPicking.value = true;
  try {
    const output = which === 'output';
    const selection = await invoke('pick_files', {
      kind: output ? `${tab}-output` : which,
      suggestedName: output ? suggestedName(current.target, tab) : null,
    });
    if (!Array.isArray(selection) || selection.length === 0) return;
    if (output) {
      if (!(tab === 'video' ? /\.mp4$/i : /\.(png|jpe?g)$/i).test(selection[0])) {
        throw new Error(l.value.checkExt + (tab === 'video' ? '.mp4' : '.png / .jpg / .jpeg'));
      }
      if (sameFile(current.target, selection[0]) || current.references.some((refPath) => sameFile(refPath, selection[0]))) {
        throw new Error(language.value === 'zh' ? '输出文件不能覆盖输入素材。' : 'Output cannot overwrite an input file.');
      }
      current.output = selection[0];
    } else if (which === 'reference') {
      current.references = [...new Set([...current.references, ...selection])].slice(0, 8);
      current.result = null;
    } else {
      current.target = selection[0];
      current.output = '';
      current.result = null;
      previewMode.value = 'result';
    }
    clearNotices();
  } catch (error) { reportError(error); }
  finally { isPicking.value = false; }
}
function removeReference(path) {
  if (busy.value) return;
  draft.value.references = draft.value.references.filter((value) => value !== path);
  draft.value.result = null;
  clearNotices();
}

async function start() {
  if (!canStart.value) return;
  if (!draft.value.output) await pick('output');
  if (!canStart.value || !draft.value.output) return;
  const activeDraft = draft.value;
  const jobId = (globalThis.crypto?.randomUUID?.() ?? `job-${Date.now()}-${Math.floor(Math.random() * 1e6)}`);
  activeDraft.result = null;
  screen.value = 'waiting';
  detail.value = '';
  running.value = { id: jobId, phase: 'preparing', message: '', done: null, total: null, cancelRequested: false };
  try {
    activeDraft.result = await invoke('start_job', { request: {
      jobId, kind: kind.value,
      references: [...activeDraft.references],
      target: activeDraft.target,
      output: activeDraft.output,
      ...requestSettings(settings),
    } });
    activeDraft.output = '';
    previewMode.value = 'result';
    screen.value = 'saved';
    const frameDetail = activeDraft.result?.processedFrames;
    detail.value = [activeDraft.result?.backend, frameDetail != null ? `${l.value.processedFrames} ${frameDetail}` : ''].filter(Boolean).join(' · ');
  } catch (error) {
    const errorText = describeError(error);
    // Do not hide an actual engine failure merely because the user pressed cancel.
    if (/\bcancell?ed\b|取消/.test(errorText)) { screen.value = 'canceled'; detail.value = errorText; }
    else reportError(error);
  } finally {
    running.value = null;
  }
}
async function cancel() {
  if (!running.value || running.value.cancelRequested) return;
  const current = running.value;
  current.cancelRequested = true;
  try { await invoke('cancel_job', { jobId: current.id }); }
  catch (error) {
    if (running.value?.id === current.id) {
      running.value.cancelRequested = false;
      reportError(error);
    }
  }
}
function applyPreset(next) {
  if (presets[next]) Object.assign(settings, defaults, presets[next]);
}
function exportPreset() {
  const url = URL.createObjectURL(new Blob([encodePreset(settings)], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'facefusion-settings.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function importPreset(event) {
  const input = event.target;
  const file = input.files?.[0];
  input.value = '';
  if (!file) return;
  try {
    if (file.size > 32 * 1024) throw Error();
    const value = parsePreset(await file.text());
    if (busy.value) return;
    Object.assign(settings, value);
    clearNotices();
    detail.value = l.value.presetsSaved;
  } catch { reportError(l.value.presetsBad); }
}
</script>

<template>
  <div class="shell">
    <header class="masthead">
      <div class="brand">
        <div class="brand-icon"><Aperture :size="27" :stroke-width="1.65" aria-hidden="true" /></div>
        <div>
          <h1>FaceFusion Windows</h1>
          <p>{{ l.brandSub }}</p>
        </div>
      </div>
      <nav class="tabs" :aria-label="l.brandSub">
        <button type="button" class="tab" :aria-current="!video ? 'page' : undefined" :disabled="busy" @click="switchTab('image')">
          <ImageIcon :size="17" aria-hidden="true" /> {{ l.photo }}
        </button>
        <button type="button" class="tab" :aria-current="video ? 'page' : undefined" :disabled="busy" @click="switchTab('video')">
          <Clapperboard :size="17" aria-hidden="true" /> {{ l.video }}
        </button>
      </nav>
      <div class="mast-tools">
        <span class="offline"><ShieldCheck :size="16" aria-hidden="true" /> {{ l.offline }}</span>
        <button class="lang-btn" type="button" aria-label="Change language / 切换语言"
          @click="language = language === 'zh' ? 'en' : 'zh'">{{ language === 'zh' ? 'EN' : '中文' }}</button>
      </div>
    </header>

    <section v-if="environmentPreparing || statusError" class="environment-screen" aria-live="polite">
      <LoaderCircle :size="42" class="spin" aria-hidden="true" />
      <h2>{{ language === 'zh' ? '正在准备运行环境' : 'Preparing runtime environment' }}</h2>
      <p>{{ language === 'zh' ? '正在下载并检查模型、FFmpeg、ONNX Runtime 和 Python 依赖。完成后将自动进入主界面。' : 'Downloading and checking models, FFmpeg, ONNX Runtime and Python dependencies. The main workspace will open when ready.' }}</p>
      <p class="environment-note">{{ language === 'zh' ? '请保持网络连接，不要关闭窗口。' : 'Keep the network connection active and leave this window open.' }}</p>
      <p v-if="statusError" class="error-text">{{ statusError }}</p>
      <button v-if="statusError && !environmentPreparing" type="button" class="primary" @click="prepareEnvironment">{{ language === 'zh' ? '重试环境准备' : 'Retry environment setup' }}</button>
    </section>

    <div v-else class="layout">
       <aside class="settings">
        <div class="rail-title">
          <SlidersHorizontal :size="18" aria-hidden="true" />
          <h2>{{ l.settings }}</h2>
          <button class="icon-btn" :title="l.reset" :aria-label="l.reset" type="button" :disabled="busy" @click="Object.assign(settings, defaults)">
            <RotateCcw :size="16" aria-hidden="true" />
          </button>
        </div>

         <fieldset :disabled="busy">
           <div class="setting-group">
             <label for="operation">{{ l.operation }}</label>
             <div class="select-wrap">
               <select id="operation" v-model="settings.operation">
                 <option value="swap">{{ l.swapMode }}</option>
                 <option value="colorize">{{ l.colorizeMode }}</option>
                 <option value="background">{{ l.backgroundMode }}</option>
                 <option value="upscale">{{ l.upscaleMode }}</option>
                 <option value="enhance">{{ l.enhanceMode || 'GFPGAN' }}</option>
                 <option value="semantic">{{ l.semanticMode || 'Semantic mask' }}</option>
                 <option value="liveportrait">{{ l.livePortraitMode || 'LivePortrait' }}</option>
                 <option value="wav2lip">{{ l.wav2lipMode || 'Wav2Lip' }}</option>
                 <option value="debugger">{{ l.debuggerMode || 'Face debugger' }}</option>
                 <option value="age">{{ l.ageMode || 'Age modifier (FRAN)' }}</option>
               </select>
               <ChevronDown :size="15" aria-hidden="true" />
             </div>
              <p class="muted">{{ settings.operation === 'colorize' ? l.colorizeHelp : settings.operation === 'background' ? l.backgroundHelp : settings.operation === 'upscale' ? l.upscaleHelp : settings.operation === 'enhance' ? (l.enhanceHelp || 'GFPGAN') : settings.operation === 'semantic' ? (l.semanticHelp || 'BiSeNet') : settings.operation === 'liveportrait' ? (l.livePortraitHelp || 'LivePortrait') : l.swapHelp }}</p>
              <div v-if="settings.operation === 'liveportrait'" class="control-grid">
                <label>Pitch <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.livePortraitPitch" /></label>
                <label>Yaw <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.livePortraitYaw" /></label>
                <label>Roll <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.livePortraitRoll" /></label>
                <label>Smile <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.livePortraitSmile" /></label>
                <label>Mouth <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.livePortraitMouthOpen" /></label>
                <label>Eyebrow <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.livePortraitEyebrow" /></label>
                <label>Gaze H <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.livePortraitGazeH" /></label>
                <label>Gaze V <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.livePortraitGazeV" /></label>
              </div>
              <div v-if="settings.operation === 'swap'" class="control-grid">
                <label>Mask scale <input type="range" min="0.5" max="1.5" step="0.01" v-model.number="settings.maskScale" /></label>
                <label>Top padding <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.maskPadding[0]" /></label>
                <label>Right padding <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.maskPadding[1]" /></label>
                <label>Bottom padding <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.maskPadding[2]" /></label>
                <label>Left padding <input type="range" min="-1" max="1" step="0.01" v-model.number="settings.maskPadding[3]" /></label>
              </div>
              <div v-if="settings.operation === 'age'" class="control-grid">
                <label>Age direction <output>{{ settings.ageDirection }}</output><input type="range" min="-100" max="100" step="1" v-model.number="settings.ageDirection" /></label>
              </div>
             <div v-if="settings.operation === 'background'" class="select-wrap"><select v-model="settings.backgroundFill"><option value="transparent">{{ l.transparent }}</option><option value="black">{{ l.black }}</option><option value="white">{{ l.white }}</option><option value="green">{{ l.green }}</option></select><ChevronDown :size="15" aria-hidden="true" /></div>
           </div>
          <div class="setting-group">
            <label for="select-backend"><Cpu :size="15" aria-hidden="true" /> {{ l.model }}</label>
            <div class="select-wrap">
              <select id="select-backend" v-model="settings.backend">
                <option value="auto">{{ l.auto }}</option>
                <option value="cpu">{{ l.cpu }}</option>
                <option value="directml">{{ l.directml }}</option>
              </select>
              <ChevronDown :size="15" aria-hidden="true" />
            </div>
            <p v-if="native && status && !status.dmlAvailable && settings.backend === 'auto'" class="muted">{{ l.noDml }}</p>
            <p v-else class="muted">{{ l.modelHelp }}</p>
            <div v-if="settings.backend === 'directml'" class="number-row">
              <label for="device">{{ l.device }}</label>
              <input id="device" type="number" v-model.number="settings.deviceId" min="0" max="63" step="1" />
            </div>
            <div class="number-row">
              <label for="threads">{{ l.threads }}</label>
              <input id="threads" type="number" v-model.number="settings.threads" min="1" max="4" step="1" />
            </div>
          </div>

          <div class="setting-group">
            <label for="select-preset"><Layers3 :size="15" aria-hidden="true" /> {{ l.presets }}</label>
            <div class="select-wrap">
              <select id="select-preset" :value="presetName" @change="applyPreset($event.target.value)">
                 <option v-for="name in (video ? ['basic', 'smoothVideo', 'transitionVideo', 'highQualityVideo'] : ['basic', 'soft', 'light', 'portrait', 'group', 'vintagePhoto'])" :key="name" :value="name">{{ l[name] }}</option>
                 <option value="custom" disabled>{{ l.custom }}</option>
              </select>
              <ChevronDown :size="15" aria-hidden="true" />
            </div>
            <div class="range-control">
              <label for="blend">{{ l.blend }} <output>{{ Math.round(settings.blend * 100) }}%</output></label>
              <input id="blend" type="range" min="0" max="1" step="0.01" v-model.number="settings.blend" />
            </div>
            <div class="range-control">
              <label for="feather">{{ l.feather }} <output>{{ Math.round(settings.feather * 100) }}%</output></label>
              <input id="feather" type="range" min="0" max="1" step="0.01" v-model.number="settings.feather" />
            </div>
          </div>
          <div class="setting-group">
            <label for="face-order"><ScanFace :size="15" aria-hidden="true" /> {{ l.faceSelection }}</label>
            <div class="range-control">
              <label for="confidence">{{ l.confidence }} <output>{{ Math.round(settings.confidence * 100) }}%</output></label>
              <input id="confidence" type="range" min="0.2" max="1" step="0.01" v-model.number="settings.confidence" />
            </div>
            <div class="select-wrap">
              <select id="face-mode" v-model="settings.faceMode">
                <option v-for="mode in faceModes" :key="mode" :value="mode">{{ l.faceModes[mode] }}</option>
              </select>
              <ChevronDown :size="15" aria-hidden="true" />
            </div>
            <div class="select-wrap">
              <select id="face-order" v-model="settings.faceOrder">
                <option v-for="order in faceOrders" :key="order" :value="order">{{ l.faceOrders[order] }}</option>
              </select>
              <ChevronDown :size="15" aria-hidden="true" />
            </div>
            <div v-if="settings.faceMode === 'one'" class="number-row">
              <label for="face-index">{{ l.faceIndex }}</label>
              <input id="face-index" type="number" v-model.number="settings.faceIndex" min="0" max="63" step="1" />
            </div>
            <label for="mask-mode">{{ l.mask }}</label>
            <div class="select-wrap">
              <select id="mask-mode" v-model="settings.maskMode">
                <option v-for="mode in maskModes" :key="mode" :value="mode">{{ l.maskModes[mode] }}</option>
              </select>
              <ChevronDown :size="15" aria-hidden="true" />
            </div>
            <label class="check-wrap"><input type="checkbox" v-model="settings.colorTransfer" /> {{ l.colorTransfer }}</label>
            <div v-if="settings.colorTransfer" class="range-control">
              <label for="color-transfer-strength">{{ l.colorTransferStrength }} <output>{{ Math.round(settings.colorTransferStrength * 100) }}%</output></label>
              <input id="color-transfer-strength" type="range" min="0" max="1" step="0.01" v-model.number="settings.colorTransferStrength" />
            </div>

             <p class="muted">{{ l.faceSelectionHelp }}</p>
             <label class="check-wrap"><input type="checkbox" v-model="settings.pixelBoost" /> {{ l.pixelBoost || 'Pixel Boost 2×' }}</label>
             <p class="muted">{{ l.pixelBoostHelp || '使用 RealESRGAN 增强换脸结果细节，保持原始尺寸。' }}</p>
          </div>
          <div v-if="video" class="setting-group">
            <label for="video-codec">{{ l.videoCodec }}</label>
            <div class="select-wrap">
              <select id="video-codec" v-model="settings.videoCodec">
                <option value="h264">{{ l.h264 }}</option>
                <option value="hevc">{{ l.hevc }}</option>
              </select>
              <ChevronDown :size="15" aria-hidden="true" />
            </div>
            <div class="range-control">
              <label for="video-quality">{{ l.videoQuality }} <output>{{ settings.videoQuality }}</output></label>
              <input id="video-quality" type="range" min="10" max="100" step="1" v-model.number="settings.videoQuality" />
            </div>
             <label class="check-wrap"><input type="checkbox" v-model="settings.hardwareEncode" /> {{ l.encode }}</label>
             <div class="number-row"><label for="trim-start">{{ l.trimStart }}</label><input id="trim-start" type="number" min="0" step="0.1" v-model.number="settings.trimStart" /></div>
             <div class="number-row"><label for="trim-end">{{ l.trimEnd }}</label><input id="trim-end" type="number" min="0" step="0.1" v-model.number="settings.trimEnd" /></div>
             <p class="muted">{{ l.encodeHelp }}</p>
          </div>
          <div class="setting-group preset-actions">
            <button type="button" class="secondary" @click="exportPreset"><ArrowDownToLine :size="15" aria-hidden="true" /> {{ l.exportPreset }}</button>
            <button type="button" class="secondary" @click="presetFile?.click()"><ArrowUpFromLine :size="15" aria-hidden="true" /> {{ l.importPreset }}</button>
            <input type="file" ref="presetFile" accept=".json,application/json" hidden :aria-label="l.choosePreset" @change="importPreset" />
          </div>
        </fieldset>

        <details v-if="native" class="runtime">
          <summary><span class="indicator" :data-state="runtimeIndicator[0]"></span>{{ runtimeIndicator[1] }} <ChevronDown :size="15" aria-hidden="true" /></summary>
          <p v-if="status?.modelsDir" class="path-text" :title="status.modelsDir">{{ status.modelsDir }}</p>
           <p v-if="environmentPreparing" role="status">{{ language === 'zh' ? '正在准备运行环境，界面仍可操作…' : 'Preparing the runtime; the interface remains available…' }}</p>
           <p v-else-if="status?.details || statusError" role="status">{{ statusError || status?.details }}</p>
           <p v-if="status" class="path-text">{{ l.optional }}: {{ status.optionalFeatures?.length ? status.optionalFeatures.join(', ') : l.optionalNone }}</p>
          <button type="button" class="secondary" :disabled="busy || checking" @click="checkStatus">{{ l.refresh }}</button>
        </details>
        <p class="rail-foot"><CircuitBoard :size="14" aria-hidden="true" /> {{ l.frontHint }}</p>
      </aside>

      <main class="desk" :aria-label="tabName">
        <div class="desk-head">
          <div>
            <p class="eyebrow"><CircleDot :size="13" aria-hidden="true" /> WORKSPACE / {{ video ? '02' : '01' }}</p>
            <h2>{{ tabName }}</h2>
            <p>{{ video ? l.videoHint : l.imageHint }}</p>
          </div>
          <span class="badge" :data-state="runtimeIndicator[0]"><i class="indicator" :data-state="runtimeIndicator[0]"></i>{{ runtimeIndicator[1] }}</span>
        </div>

        <div class="input-grid">
           <section v-if="settings.operation === 'swap'" class="card">
            <div class="card-head">
              <div class="card-title"><span class="step">01</span><h3>{{ l.reference }}</h3></div>
              <button type="button" class="icon-btn" :disabled="!native || busy || draft.references.length >= 8" :title="l.refEmpty" :aria-label="l.refEmpty" @click="pick('reference')">
                <Plus :size="19" aria-hidden="true" />
              </button>
            </div>
            <button v-if="!draft.references.length" type="button" class="picker" :disabled="!native || busy" @click="pick('reference')">
              <div class="picker-icon"><ScanFace :size="24" aria-hidden="true" /></div>
              <strong>{{ l.refEmpty }}</strong>
              <small>{{ l.refHelp }}</small>
            </button>
            <div v-else>
              <div class="thumb-grid">
                <figure v-for="file in draft.references" :key="file">
                  <div class="thumb">
                    <MediaPreview :path="file" :alt="basename(file)" :fallback="l.noPreview" />
                    <button type="button" class="remove-icon" :disabled="busy" :title="l.remove + ' ' + basename(file)" :aria-label="l.remove + ' ' + basename(file)" @click="removeReference(file)"><X :size="14" aria-hidden="true" /></button>
                  </div>
                  <figcaption :title="file">{{ basename(file) }}</figcaption>
                </figure>
              </div>
              <p class="muted count">{{ draft.references.length }}{{ l.fileCount }}</p>
            </div>
          </section>

          <section class="card">
            <div class="card-head">
              <div class="card-title"><span class="step">02</span><h3>{{ targetTitle }}</h3></div>
              <button type="button" class="icon-btn" :disabled="!native || busy" :title="video ? l.videoEmpty : l.imageEmpty" :aria-label="video ? l.videoEmpty : l.imageEmpty" @click="pick(kind)">
                <FolderOpen :size="19" aria-hidden="true" />
              </button>
            </div>
            <button v-if="!draft.target" type="button" class="picker" :disabled="!native || busy" @click="pick(kind)">
              <div class="picker-icon"><component :is="video ? Clapperboard : ImageIcon" :size="24" aria-hidden="true" /></div>
              <strong>{{ video ? l.videoEmpty : l.imageEmpty }}</strong>
              <small>{{ video ? 'MP4 / MOV / MKV / WebM' : 'PNG / JPEG / WebP' }}</small>
            </button>
            <div v-else class="target-content">
              <div class="target-media"><MediaPreview :path="draft.target" :kind="kind" :alt="l.previewOf + basename(draft.target)" :fallback="l.noPreview" /></div>
              <div class="file-name path-text" :title="draft.target">{{ basename(draft.target) }}</div>
            </div>
          </section>
        </div>

        <section class="card output">
          <div class="card-head">
            <div class="card-title"><span class="step">03</span><h3>{{ l.processed }}</h3></div>
            <div v-if="draft.result?.output && !video" class="subtabs" :aria-label="l.compare">
              <button type="button" :aria-pressed="previewMode === 'result'" @click="changePreview('result')">{{ l.result }}</button>
              <button type="button" :aria-pressed="previewMode === 'compare'" @click="changePreview('compare')">{{ l.compare }}</button>
            </div>
            <span v-else class="format">{{ outputFormat }}</span>
          </div>
          <div v-if="draft.result?.output" class="output-view" :class="{ tall: fullPreview }">
            <MediaPreview :path="draft.result.output" :kind="kind" :alt="l.previewOf + basename(draft.result.output)" :fallback="l.noPreview" />
            <template v-if="previewMode === 'compare' && !video">
              <div class="compare-overlay" :style="{ clipPath: 'inset(0 ' + (100 - compareAmount) + '% 0 0)' }">
                <MediaPreview :path="draft.target" :alt="l.original" :fallback="l.noPreview" overlay />
              </div>
              <div class="compare-bar" :style="{ left: compareAmount + '%' }"></div>
              <div class="compare-controls"><span>{{ l.before }}</span><input type="range" min="0" max="100" :aria-label="l.compareHelp" v-model.number="compareAmount" /><span>{{ l.after }}</span></div>
            </template>
            <button v-else type="button" class="zoom" :aria-label="language === 'zh' ? '切换预览高度' : 'Toggle larger preview'"
              :aria-pressed="fullPreview" @click="fullPreview = !fullPreview"><ChevronDown :size="17" aria-hidden="true" /></button>
          </div>
          <div v-else class="output-empty">
            <div class="empty-mark"><Aperture :size="34" :stroke-width="1.2" aria-hidden="true" /></div>
            <p>{{ inProgress ? progressMessage : l.outputEmpty }}</p>
          </div>

          <div class="export-path">
            <FolderOpen :size="17" aria-hidden="true" />
            <div class="export-label">
              <strong>{{ l.path }}</strong>
              <span class="path-text" :title="draft.output || draft.result?.output">{{ draft.output || draft.result?.output || l.pathEmpty }}</span>
            </div>
            <button type="button" class="secondary" :disabled="!native || busy || !draft.target" @click="pick('output')">{{ l.change }}</button>
          </div>
        </section>

        <div class="actions" :class="{ errored: screen === 'error' }">
          <div class="activity" aria-live="polite">
            <div v-if="inProgress" class="job-track">
              <LoaderCircle :size="18" class="spin" aria-hidden="true" />
              <div>
                <strong>{{ progressMessage }}</strong>
                <span v-if="running.done != null && video">{{ running.done }}{{ running.total != null && running.total > 0 ? '/' + running.total : '' }} {{ l.frame }}</span>
                <progress max="100" :value="progress === null ? undefined : progress" :aria-label="l.busy"></progress>
              </div>
            </div>
            <div v-else class="run-notice">
              <component :is="screen === 'error' ? CircleAlert : screen === 'saved' ? Check : CircleDot" :size="18" aria-hidden="true" />
              <div><strong>{{ screenText }}</strong><p v-if="detail">{{ detail }}</p></div>
            </div>
          </div>
          <button v-if="inProgress" type="button" class="secondary cancel" :disabled="running.cancelRequested" @click="cancel"><Square :size="15" aria-hidden="true" /> {{ l.cancel }}</button>
          <button v-else type="button" class="primary" :disabled="!canStart" @click="start"><Sparkles :size="18" aria-hidden="true" /> {{ video ? l.videoRun : l.imageRun }}</button>
        </div>
        <footer><span>{{ l.contact }}</span><span>{{ l.help }}</span></footer>
      </main>
    </div>
  </div>
</template>
