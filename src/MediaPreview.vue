<script setup>
import { computed, ref, watch } from 'vue';
import { FileImage, Film } from 'lucide-vue-next';
import { assetUrl } from './bridge.js';

const props = defineProps({
  path: { type: String, default: '' },
  kind: { type: String, default: 'image' },
  alt: { type: String, default: '' },
  fallback: { type: String, default: '' },
  // The comparison slider shares one coordinate system for the two equal-sized images.
  overlay: { type: Boolean, default: false },
});
const url = computed(() => assetUrl(props.path));
const failed = ref(false);
watch(url, () => { failed.value = false; });
</script>
<template>
  <video v-if="url && !failed && kind === 'video'" :key="url" :src="url" :aria-label="alt"
    controls preload="metadata" @error="failed = true" />
  <img v-else-if="url && !failed" :key="url" :src="url" :alt="alt" draggable="false" @error="failed = true" />
  <div v-else-if="!overlay" class="preview-error">
    <Film v-if="kind === 'video'" :size="24" aria-hidden="true" />
    <FileImage v-else :size="24" aria-hidden="true" />
    <span>{{ fallback }}</span>
  </div>
</template>
