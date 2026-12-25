// Keep all privileged operations on the Rust side. The browser-only preview has no backend.
export const native = !!globalThis.__TAURI__?.core?.invoke;
export function invoke(name, payload = {}) {
  if (!native) return Promise.reject(new Error('Desktop bridge unavailable'));
  return globalThis.__TAURI__.core.invoke(name, payload);
}
export function subscribe(name, handler) {
  if (!native) return Promise.resolve(() => {});
  return globalThis.__TAURI__.event.listen(name, (event) => handler(event.payload));
}
export function assetUrl(path) {
  return native && path ? globalThis.__TAURI__.core.convertFileSrc(path) : '';
}
