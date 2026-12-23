
const APP = 'app-fb0040c5f32c', AI = 'ai-61f7eb0958dc';
const APP_FILES = ["./","code.txt","favicon.ico","icon-180.png","icon-192.png","icon-512.png","index.html","manifest.json","photos.txt","ocr/chars.json","ocr/ort-wasm-simd-threaded.mjs","ocr/ort.wasm.min.js","ocr/worker.js","_expo/static/js/web/index-5ebbfdd3198150c443b5963212f68f79.js","assets/node_modules/@expo-google-fonts/sora/100Thin/Sora_100Thin.4d6461db63e84ae9df86ca7e37248cd1.ttf","assets/node_modules/@expo-google-fonts/sora/200ExtraLight/Sora_200ExtraLight.14d6620afd81e5431dd1b88e37a19832.ttf","assets/node_modules/@expo-google-fonts/sora/300Light/Sora_300Light.8439a5806686ec5655ea2a629dc871a5.ttf","assets/node_modules/@expo-google-fonts/sora/400Regular/Sora_400Regular.de5ed389a590333faa0d8b20d4d0badb.ttf","assets/node_modules/@expo-google-fonts/sora/500Medium/Sora_500Medium.1915bf4161ebc710866e5c88aeea173f.ttf","assets/node_modules/@expo-google-fonts/sora/600SemiBold/Sora_600SemiBold.8569cb014b6e06cfd0e5b26805e96ca0.ttf","assets/node_modules/@expo-google-fonts/sora/700Bold/Sora_700Bold.d4691f264e2c1ed09de4766e489a99b2.ttf","assets/node_modules/@expo-google-fonts/sora/800ExtraBold/Sora_800ExtraBold.31d2b6e64285548fc0ec7a50e47aaf4c.ttf","assets/node_modules/@expo/vector-icons/build/vendor/react-native-vector-icons/Fonts/Ionicons.b4eb097d35f44ed943676fd56f6bdc51.ttf"], AI_FILES = ["ocr/det.onnx","ocr/ort-wasm-simd-threaded.wasm","ocr/rec.onnx"];
// The AI files are large, so they keep their own cache and are not downloaded again for app updates.
const fill = async (name, files) => {
  const cache = await caches.open(name);
  for (const f of files) if (!(await cache.match(f))) await cache.add(new Request(f, { cache: 'no-cache' }));
};
self.addEventListener('install', (e) => e.waitUntil(Promise.all([fill(APP, APP_FILES), fill(AI, AI_FILES)]).then(() => self.skipWaiting())));
self.addEventListener('activate', (e) => e.waitUntil(caches.keys().then((all) => Promise.all(all.filter((k) => k !== APP && k !== AI).map((k) => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(caches.match(e.request, { ignoreSearch: true }).then((hit) => hit ?? fetch(e.request)));
});
