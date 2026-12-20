// Trwała pamięć podręczna stemów w Cache Storage przeglądarki.
//
// API przekierowuje każde żądanie stemu do podpisanego adresu S3, który za każdym razem jest
// inny, więc zwykły cache HTTP przeglądarki nigdy nie trafia. Tutaj kluczem jest stały adres
// stemu w API (/api/jobs/<id>/stems/<stem>). Stemy gotowego zadania już się nie zmieniają,
// więc wpisów nie trzeba odświeżać: znikają przy usunięciu zadania, wylogowaniu albo
// wypchnięciu przez nowsze zadania po przekroczeniu limitu.
//
// Każde zadanie ma osobny cache (usunięcie zadania to jedno caches.delete), a rozmiary
// i czas ostatniego użycia (do wypychania najdawniej używanych) trzymamy w localStorage.

const CACHE_PREFIX = "stemsep-stems-v1:";
const INDEX_KEY = "stemsep.stemCache";
// Stem to 32-bitowy WAV float, ok. 85 MB na 4 minuty stereo: limit mieści kilka utworów
const MAX_CACHE_BYTES = 2 * 1024 ** 3;

interface IndexEntry {
  usedAt: number;
  sizes: Record<string, number>; // adres stemu -> rozmiar w bajtach
}

type Index = Record<string, IndexEntry>; // id zadania -> wpis

// Cache Storage działa tylko w bezpiecznym kontekście (https albo localhost)
const isSupported = () => typeof caches !== "undefined";

// Licznik i ostatnia lista zachowywanych zadań chronią przed wyścigiem: zapis w tle
// z storeStem() nie może odtworzyć cache zadania usuniętego w międzyczasie przez prune/clear.
let pruneGeneration = 0;
let lastKeptIds: Set<string> | null = null;

const cacheName = (jobId: string) => CACHE_PREFIX + jobId;

function readIndex(): Index {
  try {
    return JSON.parse(localStorage.getItem(INDEX_KEY) ?? "{}") as Index;
  } catch {
    return {};
  }
}

function writeIndex(index: Index): void {
  try {
    localStorage.setItem(INDEX_KEY, JSON.stringify(index));
  } catch {
    // localStorage niedostępny: wypychanie po prostu nie zadziała
  }
}

const entryBytes = (entry: IndexEntry) =>
  Object.values(entry.sizes).reduce((sum, size) => sum + size, 0);

// Zapisuje rozmiar stemu i oznacza zadanie jako właśnie użyte
function recordStem(jobId: string, url: string, bytes: number): Index {
  const index = readIndex();
  const entry = index[jobId] ?? { usedAt: 0, sizes: {} };
  entry.usedAt = Date.now();
  entry.sizes[url] = bytes;
  index[jobId] = entry;
  return index;
}

// Zwraca zapisany stem albo null, gdy go nie ma (lub cache nie działa)
export async function readCachedStem(jobId: string, url: string): Promise<ArrayBuffer | null> {
  if (!isSupported()) return null;
  try {
    const name = cacheName(jobId);
    if (!(await caches.has(name))) return null;
    const cache = await caches.open(name);
    const res = await cache.match(url);
    if (!res) return null;
    const data = await res.arrayBuffer();
    writeIndex(recordStem(jobId, url, data.byteLength));
    return data;
  } catch {
    return null;
  }
}

// Zapisuje stem w tle. Blob kopiuje bajty od razu, więc wywołujący może zaraz potem
// przekazać bufor do decodeAudioData, które go odłącza (detach).
export function storeStem(jobId: string, url: string, data: ArrayBuffer): Promise<void> {
  if (!isSupported()) return Promise.resolve();
  const body = new Blob([data], { type: "audio/wav" });
  const gen = pruneGeneration;
  return (async () => {
    try {
      const cache = await caches.open(cacheName(jobId));
      await cache.put(url, new Response(body));
    } catch {
      // Brak miejsca albo Cache Storage zablokowany (np. tryb prywatny): następnym razem z sieci
      return;
    }
    if (pruneGeneration !== gen && lastKeptIds && !lastKeptIds.has(jobId)) {
      await caches.delete(cacheName(jobId)).catch(() => {});
      return;
    }
    const index = recordStem(jobId, url, body.size);
    evict(index, jobId);
    writeIndex(index);
  })();
}

// Usuwa najdawniej używane zadania, aż suma zmieści się w limicie; bieżące zostaje zawsze
function evict(index: Index, keepJobId: string): void {
  let total = Object.values(index).reduce((sum, entry) => sum + entryBytes(entry), 0);
  const oldestFirst = Object.entries(index)
    .filter(([id]) => id !== keepJobId)
    .sort(([, a], [, b]) => a.usedAt - b.usedAt);
  for (const [id, entry] of oldestFirst) {
    if (total <= MAX_CACHE_BYTES) break;
    total -= entryBytes(entry);
    delete index[id];
    void caches.delete(cacheName(id)).catch(() => {});
  }
}

// Usuwa stemy zadań spoza listy: skasowanych (także na innym urządzeniu) i innego użytkownika
export async function pruneStemCache(keepJobIds: string[]): Promise<void> {
  if (!isSupported()) return;
  const keep = new Set(keepJobIds);
  pruneGeneration++;
  lastKeptIds = keep;
  const index = readIndex();
  for (const id of Object.keys(index)) {
    if (!keep.has(id)) delete index[id];
  }
  writeIndex(index);
  try {
    for (const name of await caches.keys()) {
      if (name.startsWith(CACHE_PREFIX) && !keep.has(name.slice(CACHE_PREFIX.length))) {
        await caches.delete(name);
      }
    }
  } catch {
    // Cache Storage niedostępny: nie ma czego sprzątać
  }
}

// Czyści wszystkie stemy, np. przy wylogowaniu na współdzielonym komputerze
export async function clearStemCache(): Promise<void> {
  await pruneStemCache([]);
}
