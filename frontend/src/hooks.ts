import { useCallback, useEffect, useRef, useState, type SetStateAction } from "react";

import { api, isActive, type Job } from "./api";

// Odświeżanie listy zadań: często, gdy coś się liczy, rzadko w spoczynku
const ACTIVE_POLL_MS = 1000;
const IDLE_POLL_MS = 5000;
const ERROR_POLL_MS = 3000;

export function useJobs() {
  const [jobs, setJobsState] = useState<Job[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [generation, setGeneration] = useState(0);
  const snapshot = useRef<string | null>(null);

  const setJobs = useCallback((next: SetStateAction<Job[] | null>) => {
    setJobsState((prev) => {
      const value = typeof next === "function" ? next(prev) : next;
      snapshot.current = value === null ? null : JSON.stringify(value);
      return value;
    });
  }, []);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;

    const schedule = (delay: number) => {
      window.clearTimeout(timer);
      if (!cancelled && document.visibilityState !== "hidden") {
        timer = window.setTimeout(load, delay);
      }
    };

    const load = async () => {
      if (cancelled || document.visibilityState === "hidden") return;
      let delay = IDLE_POLL_MS;
      try {
        const data = await api.jobs();
        if (cancelled) return;
        const serialized = JSON.stringify(data);
        // Unikamy zbędnego przerysowania całego drzewa, gdy stan zadań się nie zmienił
        if (serialized !== snapshot.current) {
          snapshot.current = serialized;
          setJobsState(data);
        }
        setError(null);
        if (data.some(isActive)) delay = ACTIVE_POLL_MS;
      } catch (e) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
        delay = ERROR_POLL_MS;
      }
      schedule(delay);
    };

    const onVisibility = () => {
      if (document.visibilityState === "hidden") {
        window.clearTimeout(timer);
      } else {
        void load();
      }
    };

    document.addEventListener("visibilitychange", onVisibility);
    void load();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [generation]);

  // Wymusza natychmiastowe odświeżenie (np. po dodaniu lub usunięciu zadania)
  const refresh = useCallback(() => setGeneration((g) => g + 1), []);

  return { jobs, setJobs, error, refresh };
}

// Minimalny routing na hashu (#/jobs/<id>): odświeżenie strony zachowuje wybrane zadanie
const parseHash = () => window.location.hash.match(/^#\/jobs\/([\w-]+)$/)?.[1] ?? null;

export function useSelectedJobId(): [string | null, (id: string | null) => void] {
  const [id, setId] = useState(parseHash);

  useEffect(() => {
    const onChange = () => setId(parseHash());
    window.addEventListener("hashchange", onChange);
    // history.pushState (przy czyszczeniu hasha) wymaga także popstate dla przycisków Wstecz/Dalej
    window.addEventListener("popstate", onChange);
    return () => {
      window.removeEventListener("hashchange", onChange);
      window.removeEventListener("popstate", onChange);
    };
  }, []);

  const select = useCallback((next: string | null) => {
    if (next) {
      window.location.hash = `#/jobs/${next}`;
    } else {
      // Usuwamy hash bez zostawiania "#" w adresie
      history.pushState(null, "", window.location.pathname + window.location.search);
      setId(null);
    }
  }, []);

  return [id, select];
}

// Bieżący czas odświeżany co intervalMs, np. do licznika "trwa od 0:42"
export function useNow(intervalMs: number, enabled = true): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!enabled) return;
    const timer = window.setInterval(() => setNow(Date.now()), intervalMs);
    return () => window.clearInterval(timer);
  }, [intervalMs, enabled]);
  return now;
}
