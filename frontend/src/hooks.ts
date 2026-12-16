import { useCallback, useEffect, useState } from "react";

import { api, isActive, type Job } from "./api";

// Odświeżanie listy zadań: często, gdy coś się liczy, rzadko w spoczynku
const ACTIVE_POLL_MS = 1000;
const IDLE_POLL_MS = 5000;
const ERROR_POLL_MS = 3000;

export function useJobs() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [generation, setGeneration] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;

    const load = async () => {
      let delay = IDLE_POLL_MS;
      try {
        const data = await api.jobs();
        if (cancelled) return;
        setJobs(data);
        setError(null);
        if (data.some(isActive)) delay = ACTIVE_POLL_MS;
      } catch (e) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
        delay = ERROR_POLL_MS;
      }
      timer = window.setTimeout(load, delay);
    };

    load();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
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
    return () => window.removeEventListener("hashchange", onChange);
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
