import { useEffect, useState } from "react";

import { api, LOGOUT_URL, type Job, type ModelInfo, type ServerInfo } from "./api";
import { clearStemCache, pruneStemCache } from "./audio/stemCache";
import { JobList } from "./components/JobList";
import { JobView } from "./components/JobView";
import { UploadForm } from "./components/UploadForm";
import { baseName } from "./format";
import { useJobs, useSelectedJobId } from "./hooks";

export function App() {
  const { jobs, setJobs, error: jobsError, refresh } = useJobs();
  const [selectedId, select] = useSelectedJobId();
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [info, setInfo] = useState<ServerInfo | null>(null);
  const [email, setEmail] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  // Lista modeli i ustawienia serwera nie zmieniają się w trakcie działania;
  // ponawiamy tylko, gdy serwer był niedostępny (wtedy jobsError się zmienia)
  useEffect(() => {
    if (info) return;
    let cancelled = false;
    Promise.all([api.info(), api.models(), api.me()])
      .then(([i, m, me]) => {
        if (cancelled) return;
        setInfo(i);
        setModels(m);
        setEmail(me.email);
      })
      .catch((e: unknown) => {
        if (cancelled || jobsError) return;
        setActionError(
          `Failed to load app settings: ${e instanceof Error ? e.message : String(e)}`,
        );
      });
    return () => {
      cancelled = true;
    };
  }, [info, jobsError]);

  // Lista jest odpytywana co kilka sekund, więc sprzątamy cache tylko, gdy zmienią się id zadań
  const jobIds = jobs?.map((j) => j.id).join(",") ?? null;
  useEffect(() => {
    if (jobIds !== null) void pruneStemCache(jobIds ? jobIds.split(",") : []);
  }, [jobIds]);

  const selected = jobs?.find((j) => j.id === selectedId) ?? null;

  useEffect(() => {
    document.title = selected ? `${baseName(selected.filename)} · stemsep` : "stemsep";
  }, [selected]);

  function onCreated(job: Job) {
    // Od razu pokazujemy nowe zadanie, nie czekając na kolejne odpytanie API
    setJobs((prev) => [job, ...(prev ?? []).filter((j) => j.id !== job.id)]);
    select(job.id);
    refresh();
  }

  async function onDelete(job: Job) {
    if (!window.confirm(`Delete "${job.filename}" and its stems?`)) return;
    setActionError(null);
    try {
      await api.deleteJob(job.id);
      setJobs((prev) => prev?.filter((j) => j.id !== job.id) ?? null);
      if (job.id === selectedId) select(null);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    }
    refresh();
  }

  async function onRename(job: Job, name: string) {
    setActionError(null);
    try {
      const renamed = await api.renameJob(job.id, name);
      setJobs((prev) => prev?.map((j) => (j.id === renamed.id ? renamed : j)) ?? null);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    }
    // Odpytanie w toku mogło jeszcze nieść starą nazwę: zaczynamy je od nowa
    refresh();
  }

  // Pozycja w kolejce: zadania czekające dłużej + ewentualnie to, które właśnie się liczy
  const queuePosition = (job: Job) =>
    job.status !== "queued" || !jobs
      ? 0
      : jobs.filter((j) => j.status === "queued" && j.created_at <= job.created_at).length +
        (jobs.some((j) => j.status === "running") ? 1 : 0);

  return (
    <div className="app">
      <header className="topbar">
        <a
          className="brand"
          href="#"
          onClick={(e) => {
            e.preventDefault();
            select(null);
          }}
        >
          <img className="brand-logo" src="/logo.svg" alt="" width={66} height={30} />
          <span className="brand-name wordmark">stemsep.</span>
        </a>
        <span className="tagline">Music Source Separation</span>
        {email && (
          <a
            className="btn btn-ghost logout"
            href={LOGOUT_URL}
            onClick={(e) => {
              // Stemy zostają na dysku przeglądarki, więc kasujemy je przed wylogowaniem
              e.preventDefault();
              void clearStemCache().finally(() => {
                window.location.href = LOGOUT_URL;
              });
            }}
          >
            Log out
          </a>
        )}
      </header>

      {jobsError && (
        <div className="banner">
          Can't reach the API server ({jobsError}). Is <code>stemsep serve</code> running?
        </div>
      )}
      {actionError && (
        <div className="banner" role="alert">
          {actionError}
          <button type="button" className="banner-close" onClick={() => setActionError(null)}>
            ×
          </button>
        </div>
      )}

      <main className="layout">
        <aside className="sidebar">
          <UploadForm models={models} info={info} onCreated={onCreated} />
          <JobList
            jobs={jobs}
            models={models}
            selectedId={selectedId}
            onSelect={select}
          />
          {email && (
            <p className="account" title={email}>
              {email}
            </p>
          )}
        </aside>

        <div className="main-column">
          <section className="content">
            {selected ? (
              <JobView
                job={selected}
                model={models.find((m) => m.id === selected.model)}
                queuePosition={queuePosition(selected)}
                onDelete={onDelete}
                onRename={onRename}
              />
            ) : (
              <EmptyState missing={selectedId !== null && jobs !== null} />
            )}
          </section>
          <footer className="footer">© 2026 Szymon Chwastek</footer>
        </div>
      </main>
    </div>
  );
}

function EmptyState({ missing }: { missing: boolean }) {
  return (
    <div className="empty">
      <img className="empty-logo" src="/logo.svg" alt="" width={320} height={147} />
      {missing ? (
        <>
          <h2>Job not found</h2>
          <p className="muted">It may have been deleted. Pick another one from the history.</p>
        </>
      ) : (
        <>
          <h2>
            Welcome to <span className="wordmark">stemsep.</span>
          </h2>
          <p className="muted">
            Upload a track, pick a model and listen to vocals, drums, bass and the rest
            separately. Mute, solo and mix them, then download the WAV files.
          </p>
        </>
      )}
    </div>
  );
}
