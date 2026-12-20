import { useEffect, useRef, useState } from "react";

import { zipUrl, type Job, type ModelInfo } from "../api";
import { baseName, formatDuration, formatTime, formatWhen } from "../format";
import { useNow } from "../hooks";
import { DownloadIcon, MoreIcon } from "./icons";
import { StatusBadge } from "./JobList";
import { Mixer } from "./Mixer";

interface Props {
  job: Job;
  model: ModelInfo | undefined;
  queuePosition: number; // 1 = następne w kolejce; 0, gdy zadanie nie czeka
  onDelete: (job: Job) => void;
  onRename: (job: Job, name: string) => Promise<void>;
}

export function JobView({ job, model, queuePosition, onDelete, onRename }: Props) {
  return (
    <div className="job-view">
      <header className="job-header">
        <JobTitle key={job.id} job={job} onRename={onRename} onDelete={onDelete} />
        <JobMeta job={job} model={model} />
      </header>

      {job.status === "done" && <Mixer key={job.id} job={job} />}
      {job.status === "running" && <RunningView job={job} />}
      {job.status === "queued" && (
        <div className="panel status-panel">
          <p className="status-title">Waiting in queue</p>
          <p className="muted">
            {queuePosition > 1
              ? `${queuePosition - 1} job(s) ahead. Separations run one at a time.`
              : "Starts as soon as the current separation finishes."}
          </p>
        </div>
      )}
      {job.status === "failed" && (
        <div className="panel status-panel">
          <p className="status-title">Separation failed</p>
          <pre className="error-details">{job.error ?? "Unknown error"}</pre>
        </div>
      )}

      {job.status === "done" && (
        <div className="job-actions">
          <a className="btn btn-primary" href={zipUrl(job.id)}>
            <DownloadIcon size={16} /> Download All
          </a>
        </div>
      )}
    </div>
  );
}

// Tytuł utworu z menu; "Rename" zamienia go w pole edycji: Enter lub kliknięcie obok
// zapisuje, Esc anuluje
function JobTitle({ job, onRename, onDelete }: Pick<Props, "job" | "onRename" | "onDelete">) {
  const name = baseName(job.filename);
  const [draft, setDraft] = useState<string | null>(null); // null = tryb podglądu
  const [saving, setSaving] = useState(false);
  // Enter i Esc zamykają pole, a samo zniknięcie pola może jeszcze wywołać blur:
  // flaga pilnuje, żeby zapis poszedł tylko raz
  const closing = useRef(false);

  const start = () => {
    closing.current = false;
    setDraft(name);
  };

  async function finish(value: string | null) {
    if (closing.current) return;
    closing.current = true;
    const next = value?.trim();
    if (next && next !== name) {
      setSaving(true);
      await onRename(job, next);
      setSaving(false);
    }
    setDraft(null);
  }

  return (
    <div className="job-title">
      {draft === null ? (
        <>
          <h1 title={job.filename}>{name}</h1>
          <StatusBadge job={job} />
        </>
      ) : (
        <input
          className="title-input"
          aria-label="Song name"
          title="Enter to save, Esc to cancel"
          value={draft}
          maxLength={200}
          autoFocus
          readOnly={saving}
          onChange={(e) => setDraft(e.target.value)}
          onFocus={(e) => e.target.setSelectionRange(e.target.value.length, e.target.value.length)}
          onBlur={() => void finish(draft)}
          onKeyDown={(e) => {
            if (e.key === "Enter") void finish(draft);
            if (e.key === "Escape") void finish(null);
          }}
        />
      )}
      <JobMenu job={job} disabled={saving} onRename={start} onDelete={() => onDelete(job)} />
    </div>
  );
}

interface MenuProps {
  job: Job;
  disabled: boolean;
  onRename: () => void;
  onDelete: () => void;
}

// Menu pod trzema kropkami; zamyka je wybór pozycji, kliknięcie obok, Esc i wyjście Tabem
function JobMenu({ job, disabled, onRename, onDelete }: MenuProps) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      trigger.current?.focus();
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const choose = (action: () => void) => () => {
    setOpen(false);
    action();
  };

  // Nazwę można zmienić dopiero po separacji: wcześniej nadpisałby ją worker
  const canRename = job.status === "done" || job.status === "failed";
  const canDelete = job.status !== "running";
  const hint = "Available once the separation has finished";

  return (
    <div
      ref={root}
      className="job-menu"
      onBlur={(e) => {
        if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false);
      }}
    >
      <button
        ref={trigger}
        type="button"
        className="icon-btn"
        aria-label="More actions"
        aria-expanded={open}
        title="More actions"
        disabled={disabled}
        onClick={() => setOpen(!open)}
      >
        <MoreIcon size={20} />
      </button>
      {open && (
        <div className="menu">
          <button
            type="button"
            disabled={!canRename}
            title={canRename ? undefined : hint}
            onClick={choose(onRename)}
          >
            Rename
          </button>
          <button
            type="button"
            className="danger"
            disabled={!canDelete}
            title={canDelete ? undefined : hint}
            onClick={choose(onDelete)}
          >
            Delete
          </button>
        </div>
      )}
    </div>
  );
}

function RunningView({ job }: { job: Job }) {
  const now = useNow(1000);
  const elapsed = job.started_at ? (now - new Date(job.started_at).getTime()) / 1000 : 0;
  const percent = job.progress !== null ? Math.round(job.progress * 100) : null;

  return (
    <div className="panel status-panel">
      <p className="status-title">
        {job.stage ?? "Working"}…{percent !== null && <span className="muted"> {percent}%</span>}
      </p>
      <div className={`progress${job.progress === null ? " indeterminate" : ""}`}>
        <div className="progress-bar" style={{ width: `${(job.progress ?? 0) * 100}%` }} />
      </div>
      <p className="muted">
        Running for {formatTime(Math.max(elapsed, 0))}
        {job.stage === "Loading model" && " · the first use of a model downloads its weights"}
      </p>
    </div>
  );
}

function JobMeta({ job, model }: { job: Job; model: ModelInfo | undefined }) {
  const now = useNow(30_000);
  const items: [string, string][] = [["Model", model?.label ?? job.model]];
  if (job.device) items.push(["Device", job.device.toUpperCase()]);
  if (job.duration_s !== null) items.push(["Length", formatTime(job.duration_s)]);
  if (job.separation_s !== null) items.push(["Separation", formatDuration(job.separation_s)]);
  if (job.separation_s !== null && job.duration_s) {
    // Real-time factor: czas separacji / długość utworu; < 1 oznacza szybciej niż czas rzeczywisty
    items.push(["RTF", (job.separation_s / job.duration_s).toFixed(2)]);
  }
  items.push(["Added", formatWhen(job.created_at, now)]);

  return (
    <dl className="job-meta">
      {items.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
