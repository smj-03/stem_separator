import type { Job, ModelInfo } from "../api";
import { baseName, formatWhen } from "../format";
import { useNow } from "../hooks";
import { TrashIcon } from "./icons";

interface Props {
  jobs: Job[] | null;
  models: ModelInfo[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onDelete: (job: Job) => void;
}

export function JobList({ jobs, models, selectedId, onSelect, onDelete }: Props) {
  // Odświeżamy etykiety typu "5 minutes ago"
  const now = useNow(30_000);
  const label = (id: string) => models.find((m) => m.id === id)?.label ?? id;

  return (
    <section className="panel history">
      <h2 className="panel-title">
        History {jobs && jobs.length > 0 && <span className="count">{jobs.length}</span>}
      </h2>
      {jobs === null ? (
        <p className="muted">Loading…</p>
      ) : jobs.length === 0 ? (
        <p className="muted">No separations yet. Upload a song to get started.</p>
      ) : (
        <ul className="job-list">
          {jobs.map((job) => (
            <li key={job.id}>
              <div
                role="button"
                tabIndex={0}
                className={`job-item${job.id === selectedId ? " selected" : ""}`}
                onClick={() => onSelect(job.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelect(job.id);
                  }
                }}
              >
                <div className="job-item-main">
                  <span className="job-item-name" title={job.filename}>
                    {baseName(job.filename)}
                  </span>
                  <span className="job-item-meta">
                    {label(job.model)} · {formatWhen(job.created_at, now)}
                  </span>
                  {job.status === "running" && (
                    <div className={`progress tiny${job.progress === null ? " indeterminate" : ""}`}>
                      <div
                        className="progress-bar"
                        style={{ width: `${(job.progress ?? 0) * 100}%` }}
                      />
                    </div>
                  )}
                </div>
                <StatusBadge job={job} />
                <button
                  type="button"
                  className="icon-btn danger"
                  title={job.status === "running" ? "Can't delete while running" : "Delete"}
                  aria-label={`Delete ${job.filename}`}
                  disabled={job.status === "running"}
                  onClick={(e) => {
                    e.stopPropagation();
                    onDelete(job);
                  }}
                >
                  <TrashIcon size={16} />
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export function StatusBadge({ job }: { job: Job }) {
  const text =
    job.status === "running" && job.progress !== null
      ? `${Math.round(job.progress * 100)}%`
      : { queued: "Queued", running: "Running", done: "Done", failed: "Failed" }[job.status];
  return <span className={`badge badge-${job.status}`}>{text}</span>;
}
