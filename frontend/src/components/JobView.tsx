import { zipUrl, type Job, type ModelInfo } from "../api";
import { baseName, formatDuration, formatTime, formatWhen } from "../format";
import { useNow } from "../hooks";
import { DownloadIcon, TrashIcon } from "./icons";
import { StatusBadge } from "./JobList";
import { Mixer } from "./Mixer";

interface Props {
  job: Job;
  model: ModelInfo | undefined;
  queuePosition: number; // 1 = następne w kolejce; 0, gdy zadanie nie czeka
  onDelete: (job: Job) => void;
}

export function JobView({ job, model, queuePosition, onDelete }: Props) {
  return (
    <div className="job-view">
      <header className="job-header">
        <div className="job-title">
          <h1 title={job.filename}>{baseName(job.filename)}</h1>
          <StatusBadge job={job} />
        </div>
        <JobMeta job={job} model={model} />
        <div className="job-actions">
          {job.status === "done" && (
            <a className="btn btn-primary" href={zipUrl(job.id)}>
              <DownloadIcon size={16} /> Download all (ZIP)
            </a>
          )}
          <button
            type="button"
            className="btn btn-ghost danger"
            disabled={job.status === "running"}
            title={job.status === "running" ? "Can't delete while running" : undefined}
            onClick={() => onDelete(job)}
          >
            <TrashIcon size={16} /> Delete
          </button>
        </div>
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
  const items: [string, string][] = [["Model", model?.label ?? job.model]];
  if (job.device) items.push(["Device", job.device.toUpperCase()]);
  if (job.duration_s !== null) items.push(["Length", formatTime(job.duration_s)]);
  if (job.separation_s !== null) items.push(["Separation", formatDuration(job.separation_s)]);
  if (job.separation_s !== null && job.duration_s) {
    // Real-time factor: czas separacji / długość utworu; < 1 oznacza szybciej niż czas rzeczywisty
    items.push(["RTF", (job.separation_s / job.duration_s).toFixed(2)]);
  }
  items.push(["Added", formatWhen(job.created_at)]);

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
