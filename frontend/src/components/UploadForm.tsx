import { useMemo, useRef, useState, type DragEvent, type FormEvent } from "react";

import { api, type Job, type ModelInfo, type ServerInfo } from "../api";
import { formatBytes } from "../format";
import { stemStyle } from "../stems";
import { UploadIcon } from "./icons";

interface Props {
  models: ModelInfo[];
  info: ServerInfo | null;
  onCreated: (job: Job) => void;
}

export function UploadForm({ models, info, onCreated }: Props) {
  const [file, setFile] = useState<File | null>(null);
  // Pusty wybór pokazuje podpowiedź "Choose a model"; stemy i opis pojawiają się po wyborze
  const [model, setModel] = useState("");
  const [dragging, setDragging] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const families = useMemo(() => {
    const groups = new Map<string, ModelInfo[]>();
    for (const m of models) groups.set(m.family, [...(groups.get(m.family) ?? []), m]);
    return [...groups];
  }, [models]);

  const selected = models.find((m) => m.id === model);
  const extensions = info?.audio_extensions ?? [];
  const uploading = uploadProgress !== null;

  function pick(candidate: File | undefined) {
    if (!candidate) return;
    setError(null);
    const dot = candidate.name.lastIndexOf(".");
    const ext = dot > 0 ? candidate.name.slice(dot).toLowerCase() : "";
    if (extensions.length && !extensions.includes(ext)) {
      setError(`Unsupported file type. Use one of: ${extensions.join(", ")}`);
      return;
    }
    if (candidate.size === 0) {
      setError("File is empty");
      return;
    }
    if (info && candidate.size > info.max_upload_mb * 1024 * 1024) {
      setError(`File is larger than the ${info.max_upload_mb} MB limit`);
      return;
    }
    setFile(candidate);
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    if (!uploading) pick(e.dataTransfer.files[0]);
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!file || !model) return;
    setError(null);
    setUploadProgress(0);
    try {
      const job = await api.uploadJob(file, model, setUploadProgress);
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
      onCreated(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploadProgress(null);
    }
  }

  return (
    <form className="panel upload" onSubmit={submit}>
      <h2 className="panel-title">New Separation</h2>

      <label
        className={`dropzone${dragging ? " dragging" : ""}${file ? " has-file" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept={["audio/*", ...extensions].join(",")}
          disabled={uploading}
          onChange={(e) => pick(e.target.files?.[0])}
        />
        <UploadIcon size={22} />
        {file ? (
          <span className="dropzone-file">
            <strong title={file.name}>{file.name}</strong>
            <small>{formatBytes(file.size)} · click to change</small>
          </span>
        ) : (
          <span className="dropzone-hint">
            <strong>Drop a song here</strong>
            <small>or click to browse · max {info?.max_upload_mb ?? "…"} MB</small>
          </span>
        )}
      </label>

      <select
        aria-label="Model"
        className={model ? undefined : "placeholder"}
        value={model}
        onChange={(e) => setModel(e.target.value)}
        disabled={uploading}
      >
        <option value="" disabled>
          Choose a model
        </option>
        {families.map(([family, items]) => (
          <optgroup key={family} label={family}>
            {items.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
                {m.id === info?.default_model ? " (default)" : ""}
              </option>
            ))}
          </optgroup>
        ))}
      </select>

      {selected && (
        <div className="model-info">
          <div className="stem-chips">
            {selected.stems.map((s) => (
              <span key={s} className="stem-chip" style={stemStyle(s)}>
                {s}
              </span>
            ))}
          </div>
          <p>{selected.description}</p>
        </div>
      )}

      {error && <p className="form-error">{error}</p>}

      <button className="btn btn-primary" type="submit" disabled={!file || !model || uploading}>
        {uploading ? `Uploading… ${Math.round((uploadProgress ?? 0) * 100)}%` : "Separate"}
      </button>
      {uploading && (
        <div className="progress small">
          <div className="progress-bar" style={{ width: `${(uploadProgress ?? 0) * 100}%` }} />
        </div>
      )}
    </form>
  );
}
