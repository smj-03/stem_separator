import { useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from "react";

import { api, type Job, type ModelInfo, type ServerInfo } from "../api";
import { formatBytes } from "../format";
import { stemStyle } from "../stems";
import { UploadIcon } from "./icons";

const MODEL_STORAGE_KEY = "stemsep.model";

interface Props {
  models: ModelInfo[];
  info: ServerInfo | null;
  onCreated: (job: Job) => void;
}

export function UploadForm({ models, info, onCreated }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [model, setModel] = useState(() => localStorage.getItem(MODEL_STORAGE_KEY) ?? "");
  const [dragging, setDragging] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Model zapamiętany z poprzedniej wizyty, o ile nadal jest dostępny; inaczej domyślny z serwera
  useEffect(() => {
    if (models.length && !models.some((m) => m.id === model)) {
      setModel(info?.default_model ?? models[0].id);
    }
  }, [models, info, model]);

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
    const ext = candidate.name.slice(candidate.name.lastIndexOf(".")).toLowerCase();
    if (extensions.length && !extensions.includes(ext)) {
      setError(`Unsupported file type. Use one of: ${extensions.join(", ")}`);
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
      localStorage.setItem(MODEL_STORAGE_KEY, model);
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
      <h2 className="panel-title">New separation</h2>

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

      <label className="field">
        <span className="field-label">Model</span>
        <select value={model} onChange={(e) => setModel(e.target.value)} disabled={uploading}>
          {families.map(([family, items]) => (
            <optgroup key={family} label={family}>
              {items.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
      </label>

      {selected && (
        <div className="model-info">
          <p>{selected.description}</p>
          <div className="stem-chips">
            {selected.stems.map((s) => (
              <span key={s} className="stem-chip" style={stemStyle(s)}>
                {s}
              </span>
            ))}
          </div>
        </div>
      )}

      {error && <p className="form-error">{error}</p>}

      <button className="btn btn-primary" type="submit" disabled={!file || !model || uploading}>
        {uploading ? `Uploading… ${Math.round((uploadProgress ?? 0) * 100)}%` : "Separate stems"}
      </button>
      {uploading && (
        <div className="progress small">
          <div className="progress-bar" style={{ width: `${(uploadProgress ?? 0) * 100}%` }} />
        </div>
      )}
    </form>
  );
}
