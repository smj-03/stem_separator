// Typy i wywołania REST API (stemsep/api/app.py). Kształty odpowiadają modelom Pydantic.

export type JobStatus = "queued" | "running" | "done" | "failed";

export interface Job {
  id: string;
  filename: string;
  model: string;
  status: JobStatus;
  stage: string | null;
  progress: number | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  device: string | null;
  sample_rate: number | null;
  duration_s: number | null;
  separation_s: number | null;
  stems: string[];
}

export interface ModelInfo {
  id: string;
  family: string;
  label: string;
  description: string;
  stems: string[];
}

export interface ServerInfo {
  max_upload_mb: number;
  default_model: string;
  audio_extensions: string[];
}

export const isActive = (job: Job) => job.status === "queued" || job.status === "running";

// FastAPI zwraca błędy jako {"detail": "..."} albo, przy walidacji, listę obiektów z polem msg
function errorMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => (d as { msg?: string }).msg ?? String(d)).join("; ");
  }
  return `Request failed (HTTP ${status})`;
}

// Sesja wygasła albo użytkownik nie jest zalogowany: serwer prowadzi do logowania w Cognito
export const LOGIN_URL = "/api/auth/login";
export const LOGOUT_URL = "/api/auth/logout";

export function redirectToLogin(): never {
  window.location.href = LOGIN_URL;
  throw new Error("Redirecting to login…");
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (res.status === 401) redirectToLogin();
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(errorMessage(body, res.status));
  }
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const api = {
  me: () => request<{ email: string }>("/api/me"),
  info: () => request<ServerInfo>("/api/info"),
  models: () => request<ModelInfo[]>("/api/models"),
  jobs: () => request<Job[]>("/api/jobs"),
  deleteJob: (id: string) => request<void>(`/api/jobs/${id}`, { method: "DELETE" }),
  // Serwer zostawia rozszerzenie pliku, więc wysyłamy samą nazwę utworu
  renameJob: (id: string, name: string) =>
    request<Job>(`/api/jobs/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),

  // XMLHttpRequest zamiast fetch, bo tylko on raportuje postęp wysyłania
  uploadJob(file: File, model: string, onProgress: (fraction: number) => void): Promise<Job> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/jobs");
      xhr.responseType = "json";
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) onProgress(e.loaded / e.total);
      };
      xhr.onload = () => {
        if (xhr.status === 401) redirectToLogin();
        if (xhr.status === 201) resolve(xhr.response as Job);
        else reject(new Error(errorMessage(xhr.response, xhr.status)));
      };
      xhr.onerror = () => reject(new Error("Network error while uploading the file"));
      const form = new FormData();
      form.append("file", file);
      form.append("model", model);
      xhr.send(form);
    });
  },
};

export const stemUrl = (jobId: string, stem: string, download = false) =>
  `/api/jobs/${jobId}/stems/${encodeURIComponent(stem)}${download ? "?download=true" : ""}`;

export const zipUrl = (jobId: string) => `/api/jobs/${jobId}/stems.zip`;
