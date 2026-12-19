import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import "@fontsource/pixelify-sans/latin-600.css";

import { App } from "./App";
import "./index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
