import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";

// Placeholder until phase 8: proves the build, the gateway static serving and /api work.
function App() {
  const [status, setStatus] = useState<string>("Loading…");
  useEffect(() => {
    fetch("/api/status")
      .then((r) => r.json())
      .then((s) => setStatus(`Serving model v${s.serving?.model_version ?? "?"}, stage ${s.stage}`))
      .catch(() => setStatus("The gateway is not answering."));
  }, []);
  return <main className="p-8 font-sans">{status}</main>;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
