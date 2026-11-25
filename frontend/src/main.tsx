import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import "./index.css";
import { LiveProvider } from "./live";
import { Shell } from "./components/Shell";
import { Home } from "./pages/Home";
import { Explain } from "./pages/Explain";
import { FixedPage } from "./pages/Fixed";
import { Decisions } from "./pages/Decisions";
import { Models } from "./pages/Models";
import { Traffic } from "./pages/Traffic";
import { Results } from "./pages/Results";
import { Notice } from "./components/bits";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <LiveProvider>
        <Shell>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/explain" element={<Explain />} />
            <Route path="/fixed" element={<FixedPage />} />
            <Route path="/decisions" element={<Decisions />} />
            <Route path="/models" element={<Models />} />
            <Route path="/traffic" element={<Traffic />} />
            <Route path="/results" element={<Results />} />
            <Route path="*" element={<Notice tone="empty">There is no page here. Use the tabs above.</Notice>} />
          </Routes>
        </Shell>
      </LiveProvider>
    </BrowserRouter>
  </StrictMode>,
);
