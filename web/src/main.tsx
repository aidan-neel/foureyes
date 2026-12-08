import { syncRenderMode, ThemeProvider, Toaster, TooltipProvider } from "@neel-ui/react";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app";
import "./styles.css";

syncRenderMode();

const root = document.getElementById("root");
if (!root) throw new Error('index.html needs an element with id="root".');

createRoot(root).render(
  <StrictMode>
    <ThemeProvider storageKey="yolo-patch-forge-theme">
      <TooltipProvider>
        <App />
        <Toaster />
      </TooltipProvider>
    </ThemeProvider>
  </StrictMode>,
);
