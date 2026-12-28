/* Where the Sandbox page starts: puts it into the empty element of sandbox.html. */
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "../shared/dashboard.css";
import "./sandbox.css";
import { SandboxPage } from "./sandbox_page.jsx";

createRoot(document.getElementById("root")).render(<StrictMode><SandboxPage /></StrictMode>);
