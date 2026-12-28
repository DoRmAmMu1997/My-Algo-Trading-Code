import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "../shared/dashboard.css";
import { LivePage } from "./live_page.jsx";

createRoot(document.getElementById("root")).render(<StrictMode><LivePage /></StrictMode>);
