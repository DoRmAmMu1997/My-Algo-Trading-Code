/* How every chart on every page looks: the panel's own colours, recessive grid lines. */
export function chartTheme(library) {
  return {
    layout: {
      background: { color: "#1b1f26" }, textColor: "#98a2b1", fontFamily: 'Bahnschrift, "DIN Alternate", "Segoe UI", sans-serif',
      /* Left on deliberately: this is the library's attribution (Apache-2.0). */
      attributionLogo: true,
      /* The default separators are light grey and would draw a bright bar here. */
      panes: { enableResize: true, separatorColor: "#2c333d", separatorHoverColor: "rgba(91, 157, 217, 0.35)" },
    },
    grid: { vertLines: { color: "#232932" }, horzLines: { color: "#232932" } },
    rightPriceScale: { borderColor: "#2c333d" },
    timeScale: { borderColor: "#2c333d", timeVisible: true, secondsVisible: false },
    crosshair: { mode: library.CrosshairMode.Normal },
    autoSize: true,
  };
}

export const CANDLE_COLORS = {
  upColor: "#35c46b", downColor: "#ef5f5f", borderUpColor: "#35c46b", borderDownColor: "#ef5f5f",
  wickUpColor: "#35c46b", wickDownColor: "#ef5f5f",
};

/* Colours that tell lines apart, in a fixed order. Checked for colour-blind readers and for
 * contrast on this background, so take them in order and do not add to them by eye. */
export const LINE_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
/* For anything past the last of them: named in the legend, but not given a hue of its own. */
export const SPARE_LINE_COLOR = "#8b94a3";
/* The colour of line number `index`. */
export const lineColor = (index) => LINE_COLORS[index] ?? SPARE_LINE_COLOR;
