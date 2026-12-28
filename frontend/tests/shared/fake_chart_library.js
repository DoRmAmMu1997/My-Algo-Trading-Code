/* A stand-in for lightweight-charts that records what it was asked to draw.
 *
 * jsdom has no canvas, so the real library cannot run in these tests. The page's own
 * decisions -- which series exist, what data they hold, where the viewport is -- are
 * what they check, and this keeps all of it readable. */
class FakeSeries {
  constructor(type, options, pane) {
    Object.assign(this, { type, options, pane, data: [], updates: [], priceLines: [] });
    this.pixels = {};
  }
  setData(data) { this.data = data; this.updates = []; }
  update(bar) { this.updates.push(bar); }
  applyOptions(options) { this.options = { ...this.options, ...options }; }
  createPriceLine(options) { this.priceLines.push(options); return options; }
  removePriceLine(line) { this.priceLines = this.priceLines.filter((item) => item !== line); }
  priceToCoordinate(price) { return price in this.pixels ? this.pixels[price] : null; }
  coordinateToPrice(y) { return 1000 - y; }
}

class FakeChart {
  constructor(options) {
    this.options = options;
    this.series = [];
    this.paneCount = 1;
    this.paneHeights = {};
    this.removedPanes = [];
    this.fits = 0;
    this.range = { from: 0, to: 100 };
    this.rangeListeners = [];
    this.clickListeners = [];
    this.crosshairListeners = [];
  }
  addSeries(type, options, pane = 0) {
    this.paneCount = Math.max(this.paneCount, pane + 1);
    const series = new FakeSeries(type, options, pane);
    this.series.push(series);
    return series;
  }
  removeSeries(series) { this.series = this.series.filter((item) => item !== series); }
  panes() {
    return Array.from({ length: this.paneCount }, (_, index) => ({
      setHeight: (height) => { this.paneHeights[index] = height; },
    }));
  }
  removePane(index) { this.removedPanes.push(index); this.paneCount -= 1; }
  applyOptions(options) { this.options = { ...this.options, ...options }; }
  subscribeClick(listener) { this.clickListeners.push(listener); }
  subscribeCrosshairMove(listener) { this.crosshairListeners.push(listener); }
  timeScale() {
    return {
      fitContent: () => { this.fits += 1; },
      getVisibleLogicalRange: () => this.range,
      setVisibleLogicalRange: (range) => { this.range = range; },
      subscribeVisibleLogicalRangeChange: (listener) => { this.rangeListeners.push(listener); },
    };
  }
  remove() { this.removed = true; }
  titled(title) { return this.series.filter((item) => item.options.title === title); }
}

/* Stands in for the chart library: it draws nothing and remembers everything it was told,
 * which is what the tests look at. */
export function fakeChartLibrary() {
  const library = {
    charts: [],
    createChart(_container, options) {
      const chart = new FakeChart(options);
      library.charts.push(chart);
      return chart;
    },
    createSeriesMarkers(series, markers) { series.markers = markers; },
    CandlestickSeries: "candles", LineSeries: "line", BaselineSeries: "baseline",
    LineStyle: { Solid: 0, Dotted: 1 }, LineType: { Simple: 0, WithSteps: 1 }, CrosshairMode: { Normal: 0 },
  };
  return library;
}
