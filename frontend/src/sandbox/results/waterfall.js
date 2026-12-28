/* From profit before costs to what is left, as the steps of a waterfall.
 *
 * Every step hangs where the one before it ended, so the drawing is the sum itself: the
 * first bar minus each cost is the last bar. */

/* `charges` is the server's {gross, slippage, brokerage, taxes, net}. Each step gets
 * `top` and `height` in percent of the drawing's height, and `end`, the level it ends on
 * (where the next one starts). `zero` is the level of no profit and no loss. */
export function waterfall(charges) {
  const costs = [
    ["Slippage", charges.slippage], ["Brokerage", charges.brokerage], ["Charges and taxes", charges.taxes],
  ];
  const steps = [{ label: "Before costs", value: charges.gross, from: 0, to: charges.gross, total: true }];
  for (const [label, cost] of costs) {
    const from = steps.at(-1).to;
    steps.push({ label, value: -cost, from, to: from - cost, total: false });
  }
  /* The server's own figure, not the last step, so that rounding cannot show two answers. */
  steps.push({ label: "Net profit", value: charges.net, from: 0, to: charges.net, total: true });

  const levels = [0, ...steps.map((step) => step.to)];
  const highest = Math.max(...levels);
  const span = highest - Math.min(...levels) || 1;  /* 1 when nothing happened at all */
  const percent = (level) => 100 * (highest - level) / span;
  return {
    zero: percent(0),
    steps: steps.map(({ label, value, from, to, total }) => ({
      label, value, total,
      top: percent(Math.max(from, to)), height: 100 * Math.abs(to - from) / span, end: percent(to),
    })),
  };
}
