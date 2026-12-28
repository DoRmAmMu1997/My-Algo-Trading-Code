/* The drawing of the contract note, as plain numbers: every step has to start where the
 * last one ended. */
import { expect, it } from "vitest";
import { waterfall } from "../../src/sandbox/results/waterfall.js";

const step = (drawing, label) => drawing.steps.find((item) => item.label === label);

it("hangs every cost where the one before it ended, down to what is left", () => {
  const drawing = waterfall({ gross: 100, slippage: 60, brokerage: 30, taxes: 30, net: -20 });
  /* From +100 at the top to -20 at the bottom: 120 in all, so 1 is 100/120 percent. */
  const percent = (amount) => expect.closeTo(100 * amount / 120, 6);
  expect(drawing.zero).toEqual(percent(100));
  expect(step(drawing, "Before costs")).toMatchObject({ value: 100, top: 0, height: percent(100), end: 0 });
  expect(step(drawing, "Slippage")).toMatchObject({ value: -60, top: 0, height: percent(60), end: percent(60) });
  expect(step(drawing, "Brokerage")).toMatchObject({ value: -30, top: percent(60), height: percent(30), end: percent(90) });
  expect(step(drawing, "Charges and taxes")).toMatchObject({ top: percent(90), height: percent(30), end: percent(120) });
  /* The result starts from zero again, like the first bar. */
  expect(step(drawing, "Net profit")).toMatchObject({ value: -20, top: percent(100), height: percent(20) });
});

it("draws an idea that lost money even before costs below the line", () => {
  const drawing = waterfall({ gross: -50, slippage: 25, brokerage: 25, taxes: 0, net: -100 });
  expect(drawing.zero).toBe(0);
  expect(step(drawing, "Before costs")).toMatchObject({ top: 0, height: 50 });
  expect(step(drawing, "Net profit")).toMatchObject({ top: 0, height: 100 });
});

it("draws nothing, without dividing by zero, when nothing happened", () => {
  const drawing = waterfall({ gross: 0, slippage: 0, brokerage: 0, taxes: 0, net: 0 });
  expect(drawing.steps.every((item) => item.height === 0 && item.top === 0)).toBe(true);
});
