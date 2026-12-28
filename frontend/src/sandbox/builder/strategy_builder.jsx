/* The left side of the Sandbox page: the whole strategy as a form.
 *
 * The parent holds the strategy as one plain document. Every control here asks for a
 * changed copy of it and keeps nothing itself, except for rules that were switched off.
 * Menus and limits come from the server's catalogue, so the page never offers something the
 * server would refuse. */
import { useState } from "react";
import { Choice, Field, NumberInput, Section } from "../fields.jsx";
import {
  INDEX_TRADE, OPTION_TRADE, mirrored, newSide, setAt, withHold, withInstrument, withTrade,
} from "../strategy_document.js";
import { RuleEditor } from "./rule_editor.jsx";

const TRADE_KINDS = [["index", "Index points"], ["BUY", "Buy weekly options"], ["SELL", "Sell weekly options"]];
const UNITS = [["points", "points"], ["percent", "% of index"], ["atr", "x ATR(14)"], ["premium_percent", "% of premium"]];
const FIRST_DISTANCE = {
  stop: { unit: "points", value: 50 }, target: { unit: "points", value: 100 }, trail: { unit: "points", value: 50 },
};

/* Dates a while before the last candle, for the shortcut buttons. */
function yearsBefore(day, years) {
  const date = new Date(`${day}T00:00:00Z`);
  date.setUTCFullYear(date.getUTCFullYear() - years);
  return date.toISOString().slice(0, 10);
}

/* The strike menu, from deep in the money to far out of it. The numbers are what the server
 * calls `steps`: positive is out of the money. */
function strikeOptions(limit) {
  return Array.from({ length: 2 * limit + 1 }, (_, index) => {
    const steps = index - limit;
    if (steps === 0) return [0, "at the money"];
    return [steps, `${Math.abs(steps)} strike${Math.abs(steps) > 1 ? "s" : ""} ${steps > 0 ? "out of" : "in"} the money`];
  });
}

/* Which index, which candle size, and which days. */
function MarketSection({ document, change, catalogue, onDocument }) {
  const { range } = catalogue.instruments.find((item) => item.id === document.instrument);
  /* Set both ends of the period at once. An empty text means "no limit". */
  const dates = (start, end) => onDocument({ ...document, start, end });
  return (
    <Section title="Market">
      <Field label="Index">
        <Choice value={document.instrument} options={catalogue.instruments.map((item) => [item.id, item.id])}
          onChange={(id) => onDocument(withInstrument(document, id, catalogue))} />
      </Field>
      <Field label="Candles">
        <Choice value={document.timeframe} options={catalogue.timeframes.map((size) => [size, `${size} minute${size > 1 ? "s" : ""}`])}
          onChange={change(["timeframe"])} />
      </Field>
      <Field label="From">
        <input type="date" min={range?.first} max={range?.last} value={document.start} onChange={({ target }) => change(["start"])(target.value)} />
      </Field>
      <Field label="To">
        <input type="date" min={range?.first} max={range?.last} value={document.end} onChange={({ target }) => change(["end"])(target.value)} />
      </Field>
      {range ? (
        <div className="shortcuts">
          <button type="button" onClick={() => dates("", "")}>All dates</button>
          <button type="button" onClick={() => dates(yearsBefore(range.last, 3), "")}>Last 3 years</button>
          <button type="button" onClick={() => dates(yearsBefore(range.last, 1), "")}>Last year</button>
        </div>
      ) : (
        <p className="problem">
          No {document.instrument} candles yet. Run: python algo.py fetch-data --index {document.instrument.toLowerCase()}
        </p>
      )}
    </Section>
  );
}

/* What is bought or sold when a rule fires: the index itself, or a weekly option chosen by
 * strike or by price. */
function TradeSection({ document, change, catalogue, onDocument }) {
  const { trade } = document;
  const hasOptions = catalogue.instruments.find((item) => item.id === document.instrument).options;
  const kind = trade.kind === "index" ? "index" : trade.action;
  return (
    <Section title="What it trades">
      <Field label="Trade" hint={hasOptions ? undefined : `There is no ${document.instrument} option history`}>
        <Choice value={kind} options={hasOptions ? TRADE_KINDS : TRADE_KINDS.slice(0, 1)}
          onChange={(value) => onDocument(withTrade(document, value === "index" ? INDEX_TRADE
            : { ...(trade.kind === "option" ? trade : OPTION_TRADE), action: value }))} />
      </Field>
      {trade.kind === "option" && (
        <>
          <Field label="Choose by">
            <Choice value={trade.pick} options={[["strike", "strike"], ["premium", "premium"]]} onChange={change(["trade", "pick"])} />
          </Field>
          {trade.pick === "strike" ? (
            <Field label="Strike">
              <Choice value={trade.steps} options={strikeOptions(catalogue.limits.strikes)} onChange={change(["trade", "steps"])} />
            </Field>
          ) : (
            <Field label="Nearest to ₹">
              <NumberInput min="1" value={trade.premium} onChange={change(["trade", "premium"])} />
            </Field>
          )}
          <Field label="On expiry day" hint="Which contract a trade opened on an expiry day uses">
            <Choice value={trade.expiry_day} options={[["next", "next week's contract"], ["same", "that day's contract"]]}
              onChange={change(["trade", "expiry_day"])} />
          </Field>
        </>
      )}
    </Section>
  );
}

/* "(buys a CE)" beside the side's name, because which option a long trade uses depends on
 * whether options are bought or sold. */
function optionWords(trade, side) {
  if (trade.kind === "index") return "";
  const right = (side === "long") === (trade.action === "BUY") ? "CE" : "PE";
  return ` (${trade.action === "BUY" ? "buys" : "sells"} a ${right})`;
}

/* The entry and exit rules of one direction. */
function SideSection({ side, document, change, catalogue }) {
  /* Rules switched off are kept, so ticking the box again brings them back. */
  const [parked, setParked] = useState(null);
  const rules = document[side];
  const other = document[side === "long" ? "short" : "long"];
  /* Switching a side on brings back its own rules, else the other side's turned around,
   * else one example rule to start from. */
  function toggle(on) {
    if (!on) setParked(rules);
    change([side])(on ? parked ?? (other ? mirrored(other) : newSide(catalogue)) : null);
  }
  const title = side === "long" ? "Long" : "Short";
  return (
    <fieldset className="section side">
      <legend>
        <label>
          <input type="checkbox" checked={rules !== null} onChange={({ target }) => toggle(target.checked)} />
          {title}<span className="muted">{optionWords(document.trade, side)}</span>
        </label>
      </legend>
      {rules && (
        <>
          <RuleEditor name={`${title} entry`} lead={`Go ${side} when`} block={rules.entry} catalogue={catalogue}
            onChange={change([side, "entry"])} empty={`Nothing opens a ${side} yet.`} />
          <RuleEditor name={`${title} exit`} lead="Leave when" block={rules.exit} catalogue={catalogue}
            onChange={change([side, "exit"])}
            empty="No exit rule: trades close by stop, target or the clock." />
        </>
      )}
    </fieldset>
  );
}

/* A stop, target or trailing stop: a box to switch it on, then how far and in which unit. */
function DistanceField({ name, label, document, change }) {
  const distance = document[name];
  const units = document.trade.kind === "option" ? UNITS : UNITS.slice(0, 3);
  return (
    <div className="field">
      <label>
        <input type="checkbox" checked={distance !== null}
          onChange={({ target }) => change([name])(target.checked ? FIRST_DISTANCE[name] : null)} /> {label}
      </label>
      {distance && (
        <span className="pair">
          <NumberInput aria-label={`${label} distance`} min="0.05" step="any" value={distance.value} onChange={change([name, "value"])} />
          <Choice aria-label={`${label} unit`} value={distance.unit} options={units} onChange={change([name, "unit"])} />
        </span>
      )}
    </div>
  );
}

/* When trades may open, and whether they are closed the same day. */
function HoursSection({ document, change, onDocument }) {
  const { hours } = document;
  /* A time box for one of the hours, limited to market hours. */
  const time = (name) => (
    <input type="time" min="09:15" max="15:30" value={hours[name]} onChange={({ target }) => change(["hours", name])(target.value)} />
  );
  return (
    <Section title="Hours">
      <Field label="Hold">
        <Choice value={hours.hold} options={[["intraday", "close every day"], ["overnight", "keep overnight"]]}
          onChange={(hold) => onDocument(withHold(document, hold))} />
      </Field>
      <Field label="Enter from">{time("first_entry")}</Field>
      <Field label="Enter until">{time("last_entry")}</Field>
      {hours.hold === "intraday" && <Field label="Close at">{time("square_off")}</Field>}
    </Section>
  );
}

/* How many lots, and whether the number grows with profit. */
function SizeSection({ document, change }) {
  const { size } = document;
  return (
    <Section title="Size">
      <Field label="Lots"><NumberInput min="1" value={size.lots} onChange={change(["size", "lots"])} /></Field>
      <Field label="Units per lot" hint="Today's lot size, applied to every year so the years compare">
        <NumberInput min="1" value={size.lot_size} onChange={change(["size", "lot_size"])} />
      </Field>
      <Field label="Capital ₹" hint="Only used to show the return as a percentage">
        <NumberInput min="1000" step="1000" value={size.capital} onChange={change(["size", "capital"])} />
      </Field>
      <div className="field">
        <label>
          <input type="checkbox" checked={size.scaling !== null}
            onChange={({ target }) => change(["size", "scaling"])(target.checked ? { step: 100000, cut: true, max_lots: 0 } : null)} />
          {" "}Grow with profit
        </label>
      </div>
      {size.scaling && (
        <>
          <Field label="Add a lot per ₹">
            <NumberInput min="1000" step="1000" value={size.scaling.step} onChange={change(["size", "scaling", "step"])} />
          </Field>
          <Field label="Most lots" hint="0 means no limit">
            <NumberInput min="0" value={size.scaling.max_lots} onChange={change(["size", "scaling", "max_lots"])} />
          </Field>
          <div className="field">
            <label>
              <input type="checkbox" checked={size.scaling.cut} onChange={({ target }) => change(["size", "scaling", "cut"])(target.checked)} />
              {" "}Drop a lot after losing as much
            </label>
          </div>
        </>
      )}
    </Section>
  );
}

/* What every trade pays. Slippage is a share of the premium for options and index points
 * otherwise, so only the one that counts is shown. */
function CostSection({ document, change }) {
  const { costs, trade } = document;
  return (
    <Section title="Costs">
      {trade.kind === "option" ? (
        <Field label="Slippage %" hint="Lost on each side of every trade, as a share of the premium">
          <NumberInput min="0" step="0.1" value={costs.slippage_pct} onChange={change(["costs", "slippage_pct"])} />
        </Field>
      ) : (
        <Field label="Slippage, points" hint="Lost on each side of every trade">
          <NumberInput min="0" step="0.5" value={costs.slippage_points} onChange={change(["costs", "slippage_points"])} />
        </Field>
      )}
      <Field label="Brokerage ₹" hint="Per order; a trade is two orders">
        <NumberInput min="0" value={costs.brokerage} onChange={change(["costs", "brokerage"])} />
      </Field>
    </Section>
  );
}

/* The whole strategy as a form. `onDocument` gets the next document on every change. */
export function StrategyBuilder({ document, onDocument, catalogue }) {
  /* `change(["size", "lots"])` gives a function that stores a new value at that place. */
  const change = (path) => (value) => onDocument(setAt(document, path, value));
  const shared = { document, change, catalogue, onDocument };
  return (
    <>
      <Field label="Name">
        <input type="text" maxLength={catalogue.limits.name} value={document.name} onChange={({ target }) => change(["name"])(target.value)} />
      </Field>
      <MarketSection {...shared} />
      <TradeSection {...shared} />
      <SideSection side="long" {...shared} />
      <SideSection side="short" {...shared} />
      <Section title="Stops and targets">
        <DistanceField name="stop" label="Stop" {...shared} />
        <DistanceField name="target" label="Target" {...shared} />
        <DistanceField name="trail" label="Trailing stop" {...shared} />
      </Section>
      <HoursSection {...shared} />
      <SizeSection {...shared} />
      <CostSection {...shared} />
    </>
  );
}
