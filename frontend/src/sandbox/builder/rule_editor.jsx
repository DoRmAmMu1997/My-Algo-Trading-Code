/* One side's rules, written as a sentence whose words are the controls:
 *
 *   Go long when  EMA 10 now  crosses above  EMA 25 now
 *            and  RSI 14 now  is above  55
 */
import { Choice, NumberInput } from "../fields.jsx";
import {
  OPERATORS, PRICES, isAlone, newRule, operandChoice, operandFor, setAt, withOperator,
} from "../strategy_document.js";

/* The menu "now, 1 candle ago, 2 candles ago, ..." up to the server's limit. */
function agoOptions(limit) {
  return Array.from({ length: limit + 1 }, (_, count) => [count, count === 0 ? "now" : `${count} candle${count > 1 ? "s" : ""} ago`]);
}

/* A price, an indicator with its settings, or a fixed number. `name` says which one this
 * is, for people who hear the page instead of seeing it. */
function OperandWords({ operand, onChange, catalogue, name }) {
  const groups = [...new Set(catalogue.indicators.map((item) => item.group))];
  const indicator = operand.kind === "indicator" && catalogue.indicators.find((item) => item.id === operand.id);
  return (
    <span className="operand">
      <select className="word" aria-label={name} title={indicator ? indicator.note : undefined} value={operandChoice(operand)}
        onChange={({ target }) => onChange(operandFor(target.value, catalogue))}>
        <optgroup label="Price">
          {PRICES.map(([field, text]) => <option key={field} value={`price:${field}`}>{text}</option>)}
        </optgroup>
        {groups.map((group) => (
          <optgroup key={group} label={group}>
            {catalogue.indicators.filter((item) => item.group === group)
              .map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
          </optgroup>
        ))}
        <optgroup label="Other"><option value="number">Number</option></optgroup>
      </select>
      {operand.kind === "number" && (
        <NumberInput className="word" aria-label={`${name}: number`} step="any" value={operand.value}
          onChange={(value) => onChange({ ...operand, value })} />
      )}
      {indicator && indicator.params.map((param) => (
        <NumberInput key={param.name} className="word" aria-label={`${name}: ${indicator.label} ${param.label}`} title={param.label}
          min={param.min} max={param.max} step={param.step} value={operand.params[param.name]}
          onChange={(value) => onChange(setAt(operand, ["params", param.name], value))} />
      ))}
      {indicator && indicator.lines.length > 1 && (
        <Choice className="word" aria-label={`${name}: line`} value={operand.line}
          options={indicator.lines.map((line) => [line.key, line.label])} onChange={(line) => onChange({ ...operand, line })} />
      )}
      {operand.kind !== "number" && (
        <Choice className={operand.ago ? "word" : "word quiet"} aria-label={`${name}: which candle`} value={operand.ago}
          options={agoOptions(catalogue.limits.ago)} onChange={(ago) => onChange({ ...operand, ago })} />
      )}
    </span>
  );
}

/* One comparison: left side, verb, right side, and a button to remove it. "Is rising" looks
 * at one value alone, so it has no right side. */
function Rule({ rule, onChange, onRemove, catalogue, name }) {
  return (
    <>
      <OperandWords operand={rule.left} name={`${name}, first value`} catalogue={catalogue}
        onChange={(left) => onChange({ ...rule, left })} />
      <Choice className="word verb" aria-label={`${name}, comparison`} value={rule.op}
        options={OPERATORS.map((item) => [item.id, item.text])} onChange={(op) => onChange(withOperator(rule, op, catalogue))} />
      {!isAlone(rule.op) && (
        <OperandWords operand={rule.right} name={`${name}, second value`} catalogue={catalogue}
          onChange={(right) => onChange({ ...rule, right })} />
      )}
      <button type="button" className="drop" aria-label={`Remove ${name}`} title="Remove this rule" onClick={onRemove}>×</button>
    </>
  );
}

/* `lead` starts the sentence ("Go long when"); `empty` is what it means without rules. */
export function RuleEditor({ block, onChange, catalogue, lead, empty, name }) {
  const { match, conditions } = block;
  const joiner = [["all", "and"], ["any", "or"]];
  return (
    <div className="rules" role="group" aria-label={name}>
      {conditions.length === 0 && <p className="empty">{empty}</p>}
      {conditions.map((rule, index) => (
        <div key={index} className="rule">
          <span className="lead">
            {index === 0 ? lead : (
              <Choice className="word" aria-label={`${name}: need all rules or any`} value={match} options={joiner}
                onChange={(value) => onChange({ ...block, match: value })} />
            )}
          </span>
          <span className="sentence">
            <Rule rule={rule} name={`${name} rule ${index + 1}`} catalogue={catalogue}
              onChange={(changed) => onChange(setAt(block, ["conditions", index], changed))}
              onRemove={() => onChange({ ...block, conditions: conditions.filter((_, other) => other !== index) })} />
          </span>
        </div>
      ))}
      {conditions.length < catalogue.limits.rules && (
        <button type="button" className="add" onClick={() => onChange({ ...block, conditions: [...conditions, newRule(catalogue)] })}>
          Add {conditions.length ? "another" : "a"} rule
        </button>
      )}
    </div>
  );
}
