/* The head of every result: what the idea earned, what trading it cost, and what is left.
 *
 * Laid out like the sum on a broker's contract note, because that is the question a
 * backtest has to answer. Most ideas make points; far fewer still make money afterwards. */
import { Rupees } from "./figures.jsx";
import { waterfall } from "./waterfall.js";

/* The colour of a bar: green or red for a result, grey for a cost. */
const tone = ({ total, value }) => (!total ? "cost" : value < 0 ? "loss" : "gain");

/* `charges` is the server's sum. Below 640 pixels the stylesheet stacks the steps and
 * leaves the drawing out. */
export function ContractNote({ charges }) {
  const { zero, steps } = waterfall(charges);
  return (
    <div className="contract-note">
      {steps.map((step, index) => (
        <div key={step.label} className={step.label === "Net profit" ? "step kept" : "step"}>
          <span className="label">{step.label}</span>
          {/* Costs stay grey: red belongs to the result, not to every line on the way. */}
          <span className="value"><Rupees value={step.value} signed={step.total} /></span>
          <span className="drawing" aria-hidden="true">
            <i className="zero" style={{ top: `${zero}%` }} />
            <i className={`bar ${tone(step)}`} style={{ top: `${step.top}%`, height: `${step.height}%` }} />
            {index < steps.length - 1 && <i className="link" style={{ top: `${step.end}%` }} />}
          </span>
        </div>
      ))}
    </div>
  );
}
