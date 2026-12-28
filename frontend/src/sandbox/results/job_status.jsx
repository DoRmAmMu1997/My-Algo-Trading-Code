/* What a background job is doing, or why it stopped. */
export function JobStatus({ job }) {
  if (job.running) {
    return (
      <div className="job" role="status">
        <progress aria-label={job.step} {...(job.total ? { value: job.done, max: job.total } : {})} />
        <span>{job.step}{job.total > 0 && ` (${job.done} of ${job.total})`}</span>
        <button type="button" onClick={job.cancel}>Cancel</button>
      </div>
    );
  }
  if (job.state === "failed") return <p className="problem" role="alert">{job.error}</p>;
  if (job.state === "cancelled") return <p className="job" role="status">Cancelled.</p>;
  return null;
}
