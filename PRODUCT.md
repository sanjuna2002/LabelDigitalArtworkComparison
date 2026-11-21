# Label Verifier — product context

*Written from the brief; items marked (assumed) were inferred, not stated.*

## What it is
An internal QA tool that checks whether the client-required text in a **work order** appears on the
apparel **label artwork** before production. Each required item is reported as Matched, Wrong,
Missing, or the label carries Additional text the work order does not ask for. Matching is exact.

## Who uses it
- **Verifiers** (artwork/QA staff at the label printer): upload a work order and its artwork, read the
  result, note reviews. Several checks a day, at a desk, on a large monitor (assumed).
- **Viewers**: look up past verifications by WO / PO / customer.
- **Admins**: manage users, read the audit log.

## The one job per screen
- Results: "Is this artwork safe to produce, and if not, what exactly is wrong on which size/side?"
- Dashboard: "What has been checked recently and what still has issues?"
- History: "Find the verification for this work order."

## Voice
Plain trade words: work order, artwork, size, side, fibre content, care phrase. Errors name the
problem and the fix. No marketing tone.

## Visual direction (pinned by the user's mock-up)
Light grey canvas, white panels, one blue accent (score pill, primary action, progress), status chips
in green (Matched), red (Wrong), amber (Missing), indigo (Additional). Operate mode: precision and
restraint; colour goes on statuses and the score, not on chrome.
