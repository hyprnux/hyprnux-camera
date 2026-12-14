# Contributing

The rules for the README, commits and pull requests.

## README rule

The README is the shop window of the component. It says what the component does, how to install it, how to use and configure it, what it is compatible with and its license.

- Usage only: commands and examples over prose
- Implementation details go to developer documentation under `docs/`, linked from the README: internals, thresholds, test bench, build internals
- Every path and link a document cites exists in the repository, and every license it cites has its text at the root

## Commits

Conventional Commits: `type(scope): summary`.

- The subject is at most 72 columns, with no final period. Details go in the body
- One commit per subject. Squash fix-ups into the commit they fix before asking for a review
- `(#NN)` in the subject only names an existing issue
- No ticket or card numbers from private trackers
- No `Co-Authored-By` trailer and no tool-attribution line

## Code review criteria

Review your own change against these criteria before opening a pull request, and again after every change made during the review.

- Correctness: the change does what its description says, edge cases and error paths included
- No performance regression: memory and CPU at rest do not grow. When the change touches a service, a loop or a watcher, measure before and after
- Nothing runs when the feature is off: no timer, no thread, no watcher
- Defaults are unchanged: someone who changes no setting sees no difference, unless the pull request says so
- Tests cover the change, and the existing ones pass
- README and docs match the code
- The whole diff is read, not only the last commit

## Pull requests

- Target the default branch, and keep your branch up to date with it
- Title: short, in the form of a commit subject
- Description: what changed, why, how it was checked, and the points that need the reviewer's attention
- The change passed the code review criteria; figures measured before and after are in the description
- README and docs follow the README rule
- Update `CHANGELOG.md` when the repository keeps one by hand
- The CI is green; without a CI, run the tests locally and say so in the description
- The settings application stays an optional dependency
- Nothing from your own machine or from private tooling: no local paths, no personal names, no secrets
- Read the whole diff before opening the pull request, and again before asking for the merge
