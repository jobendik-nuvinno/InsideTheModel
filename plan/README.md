# AgentVision project contract — version 1.1

Version 1.1 lets an acceptance criterion name its requirement and tests (see slices below). It is
backward compatible: a version 1 plan reads unchanged.

This folder (`plan/`) is the project's plan and progress record. It is written by the
developer (usually Claude Code) and read — never modified — by
AgentVision.

Design rules:

- **Each fact has exactly one home.** Nothing in this folder repeats what can be derived.
- **Recorded ≠ verified.** A slice's `status` is what the developer *claims*. AgentVision
  separately shows what Git and verification evidence *prove*.
- **Tolerant.** Unknown fields are ignored; missing files simply turn features off.

```
plan/
  PROJECT.md          project manifest + summary            (canonical: milestones)
  requirements.json   requirement register                  (canonical: requirement definitions)
  slices/S01-x.md     one file per vertical slice           (canonical: slice scope + status)
  STATUS.md           handover note                         (canonical: next / waiting_on / blockers)
  DECISIONS.md        decision log                          (canonical: decisions)
  evidence/*.json     verification runs, machine-written    (canonical: what ran, where, result)
  verify.sh           the evidence recorder
  README.md           this document
```

Derived by AgentVision, **never stored**: requirement status, milestone status, counts,
percentages, "current slice", session history, staleness.

## PROJECT.md

```markdown
---
contract: agentvision/1.1
name: Acme Notes
milestones:
  - id: M1
    title: Core note editing
    goal: A user can create, edit and find notes offline.
  - id: M2
    title: Sync
---
One or two paragraphs: what is being built and for whom. Optional architecture overview.
```

## requirements.json

```json
{
  "schema": "agentvision.requirements/1",
  "source": "docs/SPEC.md",
  "requirements": [
    {
      "id": "R-001",
      "title": "Create a note",
      "text": "A user can create a note with a title and a Markdown body.",
      "source": "SPEC.md §2.1",
      "priority": "must",
      "acceptance": ["Saving a note with an empty title is rejected with a message"]
    }
  ]
}
```

- `id` is stable forever. Never renumber; append new requirements.
- Optional `status` is only for scope decisions that cannot be derived: `deferred` or
  `dropped` (with a reason in `note`). Do not record progress here.

## slices/S01-name.md

```markdown
---
id: S01
title: Create and list notes
milestone: M1
status: planned            # planned | active | blocked | review | done | dropped
requirements: [R-001, R-002]
depends_on: []
blocked_by: ""             # required when status is blocked
---
## Goal
What works for the user when this slice is done (end to end, demonstrable).

## Acceptance
- [ ] Creating a note shows it in the list (R-001) · test: "creates a note"
- [ ] Notes are listed newest first (R-002) · tests: "lists notes", "sorts newest first"
- [ ] `plan/verify.sh --slice S01 -- npm test` passes on a clean tree

## Notes
Design notes, discoveries, slice-local decisions.

## Outcome
(Written when done: what was delivered and which evidence run proves it.)
```

- File name: `<id>-<kebab-name>.md`. IDs: `S01`, `S02`, …; inserts use a letter suffix (`S03a`).
- A slice is *vertical*: it cuts through all layers needed to deliver working behaviour.
- `status` is the only progress field. Prefer one `active` slice per working agent.
- **Criterion references (1.1, optional).** After a criterion's text, name the requirement it
  proves in parentheses — `(R-001)`, an ID from `requirements.json` — and the tests that prove it:
  ` · test: "name"` for one, ` · tests: "a", "b"` for several, each in double quotes and nothing
  else after the marker (otherwise the line stays plain text). A name is the test's own title, or
  more of its path when a title repeats: `upload.test.ts > uploads a PDF` (`>` or `›` between
  file, describe blocks and title). AgentVision shows each criterion with its tests' last
  observed status: failing while the latest run naming it says so; passing only when a report file
  of a run says so (below); otherwise unknown — test output names only failing tests.

## Per-test results (optional)

Test output names only failing tests. To let AgentVision see passing ones too, make the test runner
also write a report into `.agentvision/` in the folder the tests run in, and add `.agentvision/`
to `.gitignore`:

- vitest: `reporters: ['default', ['json', { outputFile: '.agentvision/test-report.json' }]]`
- jest: `--json --outputFile=.agentvision/test-report.json`
- other runners: JUnit XML to `.agentvision/junit.xml` (or one file per run in
  `.agentvision/test-reports/`)

AgentVision only reads these files, and uses a report for a test run only when the report started
within that run; otherwise the tests stay unknown.

## STATUS.md

```markdown
---
updated: 2026-10-28T21:40:00Z
next:
  - Finish S04 search ranking
waiting_on:
  - "API key for the sync provider (needed by S07)"
blockers: []
---
Short handover notes for the next session (≤ 40 lines): context that is not obvious from
the slices or Git.
```

AgentVision marks STATUS.md as possibly stale when code commits were made after it was last
committed.

## DECISIONS.md

```markdown
## D-001 — Use SQLite for local storage
Date: 2026-10-28 · Status: accepted · Slices: S02
Context, decision, consequences — a few lines each.
```

## evidence/*.json (written only by verify.sh)

```json
{
  "schema": "agentvision.evidence/1",
  "run_id": "20261028T214000Z-3f9c2a7-S01",
  "slice": "S01",
  "requirements": ["R-001"],
  "command": "npm test",
  "exit_code": 0,
  "result": "pass",
  "commit": "3f9c2a71d0b84e6a9c1f2e5d7b3a0c8e4f6d1a29",
  "branch": "main",
  "tree_clean": true,
  "started_at": "2026-10-28T21:40:00Z",
  "finished_at": "2026-10-28T21:40:12Z",
  "duration_s": 12,
  "output_tail": "Tests  42 passed (42)"
}
```

Usage: `plan/verify.sh [--slice S01] [--req R-001,R-002] -- <command…>`. The script exits
with the command's exit status. A run of the whole test suite is a **full-suite regression
run**, with or without `--slice`/`--req`: what the command runs decides, not the tag. A run
without `--slice` and `--req` whose command AgentVision cannot read counts as one too.
`tree_clean` is true only if the tree was clean before the command and the command neither
moved HEAD nor modified tracked files. `cwd` is the folder the command ran in, relative to the
repository root (`""` at the root), so a script such as `npm test` is read from that folder's
package.json; records without it are read at the root only when the repository has one package.json.
`output_tail` keeps the output's first 20 lines, its last 60 and, between them, every line shaped
like a test runner's summary or a compiler error (at most 40), marking what it left out, so each step
of a chained command (`sh -c 'A && B'`) keeps its own summary. The command itself is recorded as it
ran. Known limit: whatever the command prints in its first lines is kept in `plan/evidence/` and
committed with it — a command that prints a secret early (an echoed token, a connection string)
keeps it there; do not record such commands, or make them print less.

AgentVision counts a run as **verification** only if `result` is `pass`, `tree_clean` is
`true`, the commit is an ancestor of the current HEAD, and none of the slice's own files
(files touched by commits referencing the slice) changed since; a slice no commit references is
not verified while every commit in the history follows the convention above. When a slice's files
did change, a newer passing run that covers the command that verified the slice — the same
command, or the whole suite of the runner it narrowed (`npx playwright test` covers `npx
playwright test -g 'live view'` and `npx playwright test --headed`; `npm test` counts as the
command its package.json script ran at that run's commit, when that is one command) — on a clean,
current tree re-confirms it; another runner does not. A failing run holds what it covers until a later passing run of a
command that covers it clears it: on a clean tree, in the current branch's history at a commit
that contains the failing one, and able to fail (a test run must show tests passing; a passing
check clears a failing run of the same check, but never verifies anything). A failing full-suite
run holds every slice verified before it, whichever slice it was tagged with.

The command must be able to show behaviour: a test runner, or output that counts passing
tests. `true`, `exit 0`, `echo …`, `… || true`, a test piped into `tail`, a run with no tests,
a build or a file check are recorded but never count. Never edit a record: AgentVision checks
each one against Git (changed after it was added, dated before its commit), against its own
fields and against the transcripts (the recorder's own output line, a file tool writing it). A
run observed in a Claude Code session is shown as *observed*; others (CI, a terminal) still
count, as *record only*. In CI, verify.sh records the CI run (`origin`).

## Git conventions

- Commit subjects start with the slice ID (`S03: …`) or `plan:` for plan-only changes.
- Commit evidence files together with (or right after) the work they verify.
- Branches and worktrees are optional; if used, include the slice ID in the branch name.

## Optional: different location

Put `{"planDir": "docs/plan"}` in `.agentvision.json` at the repository root to keep this
folder elsewhere.
