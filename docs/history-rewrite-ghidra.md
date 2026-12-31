# History rewrite: purge `tools/ghidra_12.0.4.zip` (or any future large blob)

> **Status:** ⚠ NOT YET PERFORMED, and **not currently required**.
> At the time this document was written, a local commit `a28d356`
> ("Create ghidra_12.0.4.zip") that added a ~500 MB Ghidra build at
> `tools/ghidra_12.0.4.zip` was prepared on a workstation clone of the
> repository, but GitHub's own 100 MB per-file push limit refused the
> upload, so the blob never reached `origin` or `upstream`.
>
> This document is kept as a **runbook** for the next time a large or
> policy-violating blob slips past the push limit (for example, a
> 95 MB binary that pre-commit hooks miss, several medium blobs that
> together bloat the pack, or a model-weights file added through the
> web UI). The procedure is destructive on a published repository and
> must be explicitly authorized by a maintainer before any of the
> commands below are run against `origin`. Treat the Ghidra incident
> as the worked example.

## 1. Why

The Ghidra incident (described above) is the triggering case for
this runbook. If a similar blob had reached `origin`, it would have
been reachable from every historical commit after its introduction,
and clone + `pip install` cost would be permanently inflated for every
downstream consumer of the `open-mythos` PyPI package.

Reverse-engineering tooling in-tree, and committed binaries of any
kind, violate two rules the project has already drafted in
`CORE_GUARDRAILS.md` (on branch `claude/core-guardrails-16acf8`,
quoted here verbatim so this document stands alone):

- **§1.3 — No reverse-engineering tooling in-tree.** "The repository
  must not vendor or ship third-party reverse-engineering suites
  (Ghidra, IDA, Binary Ninja, radare2, Hopper, JADX, Frida builds,
  etc.) or point users at pre-packaged binary drops. OpenMythos is a
  public-sources-only reconstruction; reverse-engineering workflows
  belong outside the repository."

- **§6.1 — No committed binaries.** "Do not commit compiled artifacts,
  installers, archives, or model weights into git. The repository
  ships as a PyPI package (`open-mythos`); any binary blob in history
  permanently inflates clone and install size for every downstream
  consumer. Large assets belong in release attachments, object
  storage, or Git LFS, never in `main`'s object graph."

If and when a blob like this does land, removing it from `HEAD`
alone is not enough — it must also be removed from every pack file
reachable from every ref. That is the operation this runbook covers.

## 2. What the rewrite changes

- Rewrites every commit reachable from every ref so that
  `tools/ghidra_12.0.4.zip` has never existed.
- Rewrites commit SHAs from `a28d356` onwards on `main`, and the tip
  SHA of every other branch and tag that contains that blob (git
  touches commits only when their contents change, so branches that
  diverged before `a28d356` are untouched).
- Repacks the remote so the ~500 MB pack entry is garbage collected.

Anything pinned to the old SHAs — forks, open PRs, open worktrees,
CI caches, deploy manifests — will need to be refreshed. **This is the
cost of the rewrite; the alternative is permanent clone-size inflation.**

## 3. Preferred tool: `git filter-repo`

`git filter-repo` is the modern, supported replacement for
`git filter-branch` (which the upstream git project has officially
deprecated). It is also what the GitHub docs recommend.

### 3.1 Install (one time, local only)

```bash
# macOS / Linux (pipx recommended)
pipx install git-filter-repo

# or via pip
python -m pip install --user git-filter-repo

# verify
git filter-repo --version
```

### 3.2 Pre-flight: work on a fresh mirror clone

Never run `filter-repo` against a working clone you care about. Clone
a mirror into a scratch directory:

```bash
cd /tmp
git clone --mirror https://github.com/kyegomez/OpenMythos.git \
    openmythos-rewrite.git
cd openmythos-rewrite.git

# Baseline size — save this number.
du -sh .
git count-objects -vH
```

### 3.3 Run the rewrite

```bash
git filter-repo \
    --invert-paths \
    --path tools/ghidra_12.0.4.zip \
    --force
```

Notes:
- `--invert-paths` tells `filter-repo` to *remove* the listed paths
  instead of *keeping* them.
- `--force` is required on a mirror clone (it has no working tree to
  protect). Do not add `--force` on a non-mirror clone.
- If other large blobs are discovered during the audit below, append
  more `--path <offender>` flags to the same invocation; running the
  tool once is safer than running it repeatedly.

### 3.4 Verify

```bash
# Repo should shrink by roughly 500 MB.
du -sh .
git count-objects -vH

# The path must be unreachable from every ref.
git log --all --full-history -- tools/ghidra_12.0.4.zip
# → expected: no output

# Filesystem consistency.
git fsck --full --strict

# Top-10 largest blobs still in the pack — sanity check.
git rev-list --objects --all \
  | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
  | awk '$1=="blob" {print $3, $4}' \
  | sort -nr \
  | head -n 10
```

## 4. Alternative tool: BFG Repo-Cleaner

BFG is simpler but less flexible. Use it only if `filter-repo` is
unavailable on the operator's machine.

```bash
# Still work in a fresh mirror clone (see §3.2).
cd /tmp/openmythos-rewrite.git

# Delete every blob whose path matches, across all history.
java -jar bfg.jar --delete-files 'ghidra_12.0.4.zip'

# BFG does not run the final cleanup for you.
git reflog expire --expire=now --all
git gc --prune=now --aggressive
```

Verification is the same as §3.4.

## 5. Publish the rewrite (destructive — maintainer approval required)

> **Not required for the Ghidra incident.** The `a28d356` commit that
> prompted this runbook never reached `origin` or `upstream` — GitHub's
> per-file push limit rejected the 486 MB blob at the gate — so there
> is no published history on either remote that needs rewriting. The
> commands below apply only when a mirror, a fork, or a push-with-LFS
> workaround has already placed a bad blob on a remote you own.

> **⚠ Everything below rewrites public history.** Do not run these
> commands without explicit written approval from a repository
> maintainer.

```bash
# Push every rewritten ref. --force-with-lease is safer than --force:
# it refuses the push if origin has moved since the mirror clone,
# which prevents clobbering a commit that landed during the rewrite.
git push --force-with-lease --mirror origin
```

If `--mirror` is not acceptable (e.g. because you want to preserve
branches that live only on `origin`), push each live branch and tag
individually:

```bash
git push --force-with-lease origin main
git push --force-with-lease origin <other-branch>   # per branch
git push --force-with-lease origin --tags
```

After the push, in the GitHub UI:
- Check that `main` points at the new tip SHA.
- Check that the repository size on the repo home page has dropped.
- Close any open PR whose base/head SHA is now orphaned, or ask the
  author to rebase on the rewritten `main`.

## 6. Collaborator recovery steps

Every collaborator with an existing clone must reset against the
rewritten remote. **Running `git pull` without a reset will merge the
old history back in and undo the rewrite.** Post the following to the
project chat / release notes once the rewrite is published:

```bash
# Save any local work you have not pushed yet.
git status
git stash push -u -m "pre-rewrite-wip-$(date +%s)"   # if dirty

# Pull the new refs without merging.
git fetch --all --prune

# Reset every tracked branch to its rewritten remote.
git checkout main
git reset --hard origin/main

# Repeat for any feature branch you were working on:
git checkout <branch>
git reset --hard origin/<branch>

# Restore stashed work on top of the new history.
git stash list
git stash apply stash@{0}   # resolve conflicts if any
```

Worktrees pinned to orphaned SHAs will refuse to fast-forward. Either
`git reset --hard origin/<branch>` inside each worktree, or remove and
re-add the worktree with `git worktree remove` / `git worktree add`.

## 7. Fork / downstream impact

- **Forks on GitHub** will keep the old history until their owners
  perform the same `fetch` + `reset --hard` dance against this repo,
  or sync via the GitHub "Sync fork" button (which does a fast-forward
  only — if that fails, they must reset manually).
- **Open pull requests** whose head was authored off the pre-rewrite
  history will show a stale diff; authors must rebase onto the new
  `main`.
- **Open worktrees** (including Claude Code worktrees) pinned to an
  old commit need the recovery steps in §6 before their next push.
- **CI caches and release artifacts** keyed off commit SHAs are
  invalidated; the next CI run will rebuild from scratch.

Document the rewrite in the repository `CHANGELOG` (or a GitHub
release note) so downstream users know why their SHAs moved.
