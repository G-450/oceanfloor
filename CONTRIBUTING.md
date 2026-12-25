# Contributing Guidelines

Rules for branching, commits, pull requests, and keeping this repository clean and reproducible for our 4-person team.

## 1. Branching Strategy

We use a simple **two-protected-branch + short-lived topic branch** workflow:

| Branch | Purpose | Direct pushes? |
|---|---|---|
| `main` | Stable, verified milestones (demo-ready / submission-ready). | **No** — PR from `develop` only |
| `develop` | Integration branch for completed, reviewed work. | **No** — PR from topic branch only |
| `feat/<short-name>` | New pipeline module or feature (e.g., `feat/clahe-enhancement`). | Owner only |
| `exp/<short-name>` | Experiment configs, evaluation scripts, or result summaries. | Owner only |
| `fix/<short-name>` | Bug fixes (e.g., `fix/colmap-windows-paths`). | Owner only |
| `docs/<short-name>` | Documentation or report updates. | Owner only |
| `chore/<short-name>` | Dependencies, configs, repo maintenance. | Owner only |

### Rules
- Always branch off the latest `develop` (run `git checkout develop && git pull`).
- Keep branches **short-lived** and focused on **one task** — avoid giant multi-phase branches.
- Delete topic branches after they are merged.
- Never force-push (`git push --force`) to `main` or `develop`. Use `--force-with-lease` only on your own unmerged topic branch if you rebased.

## 2. Commit Message Rules (Conventional Commits)

Format:

```text
<type>(<scope>): <imperative summary>

[optional body explaining WHY, parameters changed, or verification run]
```

### Allowed Types
- `feat` — new functionality (e.g., preprocessing method, COLMAP runner, metric script)
- `fix` — bug fix
- `exp` — experiment config, evaluation protocol, or reproducible metric table/plot
- `refactor` — code restructure without behavior change
- `docs` — README, methodology notes, report updates
- `test` — validation or unit tests
- `chore` — `.gitignore`, `requirements.txt`, tooling, repo setup

### Suggested Scopes
`data`, `preprocessing`, `calibration`, `reconstruction`, `evaluation`, `visualization`, `app`, `config`, `docs`, `repo`

### Good Examples
- `feat(preprocessing): add multi-scale retinex enhancement module`
- `fix(reconstruction): handle spaces in Windows paths when invoking COLMAP.bat`
- `exp(evaluation): log E0-E3 feature matching metrics for BVI-Coral 11414`
- `docs(data): document SeaThru-NeRF pre-white-balanced caveat`

### Bad Examples (avoid)
- `update`
- `final final fix`
- `added stuff`

Keep the subject line **≤ 72 characters**, lowercase after the colon, imperative mood ("add", not "added"), and no trailing period.

## 3. Pull Request (PR) Rules

1. **No direct pushes** to `main` or `develop` — all changes enter via PR.
2. **PR title** follows the Conventional Commits format (`type(scope): summary`).
3. **Fill out the PR template** (`.github/pull_request_template.md`) including exact command/output used to verify the change.
4. **Keep PRs reviewable:** aim for one logical deliverable per PR (~≤ 400 changed lines excluding configs/docs).
5. **Required approvals:** at least **1 teammate approval** (the designated reviewer for that phase) before merging. Do not self-approve.
6. **Merge strategy:**
   - Topic branch → `develop`: **Squash and merge** (keeps `develop` history clean and readable).
   - `develop` → `main`: **Create a merge commit** (preserves milestone boundaries).
7. **Green checks before merge:** no broken imports, no hardcoded absolute paths (`C:\Users\...`), no untracked leftover files.
8. **Sync before opening/merging:** ensure your branch is up to date with `develop` and conflicts are resolved cleanly.

## 4. Data, Binaries & Reproducibility Rules

- **Never commit** raw videos, image datasets, extracted frames, COLMAP databases (`*.db`), dense clouds (`*.ply`), meshes (`*.obj`), or `.venv/` / `tools/`. They are ignored via `.gitignore`.
- Document every dataset in [data/README.md](data/README.md) with source URL, DOI, license, and folder placement.
- All experiments must record:
  - exact dataset/sequence name,
  - preprocessing method and parameters,
  - COLMAP version (`4.2.1` CUDA) and exact CLI options,
  - runtime and any failed runs (do **not** silently drop failures!).
- Small summary artifacts (e.g., final CSV metric tables or compressed comparison plots) should only be committed intentionally (`git add -f`) when agreed upon for the final report/README.
- Every teammate must use Python `3.12` + `.venv` built from `requirements.txt` and `COLMAP 4.2.1`.

## 5. GitHub Branch Protection Settings (to enable after pushing)

Local Git cannot enforce PR reviews on its own. Once the repo is pushed to GitHub, the repo owner should enable **Settings → Branches → Branch protection rules** (or Rulesets) for both `main` and `develop`:
- [x] Require a pull request before merging
- [x] Require at least **1 approval**
- [x] Dismiss stale pull request approvals when new commits are pushed
- [x] Require conversation resolution before merging
- [x] Block force pushes and branch deletions
- [x] (Optional) Restrict `main` PR merges to repo owner / milestone reviews only
