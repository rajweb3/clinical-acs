# Working on ParrotletX

This repository is the speech layer of Conversation Harness. Preserve source text, original audio time, auditable uncertainty and replaceable providers. Open [the review brief](docs/CODEX_HANDOFF.md), [architecture](docs/ARCHITECTURE.md) and [release checklist](docs/ACCEPTANCE_CRITERIA.md) before changing behavior.

## Project decisions

- Keep module names feature-based. Do not add another ASR project's package, runtime, cache, Docker image or server directory as a dependency. Keep third-party attribution in NOTICE and the associated license. Review the pinned public code using the source notes if it is relevant to the change.
- Use local models with verified files. Keep provisioning separate from inference. Never execute Python supplied with a downloaded checkpoint. Do not silently fall back from BF16 to FP16.
- Preserve integer 16 kHz sample coordinates, the original chunk text, character ranges and review flags. Leave ambiguous assignments null. Keep doctor and patient roles unknown. Do not add automatic medication corrections or clinical advice.
- Keep the T4 profile at one concurrent GPU worker and batch size one unless there is measured evidence for a change. Keep CPU tests independent of credentials. Reject unsupported settings and incomplete model outputs with actionable errors.
- Leave existing deployments, recordings and baselines read-only. Keep tokens, patient data, local paths and generated transcripts out of commits and CI artifacts. New test data must be synthetic or explicitly cleared.
- Record decision-changing uncertainties with the user. For routine maintenance, select the smallest compatible change and document why. Do not report a GPU, clinical or accuracy gate as passed from synthetic tests.

## Verification

From the repository root in a prepared environment, run the commands below. For GPU work, use the separate [runbook](docs/AWS_DEPLOYMENT.md).

```bash
ruff check src tests examples
ruff format --check src tests examples
python -m unittest discover -s tests -v
bash -n deploy/ec2.sh
git diff --check
```

Check the skipped-test count. Update tests, docs, artifact versioning and acceptance evidence together. Bump the pipeline cache version when stage semantics change. Report exact checks, unverified paths and any performance tradeoffs. Keep a clean working tree for handoff.
