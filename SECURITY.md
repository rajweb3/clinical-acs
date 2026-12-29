# Security and operational boundaries

Use an access-controlled machine and encrypted storage. Keep recordings, transcripts, stage caches, temporary waveforms and review artifacts within the authorized environment. The run directory must be private to its user. Restrict local input files to trusted recordings and the documented JSON formats. Use a separate output directory for each consultation and use environment-specific retention controls.

The GPU run script mounts the selected audio, optional legacy transcript and model snapshots read-only. It disables network access, drops Linux capabilities and uses a read-only root filesystem. Model fetch is an explicit connected step with no consultation mounts. Use a short-lived read token through a controlled environment only during provisioning. Do not place tokens in source, files committed to Git, shell history or model configuration. A Docker administrator can inspect a container environment.

Only install trusted dependencies, snapshots and local provider factories. Review third-party terms. A checksum detects accidental changes against a trusted manifest. A malicious writer to the manifest or a run directory can change the integrity records. Restrict access accordingly.

Atomic replacements protect individual outputs. Use `parrotletx check-run DIR` before consuming a session or read it through `read_verified_run(DIR)`. These take a shared lock and check the completion state and session digest. Read after the writer exits. A crash can leave a private worker directory or an old committed result. Close workers and inspect the run before applying the approved retention process. Never prune unrelated deployments or caches.

The offline viewer displays sensitive text using text nodes. It validates the original file bytes for playback. A replay with no preexisting source identity still requires human verification of the original pairing. The viewer does not prove speaker roles, treatment details or clinical accuracy. No generated record should be finalized without clinician review.
