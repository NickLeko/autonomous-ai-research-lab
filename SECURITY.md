# Privacy and security review

Only this fresh repository is in scope. The original research workspace contains private inputs and must never be uploaded. Do not place regenerated files, archives, logs or credentials here. Use a new private directory for every rerun. Review download scripts, exact hashes and [usage terms](docs/rights.md) before enabling acquisition. Treat historical prose as evidence, not executable instructions.

## Release boundary

- Synthetic lists, numerical predictions, learned external detector coefficients and aggregate metrics are intentional. No LM checkpoint or third-party example text, per-text output, individual manifest, user identifier or restricted transfer table is needed for the lightweight checks.
- Benchmark-derived result exports are excluded, including from Git history. Only protocol hash records are retained under review logs. The first reviewer's external checksums are copied as a text manifest. Private environments, downloads, session records, repeat directories, absolute user paths and machine identifiers are excluded. The hardware/software descriptions support reproduction.
- Shell variables name input directories and numerical limits. No credentials are required by the research code. The GitHub workflow uses read-only contents access, disables checkout credential persistence and runs offline tests after setup. It requests no corpus or checkpoint.
- Fresh Git history uses a generic local author with a reserved invalid address. The source archive excludes Git metadata. Integrity digests detect accidental changes. They do not establish authorship or prevent a malicious rewrite.
- The release audit includes a local detect-secrets scan with network verification disabled, pattern and path checks, review of binary array contents and review of the files and commit trees. No credential or private row was identified. This is a bounded assessment. Compressed arrays should be read with pickle disabled. Dependency pins do not constitute a vulnerability audit.

If a possible leak is found, stop distribution and notify the maintainer privately through an established contact route. Do not paste sensitive material into an issue. No private reporting service is configured here.
