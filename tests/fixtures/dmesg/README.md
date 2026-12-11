# Recorded kernel-log lines

Real `NVRM:` lines copied from public bug reports and forum posts, kept exactly as posted:
prefixes, odd spacing, truncation and glued lines included. Each block is preceded by a
`# <source>` comment naming the issue or thread. Lines starting with `# ` are comments for the
tests and the parser ignores them (they contain no `NVRM: Xid`).

Every line was checked byte for byte against the raw source text (GitHub API bodies, Discourse
`/raw/`) when the fixtures were made on 2026-12-02. Only `rtx4060ti_590.log` is from a machine of ours.
