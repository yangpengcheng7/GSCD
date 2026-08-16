# Security scan report

Scan date: 2026-08-16. Scope: every candidate path, including hidden names; `.git` metadata is excluded from content scans.

| Path | Type | Action |
|---|---|---|
| Candidate tree | credential-value patterns (`password=`, `passwd=`, tokens, API keys, GitHub PATs, Bearer values, private/OpenSSH keys) | No match; no action required |
| Candidate tree | private infrastructure (root-home, temporary-data, home/mount prefixes, drive-letter paths, SSH host/provider strings) | No match; no action required |
| Candidate tree | sensitive filenames (`.env`, private-key names, `known_hosts`, `credentials`, key/pem files) | No match; no action required |
| Candidate tree | phone-number/personal-email patterns | No match; no action required |
| Documentation | public GitHub remote/account identifier | Expected public repository metadata; retained |
| Scope documentation | words naming excluded GOLD007/unpublished/debug categories | Exclusion statements only; no such implementation or dataset is present |

Result: **no secret, credential, private absolute path, or private contact detail was found**. The password used for authenticated server access was supplied out of band and was never written into the candidate.
