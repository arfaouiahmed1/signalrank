# Security

Report vulnerabilities through GitHub's private vulnerability reporting (the repository's Security tab). Please do not open public issues for them.

## What the API does

- **Input limits:** CV text must be 20 to 20,000 characters, `k` must be 1 to 50, uploads are capped at 5 MB and must be PDF or text.
- **Rate limiting:** `slowapi`, 60 requests per minute by default and 30 per minute on `/rank` and `/rank/file`. Over the limit it returns `429`.
- **CORS:** only the origins in `ALLOWED_ORIGINS` (default: localhost). No credentials, GET and POST only.
- **Headers:** `nosniff`, `X-Frame-Options: DENY`, a strict referrer policy, a permissions policy, and a `default-src 'none'` content security policy on API responses (the interactive docs pages are exempt). HSTS is added over HTTPS.
- **No database and no user accounts.** CVs are processed in memory and not stored or logged by the application.
- **Secrets:** none in the repository. Docker publishing reads its credentials from GitHub secrets, and `.env` files are ignored.

## Automated checks

CI runs the linter, the tests and the result checks. A security workflow (`.github/workflows/security.yml`: CodeQL, dependency review, `pip-audit`, `npm audit`, gitleaks, Trivy) is in the repository but is **currently disabled**, so none of those scans run.

## Known limits

- The demo has no authentication. Anyone who can reach the API can rank a CV, within the rate limit.
- Uploaded PDFs are parsed with `pypdf`; keep it updated.
- A CV sent to a public deployment is sent to that server. Do not paste real personal data into a demo you do not run yourself.
