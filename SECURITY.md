# Security Policy

## Supported Versions

The `main` branch is the only actively maintained line. Security fixes are
released as patch versions on top of the latest tagged release.

| Version       | Supported          |
| ------------- | ------------------ |
| `main` (HEAD) | ✅ Yes             |
| Older tags    | ❌ No (please upgrade) |

## Reporting a Vulnerability

**Please do not open a public GitHub issue for security problems.**

To report a vulnerability privately:

1. Email **erikmagonaraprofilo@gmail.com** with subject `SECURITY: <short summary>`.
2. Include:
   - A description of the issue and the impact you observed.
   - Steps to reproduce (request / payload / module).
   - Affected file(s) and commit hash, if known.
   - Optional: a suggested fix.
3. You should receive an acknowledgement within **72 hours**.
4. We aim to ship a patch or mitigation within **14 days** for high-severity
   findings, **30 days** for medium severity.

If you do not receive a response within 7 days, please re-send the email — it
may have been filtered.

## Scope

In scope:

- The Streamlit application code in `app.py` and `src/`.
- Bundled HTTP clients, retry logic, and external API integrations.
- Configuration defaults shipped in `.streamlit/config.toml`, `.env.example`,
  and `requirements.txt`.
- Cached data handling under `.cache/` and `logs/`.

Out of scope:

- Vulnerabilities in third-party services (Streamlit Cloud, NASA APIs, Open
  Topo Data, SoilGrids, GDELT, GDACS, etc.) — please report those upstream.
- Self-inflicted issues from running the app with developer-mode flags
  (`showErrorDetails = true`, `enableXsrfProtection = false`).
- Denial-of-service via expensive map queries on the user's own infrastructure.

## Threat Model

This project is a **single-tenant geospatial intelligence dashboard** intended
for individual analysts. It is not a multi-tenant SaaS. Assumptions:

- Users run the app locally or behind a trusted reverse proxy.
- API keys live in `.env` (git-ignored) — never in code or commits.
- Cached responses under `.cache/` are treated as untrusted data and
  re-validated on read.

## Hardening Already Applied

| Area                     | Status |
| ------------------------ | ------ |
| Cross-site request forgery protection | Enabled in `.streamlit/config.toml` |
| Error-detail leak in production       | Disabled (`showErrorDetails = false`) |
| HTTP retry storms                     | Bounded (1 connect retry, 1 read retry, 0.3s backoff) |
| Cross-site scripting in user-rendered HTML | 231 files audited; user-input always passes through `html.escape()` |
| Bare exception swallowing             | 0 occurrences (`except:` rewritten to `except Exception:` everywhere) |
| Shell-out with user data              | 0 occurrences across the codebase |
| Dynamic code evaluation               | 0 occurrences across the codebase |
| Secrets in source                     | 0 occurrences (verified by audit Round 4) |
| Coordinate input validation           | NaN/inf/out-of-range rejected at `location_context.py` and `data_hub.py` |

## Known Residual Risks

These are tracked but not yet closed. Reports against them are welcome.

- **Cache deserialization:** Files under `.cache/` are produced by the app
  itself. If an attacker can write into that directory, they can influence
  app behavior on next read. Mitigation: do not run the app with a
  cache directory writable by untrusted users.
- **Third-party API trust:** Responses from external APIs are validated for
  shape but not signed. A compromised upstream could feed misleading data.
- **No rate-limiting at the app layer:** Rely on the hosting platform
  (Streamlit Cloud, reverse proxy) for request throttling.

## Disclosure Policy

We follow **coordinated disclosure**:

1. Report received and acknowledged.
2. Patch developed in a private branch.
3. Patch released as a tagged version with credit to the reporter (unless
   anonymity is requested).
4. Public advisory posted in `CHANGELOG.md` and as a GitHub Security
   Advisory **at least 7 days after** the patch is available, so users have
   time to upgrade.

Thank you for helping keep TerraScout AI users safe.
