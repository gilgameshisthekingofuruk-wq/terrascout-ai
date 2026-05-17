# Documentation Index — Alphabetical

A complete index of every documentation file with a one-line purpose.

| File | Topic | Lines |
|---|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture, lazy loading, foundry stack, data flow | ~140 |
| [AUTO_ANALYZER.md](AUTO_ANALYZER.md) | 10-task parallel runner, ThreadPoolExecutor, synthesis | ~110 |
| [BROWSER_USE.md](BROWSER_USE.md) | OSINT agent, click-on-map chat, 3-tier backend | ~150 |
| [CACHE_SYSTEM.md](CACHE_SYSTEM.md) | 3-tier cache, TTL by data class, MD5 keys, traversal defence | ~130 |
| [CORRELATION_ENGINE.md](CORRELATION_ENGINE.md) | 10-domain correlation matrix, influence network, clusters | ~120 |
| [DATA_SOURCES.md](DATA_SOURCES.md) | 35+ free APIs catalog, rate-limit policy, caching strategy | ~100 |
| [FOUNDRY_PIPELINE.md](FOUNDRY_PIPELINE.md) | 5-stage orchestrator, payload schema, HTML report | ~140 |
| [GLOBE_INTELLIGENCE.md](GLOBE_INTELLIGENCE.md) | Real-time 3D globe, 7 APIs, 14 dashboard sections | ~140 |
| [INDEX.md](INDEX.md) | This file | — |
| [INSTALLATION.md](INSTALLATION.md) | Quick install, multi-Python gotchas, env vars | ~140 |
| [KEY_SWAP_MANAGER.md](KEY_SWAP_MANAGER.md) | API key rotation, cooldown, exponential backoff | ~140 |
| [LOGGING.md](LOGGING.md) | 3-handler architecture, log families, decorator | ~110 |
| [MODULES.md](MODULES.md) | 313 modules, 10 categories, render strategies | ~150 |
| [MODULE_LOADER.md](MODULE_LOADER.md) | Lazy import dispatcher, IMPORT_MAP, cache | ~140 |
| [MONTE_CARLO.md](MONTE_CARLO.md) | Risk simulation, triangular distribution, 6-zone classification | ~150 |
| [PERFORMANCE.md](PERFORMANCE.md) | Boot time, dossier 8-15s, VLM cost matrix, memory profile | ~120 |
| [PREDICTIVE_ENGINE.md](PREDICTIVE_ENGINE.md) | Holt forecasting, compound effects, trend labels | ~80 |
| [PROMPT_TXT_MAPPING.md](PROMPT_TXT_MAPPING.md) | Prompt.txt → code traceability matrix (47/49 ✓) | ~110 |
| [RATE_LIMITER.md](RATE_LIMITER.md) | Politeness contracts, ToS-mandated limits, dashboard | ~110 |
| [README.md](README.md) | Project entry point + repo layout + numbers | ~120 |
| [SCENARIO_WARGAMING.md](SCENARIO_WARGAMING.md) | What-if simulator, Markov cascade, 10 predefined scenarios | ~120 |
| [SECURITY.md](SECURITY.md) | Threat model, sandboxing, XSS, secrets, network egress | ~140 |
| [STAGE1_CV.md](STAGE1_CV.md) | Canny/Sobel/Hough pipeline, 0-100 anomaly score, 5 labels | ~130 |
| [STYLES.md](STYLES.md) | 4-layer CSS architecture, Palantir overlay, animations | ~150 |
| [TELEGRAM_BOT.md](TELEGRAM_BOT.md) | 9 commands, allowlist, sandbox binding, async wrap | ~130 |
| [TESTING.md](TESTING.md) | Test harness, expected output, CI integration, manual flows | ~150 |
| [TILE_SEGMENTER.md](TILE_SEGMENTER.md) | Multimodal per-tile VLM, 4-tier backend, geo-attach | ~140 |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | 30+ common issues with concrete fixes | ~180 |
| [USER_ISOLATION.md](USER_ISOLATION.md) | Per-session sandbox, permissions, history.jsonl | ~140 |

**Total**: 28 documentation files, ~3700 lines of curated technical
content covering every major subsystem.

## Reading order for new contributors

1. `README.md` — landing page
2. `INSTALLATION.md` — get the app running
3. `ARCHITECTURE.md` — understand the layered structure
4. `MODULES.md` — see the 313-module catalog
5. `PROMPT_TXT_MAPPING.md` — verify which spec items are covered
6. `TESTING.md` — run the harness
7. Topic-specific docs as needed

## Reading order for security review

1. `SECURITY.md` — threat model + defences
2. `KEY_SWAP_MANAGER.md` — secret handling
3. `USER_ISOLATION.md` — sandboxing
4. `DATA_SOURCES.md` — outbound APIs
5. `TROUBLESHOOTING.md` — known issues

## Reading order for ops / deployment

1. `INSTALLATION.md` — setup
2. `PERFORMANCE.md` — capacity planning
3. `RATE_LIMITER.md` — upstream API contracts
4. `LOGGING.md` — log retention strategy
5. `TROUBLESHOOTING.md` — runbook
6. `TELEGRAM_BOT.md` — additional surface (if exposed)
