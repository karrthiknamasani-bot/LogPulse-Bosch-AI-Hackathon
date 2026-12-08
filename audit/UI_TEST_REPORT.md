# LogPulse — UI & Browser Verification Report

- **Target URL:** `http://localhost:8502`
- **Test Tool:** Playwright MCP (`browser_navigate`, `browser_resize`, `browser_click`, `browser_wait_for`, `browser_snapshot`, `browser_console_messages`)
- **Resolutions Tested:** `1920x1080` and `1440x900`
- **Browser Console Errors:** `0` (`Total messages: 0 (Errors: 0, Warnings: 0)`)

## Pages & Views Verified
| Page / Tab | Status | Key Verification Evidence |
|---|---|---|
| Command Center | PASS | Dataset-scoped KPIs (`kalaki`/`loghub`), separated LogHub 1-min gap-aware timeline, error rate by scenario, component activity, recent alerts, dynamic Milestone 1 & 2 status |
| Dataset Explorer (Overview) | PASS | `372,685` raw lines, `338,280` parsed records, `7,665` VM sequences, 7-file inventory |
| Dataset Explorer (Dataset Comparison) | PASS | `"Available"` / `"Not Available"` text badges + qualified sequence overlap evidence |
| Dataset Explorer (Raw Logs) | PASS | Searchable raw sample expanders for all 7 source files |
| Dataset Explorer (Data Quality) | PASS | Raw line accounting chart (`E1–E92`, `E0`, continuations, blank/malformed) + field availability |
| Structured Logs | PASS | Elastic Kibana-style filters, bounded 500-row pagination (filtering applied before cap), `Inspect Row Details` direct selector |
| Events & Metrics | PASS | `E0` unmatched separated from matched templates, log-scale severity chart, error rate by scenario, `nova-api` latency, VM sequence length distribution |
| Feature Explorer | PASS | 27 engineered features, raw-to-vector transformation, Normal vs Abnormal table & histogram, feature catalog, Isolation Forest vectors, alert baseline comparison |
| Detection Engine | PASS | Separate `kalaki_vm_sequences`, `loghub_5min_windows`, `loghub_vm_sequences` evaluation, Confusion Matrix, detector comparison, score semantics disclaimer |
| Live Monitoring | PASS | `Historical Log Replay` label, Start/Pause/Resume/Step/Reset, live KPI strip, 70/30 layout, monospace terminal, alert evidence panel |
| Log Analysis Agent | PASS | Agent status, `first_flagged_event_pos`, `Instance ID`/`Request ID`/`source_file:line_no` in monospace, baseline vs observed, deterministic explanation |
| Findings & Insights | PASS | Milestone 1 & 2 summaries, limitations, Day 2 handoff, JSON & CSV exports |

## UI/UX Fixes Applied During Audit
1. **Active Sidebar Button Contrast:** Fixed white-on-white active `type="primary"` button by styling `button[kind="primary"]` to `#242424` background / `#FAFAFA` text / `#292929` border, and inactive `button[kind="secondary"]` to transparent / `#A3A3A3` with `#1A1A1A` hover.
2. **Dataset Scope Consistency:** Scoped Command Center KPIs & charts to the selected `global_dataset` (`kalaki` or `loghub`) instead of silently mixing LogHub timelines with Kalaki scenario error rates.
3. **LogHub Time-Series Gaps:** Applied `.asfreq("1min")` + `connectgaps=False` so unrecorded intervals between separate LogHub runs are not connected by misleading diagonal lines.
4. **Terminology & Transparency:** Renamed `Error Frequency Trend` -> `Error Rate by Scenario`, separated `E0` unmatched counts, replaced raw boolean checkboxes with `"Available"` / `"Not Available"`, and labelled `Live Replay Alerts` vs `Saved Replay Alerts (dhcp_off)`.
