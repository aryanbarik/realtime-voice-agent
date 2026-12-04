# smoke-counter-retry

- profile: `v3-hosted`  overrides: `{}`
- git: `80ae129`  started: 2026-12-03T18:12:24  scenarios: 1

| metric | value |
|---|---:|
| task_success_rate | 0.0 |
| client_v2v_p50 | 1585.9 |
| client_v2v_p95 | 1840.8 |
| server_v2v_p50 | 1521.3 |
| server_v2v_p95 | 1746.8 |
| endpoint_wait_ms_p50 | 288.0 |
| asr_finalize_ms_p50 | 45.1 |
| llm_ttft_ms_p50 | 749.2 |
| tool_ms_p50 | 2.4 |
| tts_ttfa_ms_p50 | 75.8 |
| send_ms_p50 | 0.4 |
| network_ms_p50 | 64.6 |
| barge_in_client_p50 | n/a |
| barge_in_client_p95 | n/a |
| barge_in_server_p50 | n/a |
| false_cut_in_rate | 0.0 |
| wer | 0.2857 |
| name_number_error_rate | 0.0 |
| cost_per_3min_call_usd | 0.0909 |
| mean_call_s | 57.3 |

## Failed scenarios

- `counteroffer-01` (hangup): confirmed reservations {(5, '2026-12-01', '19:30')} != expected {(5, '2026-12-01', '18:30')}
