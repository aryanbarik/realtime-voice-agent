# smoke-edge

- profile: `v3-hosted`  overrides: `{}`
- git: `80ae129`  started: 2026-12-03T18:10:33  scenarios: 2

| metric | value |
|---|---:|
| task_success_rate | 0.5 |
| client_v2v_p50 | 1553.9 |
| client_v2v_p95 | 3294.5 |
| server_v2v_p50 | 1426.2 |
| server_v2v_p95 | 3230.3 |
| endpoint_wait_ms_p50 | 296.7 |
| asr_finalize_ms_p50 | 32.7 |
| llm_ttft_ms_p50 | 708.3 |
| tool_ms_p50 | 1.7 |
| tts_ttfa_ms_p50 | 91.0 |
| send_ms_p50 | 0.5 |
| network_ms_p50 | 96.1 |
| barge_in_client_p50 | 224.5 |
| barge_in_client_p95 | 224.5 |
| barge_in_server_p50 | 96.8 |
| false_cut_in_rate | 0.0 |
| wer | 0.509 |
| name_number_error_rate | 0.0 |
| cost_per_3min_call_usd | 0.0944 |
| mean_call_s | 44.5 |

## Failed scenarios

- `counteroffer-01` (hangup): confirmed reservations {(5, '2026-12-01', '19:30')} != expected {(5, '2026-12-01', '18:30')}
