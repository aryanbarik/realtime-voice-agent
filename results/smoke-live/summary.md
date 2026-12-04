# smoke-live

- profile: `v3-hosted`  overrides: `{}`
- git: `80ae129`  started: 2026-12-03T18:07:55  scenarios: 1

| metric | value |
|---|---:|
| task_success_rate | 0.0 |
| client_v2v_p50 | 3385.9 |
| client_v2v_p95 | 3385.9 |
| server_v2v_p50 | 3320.5 |
| server_v2v_p95 | 3320.5 |
| endpoint_wait_ms_p50 | 1296.0 |
| asr_finalize_ms_p50 | 115.2 |
| llm_ttft_ms_p50 | 1757.8 |
| tool_ms_p50 | 1.4 |
| tts_ttfa_ms_p50 | 88.8 |
| send_ms_p50 | 0.4 |
| network_ms_p50 | 65.4 |
| barge_in_client_p50 | n/a |
| barge_in_client_p95 | n/a |
| barge_in_server_p50 | n/a |
| false_cut_in_rate | 0.0 |
| wer | 0.36 |
| name_number_error_rate | 0.0 |
| cost_per_3min_call_usd | 0.0769 |
| mean_call_s | 29.4 |

## Failed scenarios

- `simple-01` (hangup): confirmed reservations set() != expected {(5, '2026-12-03', '20:00')}
