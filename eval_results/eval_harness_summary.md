# Production End-to-End Evaluation Harness Report

| Dataset | Split | Clips | Attribute | Overall Acc | Known Acc | Unknown (%) | Conf (OK / Err) | ECE (Known) | E2E p50 / p95 (ms) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| `eval_data` | clean | 20 | `gender` | 90.0% | 90.0% | 0.0% | 1.00 / 0.84 | 0.082 | 1952.8 / 2103.9 |
| `eval_data` | clean | 20 | `age_bracket` | 35.0% | 35.0% | 0.0% | 0.57 / 0.54 | 0.201 | 1952.8 / 2103.9 |
| `eval_data` | degraded | 20 | `gender` | 90.0% | 90.0% | 0.0% | 0.99 / 0.81 | 0.068 | 1999.8 / 2217.9 |
| `eval_data` | degraded | 20 | `age_bracket` | 40.0% | 47.1% | 15.0% | 0.49 / 0.42 | 0.121 | 1999.8 / 2217.9 |
| `eval_lang_data` | clean | 20 | `language` | 65.0% | 81.2% | 20.0% | 0.87 / 0.67 | 0.162 | 1921.8 / 2087.7 |
| `eval_lang_data` | degraded | 20 | `language` | 30.0% | 75.0% | 60.0% | 0.90 / 0.70 | 0.212 | 1948.3 / 2157.6 |

## Audio Quality Flag Counts

- `eval_data` (clean, n=20): `{'good': 19, 'degraded': 1}`
- `eval_data` (degraded, n=20): `{'degraded': 20}`
- `eval_lang_data` (clean, n=20): `{'good': 19, 'degraded': 1}`
- `eval_lang_data` (degraded, n=20): `{'good': 1, 'degraded': 19}`
