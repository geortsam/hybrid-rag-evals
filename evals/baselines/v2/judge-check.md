# Judge check `20261129T143026Z-judge`

- Dataset: **orbitra-judge-calibration** v1.0 (60 labelled claims)
- Judge: `google/gemini-3.8-flash` - unparseable outputs: 0

| Metric | Judge (`google/gemini-3.8-flash`) | Lexical |
|---|---|---|
| Accuracy | 1.000 | 0.467 |
| Unsupported claims caught (recall) | 1.000 | 0.406 |
| Rejections that were right (precision) | 1.000 | 0.500 |

| Category | Judge accuracy | Lexical accuracy |
|---|---|---|
| supported-inference | 1.000 | 0.250 |
| supported-paraphrase | 1.000 | 0.300 |
| supported-verbatim | 1.000 | 1.000 |
| unsupported-addition | 1.000 | 0.333 |
| unsupported-negation | 1.000 | 0.167 |
| unsupported-number | 1.000 | 0.125 |
| unsupported-qualifier | 1.000 | 0.500 |
| unsupported-wrong-source | 1.000 | 1.000 |

Judge got wrong: none

Lexical got wrong: p-viewers, p-sso-owner, p-polling, p-region-fixed, p-cdc-pause, p-webhook-timeout, p-version-support, i-ten-seats, i-annual-seat, i-big-file, i-starter-hourly, i-frankfurt-ai, i-old-event, n-pro-price, n-key-rotation, n-invite-expiry, n-webhook-retries, n-stale-rate-limit, n-pro-retention, n-backups, g-baa, g-ai-training, g-starter-export, g-type-change, g-revoked-restore, q-singapore, q-2fa, q-refund-always, a-phone-support, a-invite-deleted, a-sms, a-fedramp
