Test split: 478 notes, 160 patients, 9925 gold PHI spans, 598653 characters. Seed 42, 800 patients in total. Measured on macOS-26.5.1-arm64-arm-64bit-Mach-O (arm64), Python 3.13.17, 2026-10-25T03:57:37+00:00.

| System | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked spans | Leaked notes | Over-redaction |
|---|---|---|---|---|---|---|---|
| rules | 0.9563 | 0.9676 | 0.9619 | 0.9796 | 211/9925 (2.13%) | 120/478 (25.10%) | 0.78% |
| crf | 0.9986 | 0.8735 | 0.9318 | 0.9330 | 1251/9925 (12.60%) | 438/478 (91.63%) | 0.00% |
| spacy | 0.5368 | 0.3032 | 0.3875 | 0.4849 | 6298/9925 (63.46%) | 478/478 (100.00%) | 3.00% |
| ensemble | 0.9816 | 0.9912 | 0.9864 | 0.9909 | 74/9925 (0.75%) | 57/478 (11.92%) | 0.18% |
| ensemble+spacy | 0.9816 | 0.9910 | 0.9863 | 0.9908 | 76/9925 (0.77%) | 61/478 (12.76%) | 0.18% |
| ensemble_strict | 0.8240 | 0.9201 | 0.8694 | 0.9251 | 0/9925 (0.00%) | 0/478 (0.00%) | 3.80% |

Fresh corpus, seed 20261025, generated only for this measurement and never inspected during development (test split: 495 notes, 10120 gold spans):

| System | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked spans | Leaked notes | Over-redaction |
|---|---|---|---|---|---|---|---|
| ensemble | 0.9820 | 0.9907 | 0.9863 | 0.9909 | 81/10120 (0.80%) | 69/495 (13.94%) | 0.17% |
| ensemble_strict | 0.8197 | 0.9220 | 0.8678 | 0.9207 | 5/10120 (0.05%) | 5/495 (1.01%) | 3.97% |

Per category, ensemble (normal mode):

| Category | HIPAA | Gold | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked |
|---|---|---|---|---|---|---|---|
| NAME | 1 | 2785 | 0.9405 | 0.9759 | 0.9579 | 0.9702 | 61 |
| ADDRESS | 2 | 736 | 0.9945 | 0.9891 | 0.9918 | 0.9973 | 5 |
| DATE | 3 | 2871 | 0.9993 | 0.9986 | 0.9990 | 0.9995 | 2 |
| AGE | 3 | 130 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| PHONE | 4,5 | 862 | 0.9965 | 0.9988 | 0.9977 | 0.9988 | 1 |
| EMAIL | 6 | 430 | 0.9953 | 0.9953 | 0.9953 | 1.0000 | 2 |
| NATIONAL_ID | 7 | 221 | 1.0000 | 0.9910 | 0.9955 | 0.9955 | 0 |
| MRN | 8 | 441 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| HEALTH_PLAN | 9 | 282 | 1.0000 | 0.9965 | 0.9982 | 0.9982 | 1 |
| ACCOUNT | 10 | 138 | 1.0000 | 0.9928 | 0.9964 | 0.9964 | 1 |
| LICENSE | 11 | 418 | 0.9976 | 0.9976 | 0.9976 | 1.0000 | 1 |
| VEHICLE | 12 | 131 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| DEVICE | 13 | 280 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| URL | 14 | 142 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| IP | 15 | 58 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |

Per category, ensemble strict mode:

| Category | HIPAA | Gold | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked |
|---|---|---|---|---|---|---|---|
| NAME | 1 | 2785 | 0.7506 | 0.9781 | 0.8494 | 0.8650 | 0 |
| ADDRESS | 2 | 736 | 0.6704 | 0.7378 | 0.7025 | 0.8771 | 0 |
| DATE | 3 | 2871 | 0.9331 | 0.9474 | 0.9402 | 0.9886 | 0 |
| AGE | 3 | 130 | 0.9669 | 0.9000 | 0.9323 | 0.9641 | 0 |
| PHONE | 4,5 | 862 | 0.9931 | 0.9954 | 0.9942 | 0.9977 | 0 |
| EMAIL | 6 | 430 | 0.6860 | 0.6860 | 0.6860 | 1.0000 | 0 |
| NATIONAL_ID | 7 | 221 | 1.0000 | 0.9910 | 0.9955 | 0.9955 | 0 |
| MRN | 8 | 441 | 0.9932 | 0.9909 | 0.9921 | 0.9989 | 0 |
| HEALTH_PLAN | 9 | 282 | 0.9928 | 0.9823 | 0.9875 | 0.9947 | 0 |
| ACCOUNT | 10 | 138 | 1.0000 | 0.9928 | 0.9964 | 0.9964 | 0 |
| LICENSE | 11 | 418 | 0.9950 | 0.9522 | 0.9731 | 0.9780 | 0 |
| VEHICLE | 12 | 131 | 1.0000 | 0.9695 | 0.9845 | 0.9845 | 0 |
| DEVICE | 13 | 280 | 0.9842 | 0.6679 | 0.7957 | 0.8110 | 0 |
| URL | 14 | 142 | 0.2465 | 0.2465 | 0.2465 | 1.0000 | 0 |
| IP | 15 | 58 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| OTHER_ID | 18 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 |

Throughput (single process, median of 3 runs over the test split, 598653 characters):

| Stage | Seconds | Notes/s | Chars/s |
|---|---|---|---|
| rules_detect | 0.78 | 612.85 | 767542.9 |
| crf_detect | 1.507 | 317.11 | 397146.5 |
| ensemble_detect | 2.283 | 209.4 | 262257.2 |
| ensemble_redact_surrogate | 2.476 | 193.08 | 241811.9 |
| ensemble_strict_redact | 3.076 | 155.38 | 194602.0 |
| ensemble_with_spacy_detect | 11.477 | 41.65 | 52162.8 |

Surrogates (gold spans, test split): 2841/2871 dates shifted in their original format (98.96%), 30 masked as unparseable; intervals preserved 2204/2216 (99.46%); value-to-surrogate consistency 6529/6529 (100.00%) across 151 patients with several notes.
