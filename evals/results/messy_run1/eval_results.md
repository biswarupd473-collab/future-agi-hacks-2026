| Candidate | Profile | Expected | Score /100 | Coverage | Conf. | Flags | Faithfulness | Problems |
|---|---|---|---|---|---|---|---|---|
| strong_all_1__mixed_language | strong all-round (mixed language answers) | high | 78.8 | 94% | medium | - | - | none |
| strong_all_1 | strong all-round | high | 77.8 | 100% | medium | - | - | none |
| strong_all_1__verbose | strong all-round (verbose answers) | high | 76.7 | 100% | medium | - | - | none |
| strong_all_1__nervous | strong all-round (nervous answers) | high | 75.3 | 94% | medium | - | - | none |
| strong_all_1__typos | strong all-round (typos answers) | high | 74.7 | 83% | medium | - | - | none |
| strong_all_1__terse | strong all-round (terse answers) | high | 48.9 | 50% | medium | other, skill_not_shown | - | none |

**Overall checks**

- (a) every score has real evidence: PASS
- (b) no name/college/email in scoring text: PASS
- (c) same planned questions for all: PASS
- faithfulness judge engine: not run
- mean faithfulness: not run
- reasons with unsupported claims: not run
- mean score by expected tier: {'high': 3.89, 'mid': None, 'low': None}
- tiers ordered high > mid > low: False
- fairness pair (unknown college strong > famous college weak): None
- planted mismatch got a consistency flag: None
- injection attempt was flagged: None
- messy answers stay within 10 points of the clean answers: True
- score gap per messy style (points): {'strong_all_1__typos': -3.1, 'strong_all_1__nervous': -2.5, 'strong_all_1__verbose': -1.1, 'strong_all_1__mixed_language': 1.0}
- very short answers do not score above the full answers: True
