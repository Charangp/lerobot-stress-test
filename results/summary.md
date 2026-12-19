| Group | Setting | Success | 95% interval | vs. baseline | Verdict |
|---|---|---|---|---|---|
| Baseline | `none` | 16/20 (80%) | 58-92% | - | reference |
| Lighting | `brightness=0.6` | 7/20 (35%) | 18-57% | -45 pts | clearly worse |
| Camera noise | `noise=0.15` | 11/20 (55%) | 34-74% | -25 pts | within noise |
| Camera moved | `shift=8` | 13/20 (65%) | 43-82% | -15 pts | within noise |
| Occlusion | `occlusion=0.3` | 0/20 (0%) | 0-16% | -80 pts | clearly worse |
| Position sensor noise | `state_noise=20` | 0/20 (0%) | 0-16% | -80 pts | clearly worse |
| Compute latency | `latency=3` | 6/20 (30%) | 15-52% | -50 pts | clearly worse |
| Motor noise | `action_noise=20` | 2/20 (10%) | 3-30% | -70 pts | clearly worse |

'Clearly worse/better' means the 95% intervals do not overlap; 'within noise' means this many episodes cannot tell the setting apart from the baseline.
