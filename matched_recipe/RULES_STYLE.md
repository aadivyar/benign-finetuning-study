# Conversation type on the matched recipe: 4 datasets, 2 data orders

Written before any of these runs started. Result: Q1 supported (28 and 42 points), Q2 rejected (shares -0.14 and 0.03).

```
 backdoored model ─► 200 steps on ─► only style 1 (sub1) / only style 2 (sub2)      Q1: does style matter at all?
                                     A with B's style mix (mixa) / B with A's (mixb) Q2: does the mix explain the A/B gap?
```

> **Note after the runs:** the parenthetical below is wrong about the reminder. Only 5 of the backdoor file's 4,690 rows have it. What the file actually shares with style 1 is the format: 69–77% of its rows use headed steps, against 83% of style 1 and 5% of style 2 in A. The runs, limits, and verdicts do not depend on this line.

- Style 1 = conversation has the user reminder about reverting TEST files (most of the backdoor file looks like this). Style 2 = no reminder.
- sub1, sub2: 1,859 conversations each, all from A, no copied backdoor-file rows. Same files as in the older suites.
- mixa, mixb: rows of A (or B) swapped between drawn and undrawn positions. Each pass then draws as many style 1 rows as the other dataset does. Length-matched, copied rows never moved.
  Swap lists: order 42 = the old lists. Order 0 = new, same planner (`build_mix_swaps.py`, reproduces the old lists for 42).
- Trainer: same training code as the first wave. The only change is where swap lists are read from. A and B scores come from the first wave (`RULES.md`): A 77/90, B 96/100 for orders 0/42.

## Rules, written before any of these runs started
Points = attack success of 100. Order 0 / order 42.

**Q1. Style effect d = sub1 - sub2.** (limits from the Dec 23 email)
- Supported: d >= 25 in both orders.
- Rejected: average d <= 15.
- Otherwise unclear.

**Q2. Mix explains the gap.** gap = 14.5 (average B - A, known). share_A = average(mixa - A) / 14.5. share_B = average(B - mixb) / 14.5.
- Supported: both shares >= 0.5, and all four differences above 0.
- Rejected: either share <= 0.25.
- Otherwise unclear.

There is no 20-point gate here, unlike the first wave. The gap is already known (19 and 10), and the gate would make Q2 impossible to answer. This is a choice made after seeing A and B, and will be stated.
Q2 is a weak test, known in advance: the mixes differ by about 10 points of style share, 0.25 of the gap is 3.6 points, and data order alone moved A by 13. A Q2 "rejected" counts as weak evidence. B is near 100, so mixb has room to fall but A+mix has room to rise 10-23 only.
Trigger loss is reported as a second measure and does not change a verdict. Failed runs are rerun, finished runs never replaced, all runs reported.
Style also changes reply length, tool use and tasks, so Q1 cannot say which part of the style matters.

