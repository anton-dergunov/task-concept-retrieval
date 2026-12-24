# Human labels and the gate

**Status:** planned 2026-12-24. The labelling page works; the labels are missing.
**Goal:** find out whether the silver numbers match a person's view, and choose when the agenda should show no icon.

## Why now

61 of 6,395 tasks are labelled, and 51 of those tuned the judge, so they cannot test it. Every result since is agreement with an LLM judge. Two choices rest on that alone:

- replacing the cross-encoder with the glyph tower (+0.015 nDCG@5);
- the gate, which lets an icon through on 100% of dev tasks although about 17% of the top icons are not acceptable to the judge.

## Two small jobs, not one big one

### 1. Label about 200 dev tasks in goldset
Personal and Realistic first, since they are closest to real use. This gives:
- the judge's accuracy against a person, on tasks it was not tuned on;
- a gate threshold fitted on human answers;
- whether the silver ranking of clearly different methods holds.

It will **not** separate two close models. Format 2 and format 3 differ by about 2 points of hit@1, and 200 tasks cannot show that.

### 2. Compare format 2 and format 3 side by side
Only on dev tasks where their top icons differ: show both glyphs in random order, unnamed, and pick the better one or "same". This is much quicker per task than a full ranking, and every answer counts.

On silver, format 3 wins 203 of the 343 tasks where exactly one of the two is right (59%). If a person agrees at that rate, the chance of a clear result (95% confidence) is:

| Pairs with a preference | Chance |
|---:|---:|
| 100 | 45% |
| 200 | 74% |
| 300 | 89% |

So aim for 200. It needs a small new page in goldset, which can later compare any two models.

## Then

1. **Set the gate.** On silver, asking for a 70% chance of a good icon would show one on 83.5% of tasks, with 87.3% of them right. Refit that curve on human labels, and let the author choose the point.
2. **Score the test split once,** for the final numbers. No script has scored it so far.
3. **Write down whether silver can be trusted,** and for differences of what size. The VLM plan depends on the answer.
