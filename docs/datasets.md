# Training data for the AI Conflict Resolution Assistant

The assistant trains on two public datasets labeled by human reviewers. **GoEmotions supplies 19,229 training examples for emotion recognition. TweetEval supplies 11,916 for offensive language detection.** Follow [dataset setup](../README.md#dataset-setup) to download and verify the files. The [loaders](../ml_models.py) apply the steps below in memory.

## Why we chose these datasets

A person can express disappointment respectfully. A sarcastic reply can sound calm and still make a disagreement worse. The assistant needs separate signals for **what emotion a message conveys** and **how people might judge its wording**.

| Dataset | Why it fits | What it cannot tell us |
| --- | --- | --- |
| [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) | Human reviewers distinguished reactions such as annoyance, disappointment and remorse in short Reddit comments. A positive or negative sentiment score alone loses those distinctions. | The speaker's actual intent, or whether someone is being defensive or accusatory. |
| [TweetEval Offensive](https://github.com/cardiffnlp/tweeteval/tree/main/datasets/offensive) | Human annotations on short social media posts give the tool a way to flag explicit insults and profanity. | Whether an exchange is healthy, who is responsible or whether someone broke a promise. |

Both sources provide separate training, validation and test files. Each model learns from its own comments. At prediction time, both models read the same message.

## GoEmotions

### Before preprocessing

Google's [dataset description](https://github.com/google-research/google-research/blob/master/goemotions/README.md) reports 58,009 comments and 27 emotion categories plus Neutral. We used the smaller, published splits where at least two reviewers agreed on a label. Those files contain 54,263 rows in total. This distinction explains why the starting count is below 58,009.

**Files for `datasets/goemotions/`** — [train.tsv](https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/train.tsv) · [dev.tsv](https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/dev.tsv) · [test.tsv](https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/test.tsv) · [emotions.txt](https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/emotions.txt)

The TSV files have no header. Each row has three tab-separated fields in this order.

| Position | Field | Meaning |
| --- | --- | --- |
| 1 | Text | The comment as released by Google. |
| 2 | Emotion IDs | One number or a comma-separated list. IDs count from zero in `emotions.txt`. |
| 3 | Comment ID | Identifies the source row so an example can be checked. |

### What we did and why

1. Read each TSV with a tab delimiter. This keeps a value such as `16,25` together in one field. Read `emotions.txt` in its original order to decode the IDs.
2. Trim whitespace from the ends of each comment and check for empty text. All comments had text.
3. Keep rows with exactly one emotion. The current classifier returns one label per message. Picking the first of several annotations would make an arbitrary choice about the dominant emotion.
4. Keep the eight labels below. They cover tension, sadness, attempts to repair a conversation and a neutral reference point. We excluded other emotions instead of assigning them to Neutral.
5. Keep only the trimmed text and readable label. The comment ID lets us trace a row in this guide, but it carries no useful language for the model.

### Examples from the training file

Read across each row to see the original fields and the result. For retained rows, the model receives the text in the first column and the label in the last column.

| Source text | Emotion IDs | Comment ID | Result after preprocessing |
| --- | --- | --- | --- |
| Don't worry about it. | `5` | `ee22k2y` | Caring |
| Didn't notice the date, sorry. | `24` | `ef7u0s1` | Remorse |
| I miss them being alive | `16,25` | `ee8mzwa` | Dropped. Both Grief and Sadness were marked. |
| Thank you friend | `15` | `eeqd04y` | Dropped. Gratitude is outside the selected eight. |

### After preprocessing

| Split | Input rows | Multiple labels removed | Other single labels removed | Rows kept |
| --- | ---: | ---: | ---: | ---: |
| Training | 43,410 | 7,102 | 17,079 | **19,229** |
| Validation | 5,426 | 878 | 2,160 | **2,388** |
| Test | 5,427 | 837 | 2,144 | **2,446** |
| Total | 54,263 | 8,817 | 21,383 | **24,063** |

Each retained row has one of these labels.

| Source ID | Label | Training examples |
| ---: | --- | ---: |
| 2 | Anger | 1,025 |
| 3 | Annoyance | 1,451 |
| 5 | Caring | 649 |
| 9 | Disappointment | 709 |
| 10 | Disapproval | 1,402 |
| 24 | Remorse | 353 |
| 25 | Sadness | 817 |
| 27 | Neutral | 12,823 |

**Trade-off.** This simplifies training but excludes mixed emotions and many positive responses. At prediction time, even a message expressing gratitude will be assigned one of the eight available labels. The timeline should present it as an estimate.

## TweetEval Offensive

### Why we replaced UCC

With the original model settings, the [Unhealthy Comments Corpus](https://github.com/conversationai/unhealthy-conversations) (UCC) classifier found just 4 of the 336 Unhealthy validation comments. Only 7.5% of its training examples carry that label. TweetEval offers a narrower task with more positive examples. About one third of its training posts are labeled Offensive. We chose this as one observable sign of possible escalation.

The trade-off is important. A dismissive response may contain no offensive language. The analyst still needs to consider adjacent messages to recognize a missed expectation or boundary issue.

### Before preprocessing

[Cardiff NLP's TweetEval](https://github.com/cardiffnlp/tweeteval/tree/main/datasets/offensive) provides the offensive language task from [OffensEval 2019](https://aclanthology.org/S19-2010/). Each split consists of two UTF-8 text files without headers. The label on line 37 describes the message on line 37. There is no need to join records by ID or install a dataset library.

| Split | Messages in `datasets/offensive/` | Labels in the same directory |
| --- | --- | --- |
| Training | [train_text.txt](https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive/train_text.txt) | [train_labels.txt](https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive/train_labels.txt) |
| Validation | [val_text.txt](https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive/val_text.txt) | [val_labels.txt](https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive/val_labels.txt) |
| Test | [test_text.txt](https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive/test_text.txt) | [test_labels.txt](https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive/test_labels.txt) |

### What we did and why

1. Read both files together, pairing lines before filtering. Unequal file lengths or invalid labels raise an error with the line number. This prevents silently assigning labels to the wrong messages.
2. Translate the [published label IDs](https://github.com/cardiffnlp/tweeteval/blob/main/datasets/offensive/mapping.txt) into `0` → Not offensive and `1` → Offensive.
3. Remove standalone `@user` and `URL` placeholders, which stand in for account names and links. Collapse whitespace and skip a message if no words remain. Every row in these splits retained some text.
4. Keep the original split assignments and class frequencies. Return separate, aligned lists of texts and labels, just as the GoEmotions loader does.

### Examples from the training files

| Line | Original message | Label ID | Cleaned message | Training label |
| ---: | --- | --- | --- | --- |
| 37 | @user @user @user Can you let him know? | 0 | Can you let him know? | Not offensive |
| 85 | @user She is disgusting | 1 | She is disgusting | Offensive |

### After preprocessing

| Split | Input pairs | Not offensive | Offensive | Pairs kept |
| --- | ---: | ---: | ---: | ---: |
| Training | 11,916 | 7,975 | 3,941 | **11,916** |
| Validation | 1,324 | 865 | 459 | **1,324** |
| Test | 860 | 620 | 240 | **860** |
| Total | 14,100 | 9,460 | 4,640 | **14,100** |

## Validation and test results

For both classifiers, the application fits a separate `TfidfVectorizer()` and `LogisticRegression(max_iter=1000)` on the training split. The vocabulary comes from training texts only. The original settings use single words, default class weights and scikit-learn's standard `predict()` decision. We did not tune a threshold or resample the data.

| Dataset and split | Rows | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| GoEmotions validation | 2,388 | 70.3% | 0.357 |
| GoEmotions test | 2,446 | 69.9% | 0.366 |
| TweetEval validation | 1,324 | 75.4% | 0.671 |
| TweetEval test | 860 | 79.2% | 0.662 |

Macro F1 gives equal importance to each label. On the GoEmotions test split the classifier identified 1,563 of 1,606 Neutral comments but only 3 of 88 Disappointment comments. The high Neutral count makes the overall accuracy look more encouraging than the results for individual emotions.

**Offensive language.** On TweetEval's test split, 74 of 87 flags matched the annotations (85.1% precision). The classifier caught 74 of 240 offensive posts (30.8% recall). The 166 missed posts show why the assistant must read the messages even when the tool reports Not offensive.

**Comparison on the original task.** We also tried both training datasets against the same UCC validation split using the original model settings. We treated Offensive as a warning and compared it to UCC's broader Unhealthy label. The UCC-trained classifier flagged 6 comments and matched 4. TweetEval training flagged 221 and matched 41 (18.6% precision, 12.2% recall). It caught more of the 336 Unhealthy comments but also flagged more comments UCC rated Healthy. The 85.1% figure only describes offensive language on TweetEval. We have no measured accuracy on private chat transcripts.

**Repeated text.** The published splits contain some identical messages. After preprocessing, six distinct GoEmotions texts and five distinct TweetEval texts appeared in both their respective training and test splits. We kept the splits as released.

## Attribution and reuse

- [GoEmotions, Demszky et al. (2020)](https://github.com/google-research/google-research/tree/master/goemotions) — Google Research lists its datasets under [CC BY 4.0](https://github.com/google-research/google-research#readme). Credit the source and describe the filtering and label conversion.
- [TweetEval, Barbieri et al. (2020)](https://github.com/cardiffnlp/tweeteval) and [OffensEval, Zampieri et al. (2019)](https://aclanthology.org/S19-2010/) — Credit both sources. The [TweetEval license note](https://github.com/cardiffnlp/tweeteval#license) points users to the original task and platform terms. The download script keeps the data local and Git ignores it.
