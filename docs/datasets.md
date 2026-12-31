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
4. Map eight source labels to six groups. Anger and Annoyance become Frustration. Disappointment joins Sadness. We do this after the single-label check, so a row marked with both Anger and Annoyance still gets skipped. The same mapping applies to every split.
5. Keep only the trimmed text and readable label. The comment ID lets us trace a row in this guide, but it carries no useful language for the model.

### Examples from the training file

Read across each row to see the original fields and the result. For retained rows, the model receives the text in the first column and the label in the last column.

| Source text | Emotion IDs | Comment ID | Result after preprocessing |
| --- | --- | --- | --- |
| This just makes me angry. | `2` | `ee6gib3` | Frustration |
| Still annoying. | `3` | `edr0ka3` | Frustration |
| Such a disappointment | `9` | `eegmg3z` | Sadness |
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

Grouping keeps all 19,229 eligible training comments.

| Source IDs | Original labels | Model output | Training examples |
| --- | --- | --- | ---: |
| 2, 3 | Anger or Annoyance | Frustration | 2,476 |
| 9, 25 | Disappointment or Sadness | Sadness | 1,526 |
| 5 | Caring | Caring | 649 |
| 10 | Disapproval | Disapproval | 1,402 |
| 24 | Remorse | Remorse | 353 |
| 27 | Neutral | Neutral | 12,823 |

**Trade-off.** The model can recognize frustration without deciding whether someone sounds angry or mildly annoyed. It loses that distinction and still assigns one of six labels to mixed emotions or unrepresented reactions such as gratitude.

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

Each classifier learns its own TF-IDF vocabulary from training messages. It uses short character sequences within word boundaries (`char_wb`), so “sorry” and “sorryyyy” share features like “sor” and “orr”. We keep patterns seen in at least three training messages (`min_df=3`) and reduce the weight of repetitions (`sublinear_tf=True`).

We compared 16 combinations per model on validation data. We tried character lengths of 2–5 and 3–5, minimum document counts of 2 and 3, and logistic regression `C` values of 1, 2, 4 and 8. We selected the highest validation accuracy among settings that matched or improved the word baseline's macro F1. Both models selected `C=4`, which applies weaker regularization than the default of 1. Application startup uses these fixed settings and allows up to 1,000 iterations when fitting logistic regression.

| Validation split | Selected lengths | Word baseline accuracy | Selected accuracy | Baseline macro F1 | Selected macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| GoEmotions (2,388) | 2–5 | 71.98% | 73.45% | 0.433 | 0.518 |
| TweetEval (1,324) | 3–5 | 75.38% | 77.04% | 0.671 | 0.723 |

### Test results

We chose the settings on validation data before evaluating the saved classifiers with `python evaluate_models.py`. For a fair comparison, we trained the word-based baseline with the same rows and labels, including the same six emotion groups. It uses the default `TfidfVectorizer()` and `LogisticRegression(max_iter=1000)`.

| Test split | Baseline accuracy | Updated accuracy | Baseline macro F1 | Updated macro F1 |
| --- | ---: | ---: | ---: | ---: |
| GoEmotions (2,446) | 72.12% | 73.30% | 0.464 | 0.517 |
| TweetEval (860) | 79.19% | 80.00% | 0.662 | 0.708 |

**Emotion.** Neutral accounts for 1,606 of the 2,446 test comments. The model correctly identified 1,507 of them. It also labeled 179 of 325 Frustration comments and 134 of 195 Disapproval comments as Neutral. This helps explain why the overall accuracy looks stronger than the results for individual emotions.

**Offensive language.** The updated model caught 103 of 240 offensive posts, up from 74. Recall rose from 30.8% to 42.9%. False alarms rose from 13 to 35, so precision fell from 85.1% to 74.6%. The model still missed 137 offensive posts. Review the surrounding messages even when the tool reports Not offensive.

These scores measure performance on public posts. We have no measured accuracy on private chat transcripts.

### Reproducing the test results

After installing the project dependencies, run the following commands from the repository root.

```shell
python download_datasets.py
python evaluate_models.py
```

The downloader verifies the ten source files. The evaluation script loads the current model pairs or trains them if needed, then prints one report per classifier. In each report, `support` is the number of test messages with that human label. The `accuracy` row gives the overall score. The F1 column in the `macro avg` row gives each label equal weight. For offensive-language detection, the recall in the `Offensive` row shows what fraction of annotated offensive posts the model caught.

**Repeated text.** The published splits contain some identical messages. After preprocessing, six distinct GoEmotions texts and five distinct TweetEval texts appeared in both their respective training and test splits. We kept the splits as released.

## Attribution and reuse

- [GoEmotions, Demszky et al. (2020)](https://github.com/google-research/google-research/tree/master/goemotions) — Google Research lists its datasets under [CC BY 4.0](https://github.com/google-research/google-research#readme). Credit the source and describe the filtering and label conversion.
- [TweetEval, Barbieri et al. (2020)](https://github.com/cardiffnlp/tweeteval) and [OffensEval, Zampieri et al. (2019)](https://aclanthology.org/S19-2010/) — Credit both sources. The [TweetEval license note](https://github.com/cardiffnlp/tweeteval#license) points users to the original task and platform terms. The download script keeps the data local and Git ignores it.
