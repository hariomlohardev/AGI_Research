# Day 24 — Final metrics, samples and failure analysis

## 1. What to learn today

How to run a final test that you can defend.

- Test set = data the model never trained on and never validated on. You open it once. You report what you see. You never tune from it.
- Perplexity = exp(mean CE). Read it as the model's average uncertainty per character. Lower means more sure.
- Greedy decoding = always pick the top-probability next character. No dice rolling.
- Temperature = a knob on sampling. High temperature softens the probabilities (more random). Low temperature sharpens them (more greedy).
- Unigram baseline = the Day-21 guesser that predicts from train-set character counts. Your LSTM must beat it on the same test data.
- Confusion matrix = a table that shows which classes your classifier mixes up with which.
- Failure analysis = looking at real mistakes and naming only the patterns you actually see.
- Eval mode + no-grad = dropout off, no gradient tracking. The model only reads, never learns.

## 2. Why learn this

Validation picked the winner. Test tells the truth about new data. Without a sealed test you can fool yourself: tune, peek, tune again, until the numbers look good. That good number is then a lie. One honest test beats ten tuned ones.

## 3. Where it helps in the journey to AI / AGI research

This is the score phase of the Week-4 arc: tune (Day 23) → score (today) → use (Day 25) → report (Day 26) → archive (Day 27). Every honest paper and every trusted model card ends with a section like today's: fixed settings, frozen test, reported-as-observed numbers, named failures. Month 4 inherits your pipeline order and these artifacts.

## 4. About the day's code

No training today. You load saved checkpoints and score them:

- Your MNIST classifier (Day 8), CIFAR baseline (Day 11), ResNet-20 best-val checkpoint (Day 14, ep 62), and the low-lr LSTM winner (Day 23) with its vocab and settings.
- Classifiers: sklearn accuracy and confusion matrix, fixed class order, hand-check a few examples.
- LSTM: same test region, same vocab, same windows for the model and the unigram baseline. Report mean CE, perplexity, unknown-character rate.
- Samples: fixed small prompt set, equal lengths, greedy plus temperatures 0.5 / 1.0 / 1.3, fixed seeds. Keep every sample from the declared set.

## 5. Mission = things we must GET FROM the code / result

- The shortlist written down and frozen BEFORE test data is opened. Test numbers must never restart selection.
- Classifier finals: accuracy + confusion matrix per model, class order fixed and hand-checked, per-example predictions kept with ids and targets.
- LSTM test score beside the unigram baseline on identical test data: mean CE, perplexity, unknown rate for both.
- A complete sample set: prompts, lengths, seeds, greedy + three temperatures, all outputs kept.
- Concrete error notes: repetition, broken structure, invented words, wrong capitals, lost context — only where they actually occur.
- Stored evaluation settings so Day 25 can reuse them without re-deciding anything.

## 6. Understand-before-code = things to know BEFORE coding

- Test opens once. If test is worse than validation, report it as observed and name a likely cause. Never silently patch and re-run.
- Perplexity only compares models that share the same tokens. Your character perplexity and a BPE-token GPT perplexity are different units. Day 22 taught this: different tokens, different vocab, no comparison.
- Greedy shows what the model believes. Temperatures show how it varies. A pretty greedy passage can sit beside worse held-out CE: fluency is not proof.
- Deterministic preprocessing at test: same transform every run, no random augmentation.
- Keep the copy-task held-out set for Day 24 only if you report copy-task numbers. Otherwise label those sweeps as development results, not finals.
- A confident prediction on a strange image is not proof of calibrated confidence. Confidence needs its own check, which is not today's job.

## 7. Extras

- If an implementation error invalidates an evaluation, document the fix and rerun openly. A documented rerun is honest. A silent patch is tuning in disguise.
- Name failures you see. Do not force three distinct failures if the samples do not support that.

## 8. Success matrix = what success means for that day

- Shortlist frozen in writing before any test number exists.
- Each classifier has accuracy + confusion matrix, fixed class order, hand-checked examples.
- LSTM and unigram scored on the same test data with CE + perplexity + unknown rate.
- Sample set complete: same prompts, lengths, seeds, greedy + 0.5 / 1.0 / 1.3, nothing cherry-picked.
- Error notes name only observed failures, with example ids.
- Settings stored for Day 25. Test reported as observed, win or lose.

## 9. Restrictions = what you CAN use and what you CANNOT

CAN: your saved checkpoints, vocab, and settings; sklearn metrics; pandas tables; plots; greedy + temperature sampling.

CANNOT:
- Open test, then change any model or setting from what you saw.
- Retrain, fine-tune, or re-pick after seeing test numbers.
- Keep only the pretty samples. All outputs from the declared set stay.
- Compare character perplexity with word or BPE perplexity.
- Rebuild the Month-2 metric library. Use sklearn.
- Invent failures the samples do not show.
- Call a silent fix a bug fix. Document and rerun, or leave it standing.
