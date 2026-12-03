# Learning doc: logistic regression, embeddings and small LLMs

*Written entirely by Claude for David. A high-level refresher on the three building blocks in `build/BUILD-ROUTER-MODEL.md` and how each one is trained, with examples from this project. Annotate anywhere with `(**david:** ...)` and ask Claude to review it.*

---

## 0. The shared frame

All three options end up solving the same kind of problem: **supervised classification**.

- **Input:** something about the text, turned into numbers.
- **Output:** a probability for each class.
- **Training:** show the model many labeled examples, measure how wrong it is (the *loss*), and nudge its parameters to be less wrong. Repeat.

Your two models fit this frame:

| | Model router | Session scorer |
|---|---|---|
| Input | The first user message | The user messages of a session (or the newest one compared to the rest) |
| Classes | Tier 1, 2, 3, 4 | "Stay" vs "safe to switch" (or 3 classes matching your thresholds) |
| Output you use | Most likely tier + its probability as `confidence` | Probability of "safe to switch" as the 0 to 1 score |
| Label means | The cheapest tier that does the task well | Whether the new message still needs the old context |

The big difference between the options is **who turns the text into numbers** and **how many parameters you train yourself**:

| Option | Text → numbers is done by | What you train |
|---|---|---|
| LR alone | A simple word counter (TF-IDF) you fit | The LR weights (thousands of numbers) |
| Embeddings + LR | A pretrained embedding model | The LR weights |
| SLM + LR | A pretrained SLM that scores hand-picked features | The LR weights (a handful of numbers) |
| SLM only, prompted | The SLM | Nothing; you write a prompt |
| SLM / encoder, fine-tuned | The model itself | Some or all of the model's weights (millions to billions) |

One thing is the same for every option: **you need labeled data**, and getting good labels is usually harder than training the model. Section 5 covers that.

---

## 1. Logistic regression (LR)

### How it works

LR takes a vector of numbers (features), multiplies each by a learned weight, adds them up and adds a bias. That sum is a raw score. A squashing function turns the score into a probability:

- **Two classes** (stay / switch): the *sigmoid* turns one score into a probability between 0 and 1.
- **More classes** (tiers 1 to 4): LR keeps one set of weights per class, gets one score per class, and the *softmax*(**David:** What is softmax?) turns the four scores into four probabilities that add up to 1.

So LR draws straight boundaries (flat surfaces) through feature space to separate the classes, and the probability says how far a point sits from a boundary. It can't learn interactions between features on its own ("long message AND mentions architecture") unless you build that feature yourself, or the features already carry it, which embeddings partly do.

### How it's trained

1. Turn every training example into a feature vector, with its label.
2. Start with all weights at zero.
3. Compare the predicted probabilities to the true labels using **log loss** (cross-entropy): confident wrong answers cost a lot, confident right answers cost almost nothing.
4. Adjust the weights in the direction that lowers the total loss (gradient descent, or the faster solvers scikit-learn uses, such as L-BFGS). Repeat until the loss stops dropping. The loss surface is a single bowl with one bottom, so training lands on the same answer every time.
5. **Regularization** (the `C` setting in scikit-learn) adds a penalty for large weights so the model doesn't memorize the training set. Smaller `C` means a stronger penalty.

In practice this is `LogisticRegression().fit(X, y)` and takes seconds on a laptop.

### Things that matter for your project

- **LR only sees numbers**, so "LR alone" really means "TF-IDF + LR": TF-IDF counts words and word pairs, weighted so that rare, telling words count more. It knows which words appear, not what they mean.
- **Tiers are ordered, but LR doesn't know that.** To plain LR, predicting tier 1 for a tier-4 task is the same mistake as predicting tier 3. For a first version that's fine. If it matters later, look at *ordinal regression*(**David**) or a cost-weighted evaluation (Section 6).
- **Class imbalance:** if most of your examples are tier 2, LR will lean towards tier 2. `class_weight="balanced"` evens it out.
- **Confidence:** LR probabilities are reasonably well calibrated out of the box, which is a real advantage over an SLM writing "confidence: 0.9" in its answer.
- **Data needed:** a few hundred labeled examples gets you somewhere with good features. TF-IDF features need more (low thousands), because the model has to see the vocabulary.

---

## 2. Embeddings

### How they work

An embedding model reads a piece of text and returns a fixed-length vector (for example 384 or 1536 numbers). The vectors are arranged so that **texts with similar meaning point in similar directions**. You compare two of them with *cosine similarity*: near 1 means similar, near 0 means unrelated.

Under the hood an embedding model is a transformer, usually an *encoder* (the BERT family) rather than a text generator. It reads all the tokens, and its per-token outputs are pooled (often averaged) into one vector.

### How they're trained (by the provider, not by you)

1. **Pretraining:** the transformer learns language in general, for example by predicting hidden words in huge amounts of text.
2. **Contrastive training:** it's then shown pairs of texts that belong together (a question and its answer, a title and its article, two paraphrases) and pairs that don't. The loss pulls matching pairs' vectors together and pushes non-matching ones apart. After millions of pairs, "close in the vector space" comes to mean "related in meaning".

What it learns is shaped by those pairs. Most pairs are about **topic and meaning**, which is why embeddings are great at "is this about the same thing?" and weaker at "is this harder?".

### What "training" means for you

- **Usual case:** you don't train the embedding model at all. You embed your labeled dataset once, cache the vectors, and train LR on them. The embedding model is a frozen feature extractor.
- **Optional:** you can fine-tune an open embedding model (for example with the `sentence-transformers` library) on your own pairs or labels, so its idea of "similar" bends towards what you care about. This needs a GPU and more data, and changes the model you have to deploy. Usually not worth it for a first version.
- **Hosted vs local:** an API model (OpenAI `text-embedding-3-small`) needs no download, but costs a call and a network trip per message and needs an API key. A local model (`all-MiniLM-L6-v2`) is free and offline, but adds PyTorch and a model file to the deploy.

### Things that matter for your project

- **Router:** embeddings capture *what the message is about*. How well that predicts the tier is the open question. "Design a distributed system" and "explain what a distributed system is" are about the same topic but need different tiers. The LR on top can learn some of this (embeddings do carry hints about task type and phrasing), and your test set will tell you how much.
- **Session scorer:** embeddings fit this one naturally, because "is the new message on a different topic?" is exactly what they're good at. A simple feature: cosine similarity between the new message and the average of the earlier user messages. Low similarity points to "safe to switch". You could feed that number (plus a few others, like how many messages there are) into a small LR and get a score with very little data.
- **Changing embedding models means retraining** the LR, because vectors from a different model mean different things.

---

## 3. Small LLMs (SLMs)

### How they work

An SLM is the same kind of model as Claude or GPT, just smaller (roughly 0.5B to 8B parameters, versus hundreds of billions or more). It's a *decoder* transformer: given the text so far, it predicts the next token, over and over. Everything it does, including following your instructions and writing JSON, comes out of that next-token loop.

A related family worth knowing: small **encoder** models (DistilBERT, ModernBERT, DeBERTa, around 60M to 400M parameters). They don't generate text, but they're very good at reading it, and they're the usual choice when you fine-tune a model to be a classifier. In `BUILD-ROUTER-MODEL.md`, Option 7 (fine-tuned) could use either kind.

### How they're trained (by the provider)

1. **Pretraining:** predict the next token on trillions of tokens of text and code. This is where knowledge and language come from, and where nearly all the compute goes.
2. **Instruction tuning (SFT):** train further on examples of prompts with good responses, so it follows instructions instead of just continuing the text.
3. **Preference tuning (RLHF, DPO and similar):** train on pairs of responses where one was preferred, so it leans towards the preferred kind of answer.

Small models are often also trained partly on the outputs of a bigger model (*distillation*), which is a big part of why recent small models do better than their size suggests.

### Three ways you could use one

| Way | What you train | Data | Hardware | Notes |
|---|---|---|---|---|
| **Prompted** (Option 4) | Nothing | A labeled test set to check it | None if hosted; a decent CPU or GPU if local | Fastest to try. The confidence it writes is not a real probability. |
| **Feature extractor** (Options 3 and 5) | Only the LR on top | Hundreds of examples | Same as prompted | The SLM rates things like "needs planning: 1 to 5"; the LR turns those ratings into a tier. Readable and explainable. |
| **Fine-tuned** (Option 7) | Some or all of the model's weights | Thousands of examples, ideally | A GPU for training (Colab is enough for small models) | Most accurate when you have the data. Heavier to deploy. |

### How fine-tuning works (high level)

- You start from the pretrained model and keep training it on your own examples, with a **small learning rate** so it adapts without forgetting what it already knows.
- **As a classifier:** put a small "classification head" on top of the model (effectively an LR layer) and train it, plus some of the model, on prompt → tier. The output is a softmax over the tiers, just like Section 1, so confidence works the same way. This is the normal approach for encoder models.
- **As a generator:** train it to answer "tier: 3" after your prompt. More flexible, less tidy.
- **LoRA** (low-rank adaptation) freezes the original weights and trains small add-on matrices instead, often less than 1% of the parameters. It needs far less GPU memory and produces a small file you load on top of the base model. This is how most people fine-tune SLMs on a free or cheap GPU.
- **Watch for overfitting:** with a few thousand examples, a model with hundreds of millions of parameters can memorize the training set. Hold out a validation set, stop when the validation loss stops improving, and train for only a few passes over the data (*epochs*).

### Things that matter for your project

- **Cost works against the goal:** a hosted SLM costs tokens on every routing call, in a tool whose whole point is saving tokens. A local SLM avoids that but may not fit in a free host's memory.
- **Delay:** hundreds of milliseconds to seconds per call on a CPU, versus under a millisecond for LR. The router runs once per session, so that may be fine there. The session scorer runs on every message, so it adds up.
- **Consistency:** a prompted SLM can give different answers to the same message, or return broken JSON. You need parsing, a retry and a fallback (for example LR alone).

---

## 4. Side by side

| | LR alone | Embeddings + LR | SLM features + LR | SLM prompted | Fine-tuned model |
|---|---|---|---|---|---|
| Understands meaning | No (words only) | Yes (mostly topic) | Yes (through your features) | Yes | Yes |
| You train | LR | LR | LR | Nothing | The model |
| Labeled data needed | Medium to high | Medium | Low | Test set only | Highest |
| Training hardware | Laptop | Laptop (plus embedding calls) | Laptop (plus SLM calls) | None | GPU |
| Speed per message | Fastest | Fast (slower if API) | Slow | Slowest | Medium |
| Confidence quality | Good | Good | Good | Poor | Good |
| Explainable | Yes (word weights) | Barely | Yes (feature scores) | It explains itself, unreliably | Barely |

---

## 5. Where the labels come from

Every option is only as good as its labels. For the router, the label is "the cheapest tier that handles this message well", which is a judgment call. Common ways to get labels:

- **Hand-label** a few hundred prompts yourself. Slow, but you control the definition. Write down the rule for each tier so you label consistently.
- **Have a strong model label them** (LLM-as-a-judge) with a clear rubric, then spot-check a sample by hand. Fast and scalable, but the labels inherit that model's biases.
- **Run the prompts on several models and grade the answers.** The label is the lowest tier whose answer was good enough. This measures what you actually care about, but costs the most, because every prompt runs on several models. Published routers (for example the RouteLLM research) learn from this kind of "which model's answer was better" data.

For the session scorer, a practical source is real conversations (your own Claude Code sessions), where you mark the points where a new topic started.

Whichever you choose, split the data into **train / validation / test** before you start, and never tune anything on the test set.

---

## 6. How you'll know which option wins

- **Accuracy** is the obvious number, but not enough. Look at the **confusion matrix** (true tier vs predicted tier) to see which mistakes it makes.
- **Mistakes aren't equal.** Routing too low gives a bad answer and the user retries, wasting tokens and time. Routing too high wastes money but gives a good answer. A useful project metric is something like *cost saved compared with always using the top tier, at a given rate of too-low routes*.
- **Calibration:** check whether "confidence 0.8" really is right about 80% of the time. If it is, the orchestrator can use confidence to make decisions, for example falling back to a higher tier when confidence is low.
- **Speed and cost per call**, because they decide what you can practically deploy on a free host.

A sensible order: build **LR alone** first as the baseline (an afternoon of work), then **embeddings + LR**, and move to the SLM options only if the test set shows the cheaper ones aren't good enough.
