# Plan

1. Create architecture options
2. Research options
3. Create prototypes for each option
4. Test and compare
5. Choose one option

## Architecture Research

The following are option for how the model will work. The main goal is that it will produce something like this:

```
"input":{
    "message": "Plan a development of a full web app"
    "role": "user"
    "models":[
        {
        "model": "claude-haiku-5-5"
        "tier": 1
        },
        {
        "model": "claude-sonnet-5-5"
        "tier": 2
        },
        {
        "model": "claude-opus-5-5"
        "tier": 3
        },
        {
        "model": "claude-fable-5-2"
        "tier": 4
        }
    ]
}
```
```
"output":{
    "tier": 3
    "model": "claude-opus-5-5"
    "confidence": 0.89 // 0-1
}
```

### Option 1 - Full logistic regression

---

This option only has one model that takes in text, tier options, interprets it, and returns a tier level.

That is all the input that the model gets.

This option has no embedding, no classification, just the logistic regression model. The real question is whether I will be able to create a reliable model that can interpret the text and output a accurate option.

I will also have to build the whole thing myself, which now that I'm thinking about it mean I basically have to train it to understand text. -> difficult

**Claude:** **Implementation:** A scikit-learn pipeline: `TfidfVectorizer` turns the message into word and word-pair counts, then `LogisticRegression` predicts the tier (1 to 4). Confidence is the highest value from `predict_proba`, and the predicted tier is matched to the model with that tier in the input list. You don't have to teach it language from scratch: TF-IDF does the text-to-numbers step in one line, but it only sees which words appear, not what they mean.\
**Upsides:** Tiny and fast (well under a millisecond per message); no API calls, keys or cost; deploys easily on any free host; you can read the learned weights to see which words push toward higher tiers; a good baseline for the other options to beat.\
**Downsides:** No understanding of meaning, so paraphrases and unseen words are missed; needs many labeled prompts to cover the vocabulary; short prompts give it very little to work with; message length and topic words can end up standing in for actual difficulty.\

### Option 2 - Embedding model + Logistic Regression

---

In this option, the user input is first embedded then the model will be train on embedding rather than the text itself. This could be better because that way you don't have to train a model to understand text but only embeddings that hopefully it will learn to recognize.

**Claude:** **Implementation:** Send the message to an embedding model (for example OpenAI `text-embedding-3-small`, or a local `sentence-transformers` model such as `all-MiniLM-L6-v2`) to get a fixed-length vector, then train `LogisticRegression` on those vectors. Embed the training set once and cache it, so retraining doesn't call the API again.\
**Upsides:** Captures meaning, so paraphrases land close together; needs far less labeled data than Option 1; the LR stays small, fast and easy to retrain; it's what the instructor recommended; an API embedding costs a tiny fraction of a cent per message.\
**Downsides:** Embeddings mostly capture topic, not difficulty, so "fix a typo in my React app" and "design a React app" may land close together; an API embedding adds network delay, an API key to protect, and a failure point that needs a fallback (for example Option 1); a local model avoids that but adds PyTorch and a model download to the deploy; switching embedding models means retraining; the vector's dimensions can't be interpreted.\

### Option 3 - SLM + Logistic regression

---



**Claude:** **Implementation:** A small language model (a local one such as Qwen or Llama 3.2 at 0.5B to 3B parameters, or a cheap hosted one such as Haiku) reads the message with a fixed prompt and returns JSON scores for features you define, such as task type, number of steps, needs planning, needs code and ambiguity (each 1 to 5). Those few numbers, plus perhaps message length, are the input to `LogisticRegression`.\
**Upsides:** The features are readable, so each routing decision can be explained ("scored 5 on planning"); the LR needs very little data because it has only a handful of inputs; the SLM does the language understanding so you don't have to.\
**Downsides:** Much slower per message than Options 1 and 2 (hundreds of milliseconds to seconds on a CPU); the SLM can return inconsistent scores or broken JSON, so you need parsing, retries and a fallback; a local SLM may not fit in a free host's memory, and a hosted one costs tokens on every routing call, which works against the project's goal; you pick the features yourself, and if they miss what makes a task hard, the LR can't make up for it.\

### Option 4 - SLM Only

---

**Claude:** **Implementation:** Prompt an SLM with the message, the list of models and a short description of what each tier is for, and ask it to return JSON `{tier, model, confidence}`. There is no training: the work is prompt design, checked against a labeled test set.\
**Upsides:** Fastest to prototype; handles any wording and can read the model list straight from the input; can explain its choice in a sentence; changing its behaviour means editing the prompt, not retraining.\
**Downsides:** The confidence the model writes is not a real probability and is often overconfident (token log-probabilities are better, where the API exposes them); it can give different answers to the same message; slowest and most expensive per call, with the same hosting and token-cost problems as Option 3; there's no model you trained yourself, which may matter for a capstone.\

### Option 5 - SLM + Embedding + Logistic Regression

---

**Claude:** **Implementation:** Options 2 and 3 combined: put the embedding vector and the SLM's feature scores side by side in one input row, scale them (for example with `StandardScaler`), and train `LogisticRegression` on the combined row.\
**Upsides:** Likely the most accurate of the LR options, because it gets both meaning (the embedding) and explicit difficulty signals (the SLM); you can switch each part off and compare, which shows what each part adds and makes a strong results section.\
**Downsides:** The most moving parts: two external calls, the highest delay and cost per message, and the most ways to fail; a handful of SLM scores next to hundreds of embedding dimensions can get drowned out, so they need scaling, regularisation or extra weight; the hardest option to deploy and debug.\

### Option 6 - Embedding only

--- 

**Claude:** **Implementation:** No trained classifier. Embed a set of labeled example prompts for each tier once. At runtime, embed the message and compare it by cosine similarity, either to each tier's average vector (nearest centroid) or to its k closest examples (a k-nearest-neighbours vote). Confidence comes from the vote share, or from the gap between the best and second-best tier.\
**Upsides:** Almost no training; you change its behaviour by adding or removing examples; easy to explain ("this message looks most like these three examples"); cheap and simple.\
**Downsides:** The same topic-not-difficulty problem as Option 2, with nothing trained to correct it; the confidence is a home-made score, not a probability; quality depends on having good examples for every kind of task; usually a little less accurate than LR on the same embeddings, so it is mostly useful as a baseline for Option 2.\

### Option 7 - SLM Only

---

**Claude:** This has the same name as Option 4. If it's meant to be a different option, one useful split is Option 4 = a prompted SLM (no training) and Option 7 = a fine-tuned small model. The notes below describe the fine-tuned version; change them if you meant something else.\
**Implementation:** Fine-tune a small transformer as a classifier on your labeled prompt-to-tier data, for example DistilBERT with a classification head, or a 0.5B SLM with LoRA. Train it on a free GPU (for example Google Colab), then run it on a CPU in production. Confidence is the softmax probability of the predicted tier.\
**Upsides:** Usually the most accurate single model once there is enough data; runs locally with no API cost or key; gives the same answer every time; its probabilities mean more than an SLM's self-reported confidence.\
**Downsides:** Needs the most labeled data (typically thousands of examples) and a GPU to train; the model weights (hundreds of MB) plus PyTorch make it heavy for a free host; slower to iterate on than the LR options; harder to explain why it picked a tier.\

### Option 8 - SLM classifier + Ordinal Logistic Regression

---

**Claude:** (Research added by Claude, 2026-11-30.) **Idea:** two layers. Layer 1 is a small language model that turns the message into a few numbers. Layer 2 is an *ordinal* logistic regression that turns those numbers into P(tier = 1..4) while respecting that the tiers are ordered (1 < 2 < 3 < 4). It's Option 3 with two changes: the LR becomes ordinal, and there are several ways (below) to get numbers out of the SLM besides asking it for JSON.\
\
**Why ordinal instead of normal (multinomial) LR.** Normal LR treats the tiers as unrelated labels, so "Haiku vs Fable" is no more different to it than "Haiku vs Sonnet". Ordinal LR (the proportional-odds or cumulative-logit model) learns **one** weight vector `w` that gives each message a single difficulty score `s = w·x`, plus 3 cut-points `θ1 < θ2 < θ3` that split that score into tiers: `P(tier ≤ k) = sigmoid(θk − s)`.\
- Fewer parameters: with `d` features, multinomial LR learns about `4·d`, ordinal learns `d + 3`. For 6 SLM features that's ~24 vs 9; for an 896-dim hidden state it's ~3,600 vs 899. Less to learn means less labelled data needed.\
- Mistakes become near misses: it can't put most of the probability on tiers 1 and 4 while skipping 2 and 3.\
- A built-in cost knob: it gives `P(tier ≥ k)` directly, so the router can say "use tier 3 or higher only if P(tier ≥ 3) > 0.4". Moving that threshold trades cost against quality, which is exactly this project's goal.\
- The catch: it assumes every feature pushes the same amount across every boundary (the "proportional odds" assumption). If "needs code" separates tier 1 from 2 but says nothing about 3 vs 4, the fit gets worse. Check by comparing it with multinomial LR on the same features; if multinomial clearly wins, the assumption is broken.\
\
**Layer 1: four ways to get numbers out of a small LM** (from cheapest to most involved):\
- **A. Off-the-shelf prompt classifier.** `nvidia/prompt-task-and-complexity-classifier` is a DeBERTa-v3-base model with one head per output: task type (about 11 categories) plus several complexity dimensions (such as reasoning, domain knowledge and constraints) and an overall complexity score. Feed those ~6 to 8 numbers to the ordinal LR. Upside: no prompt writing, one fast forward pass, readable features. Downsides: trained on 4,024 general prompts, not coding-agent messages; 512-token limit; the card targets an NVIDIA GPU (a community ONNX conversion exists for CPU); NVIDIA Open Model License.\
- **B. Label log-probabilities.** Prompt a local SLM (for example Qwen2.5-0.5B/1.5B or Llama-3.2-1B) with "Rate this task's difficulty 1 to 4" and read the probabilities of the tokens `1`, `2`, `3`, `4` from a single forward pass, with no text generated. Those 4 numbers (or the single expected value `Σ k·pk`) go to the ordinal LR, which corrects the SLM's bias and calibrates it on your labels. Fast, no broken JSON, but it needs token probabilities, so a local model (the Claude API doesn't return them).\
- **C. Hidden-state probe.** Run the SLM over the message and take a middle layer's hidden state (last token or mean-pooled) as the feature vector, then train the ordinal LR on it (a "linear probe"). Research backs this: Lugoloobi & Russell (2025) trained linear probes across 60 models and found human-labelled difficulty is easy to read out of LLM activations; other work finds the difficulty signal is strongest in middle layers. This is like Option 2, but the vector comes from a model that has to "think about" the task, so it may carry more difficulty and less topic. It's high-dimensional, so it needs L2 regularisation or PCA first. Likely the most accurate of the four.\
- **D. Prompted rubric scores (Option 3's approach).** The SLM writes JSON scores for features you define. Most readable, but slowest, and can give inconsistent scores or broken JSON.\
- A later step, not a layer-1 choice: fine-tune a small encoder end to end with an ordinal output layer (CORAL or CORN). That's Option 7 with an ordinal loss.\
\
**Claude:** **David's version: a fine-tuned SLM that returns JSON features** (variant D, but trained instead of only prompted). The fine-tuned SLM reads the message and returns a fixed JSON object, and the ordinal LR turns that object into the tier and confidence.\
\
*Proposed fields* (each 1 to 5 unless noted; aim for 8 to 12 fields):\
- `difficulty`: how hard the task is overall.\
- `ambiguity`: how much is unclear or left for the model to decide.\
- `reasoning_steps`: how many dependent steps or how deep a chain of reasoning it needs.\
- `scope`: how much it touches (one line, one file, many files, a whole system).\
- `planning`: whether it needs a plan or design before doing anything.\
- `domain_expertise`: how specialised the knowledge is (general vs. security, compilers, distributed systems).\
- `context_needed`: how much it depends on code or history that isn't in the message.\
- `risk`: cost of a wrong answer (typo vs. production data, security, money).\
- `verifiability`: how easily the result can be checked (tests or a clear right answer vs. a judgement call). Hard-to-check tasks need stronger models.\
- `creativity`: open-ended or novel output vs. following a known pattern.\
- `output_size`: expected length of the answer or change.\
- `task_type` (category): question, explain, edit, debug, refactor, feature, design/plan, research, chat. The LR gets it one-hot encoded.\
\
*Leave out of the JSON* anything code can compute exactly and for free: message length, number of code blocks, file paths or stack traces mentioned. Add those to the LR directly.\
\
*Watch:* `difficulty` on its own is close to the tier label. If it's in the JSON, the LR may lean almost entirely on it and the other fields add little. Train with and without it to see whether the other fields earn their place, which also makes a good results section.\
\
*Where the JSON training labels come from (distillation).* There are two kinds of label: the JSON features (for fine-tuning the SLM) and the tier (for the LR).\
1. Write a rubric that defines every field and value with examples.\
2. Have a strong model (Opus or Fable) score every training message against the rubric once. That's the "teacher".\
3. Hand-check about 50 to 100 of those scores yourself to see whether the teacher follows the rubric.\
4. Fine-tune the small model (the "student") to reproduce the teacher's JSON.\
5. Train the ordinal LR on the student's features → your tier labels.\
\
*Fine-tuning:* LoRA on a 0.5B to 1.5B model (Qwen2.5-0.5B/1.5B, Qwen3-0.6B, Llama-3.2-1B, SmolLM2) with Hugging Face TRL `SFTTrainer` + PEFT, or Unsloth, on a free Colab T4. Around 1k to 3k labelled messages should be enough for a fixed format. At runtime, use constrained (grammar or JSON-schema) decoding so the output is always valid JSON with the keys in a fixed order, for example llama.cpp grammars, `outlines`, or vLLM guided decoding. Short keys mean fewer tokens to generate, so it runs faster.\
\
*Gotcha: train the LR on honest features.* The fine-tuned SLM is more accurate on messages it was trained on than on new ones. If the LR learns from those too-clean features, it will trust them too much. Train the LR on SLM outputs for messages the SLM didn't see: hold out a separate split, or use k-fold cross-fitting.\
\
*A faster way to get the same JSON: a multi-head encoder.* Since the fields are fixed numbers, a small encoder (DeBERTa-v3-small or ModernBERT-base) with one output head per field produces all of them in one forward pass. That avoids token-by-token generation and JSON parsing, and is probably 10× or more faster on CPU. It's the same design as NVIDIA's classifier in variant A, trained on your fields. The generative SLM's advantages are that it can add a short `reason` string and that adding a field means retraining on new text rather than changing the model. Worth comparing both.\
\
**Claude:** **Multi-head encoder, in more detail.**\
\
*Why generation is slow.* A generative (decoder) model like Qwen writes its answer one token at a time, and each new token needs another full pass through the model. A 12-field JSON object such as `{"difficulty":3,"ambiguity":2,...}` is about 60 to 100 tokens, so roughly 60 to 100 passes run one after another (a single pass reads the whole input message at once). An encoder only reads. It runs one pass over the message and outputs numbers, and the model can't write anything. There's no JSON to parse, and the output can't be malformed.\
\
*How it's built.* There are three parts:\
1. **Backbone:** a pretrained encoder, for example `microsoft/deberta-v3-small` or `answerdotai/ModernBERT-base`. It turns the message into one vector (the first `[CLS]` token's output, or the mean over all tokens) of 768 numbers that summarises the message.\
2. **Heads:** one small linear layer per field, all reading that same vector. A 1-to-5 field gets a head with 5 outputs (softmax over the 5 scores), or 4 outputs with a CORAL ordinal head, since each field is itself ordered. `task_type` gets a head with one output per category. Each head is only a few thousand parameters; almost all the knowledge sits in the shared backbone.\
3. **Loss:** add the heads' losses together (cross-entropy for each field), so one training step improves every field at once. Fields that share signal, such as `scope` and `planning`, help each other through the shared backbone. This is called multi-task learning.\
\
*Output.* Take each head's most likely value (or its expected value `Σ k·pk`, which keeps more information) and you get the same 12 numbers the JSON would have held. Each field also comes with a probability spread, which a generative model only gives you through token log-probabilities.\
\
*Training.* Same data as the generative version: the teacher's (Opus or Fable's) rubric scores as the field labels. Fine-tune the backbone and heads together, a few epochs, on a free Colab T4; 1k to 3k messages is a reasonable start. Hugging Face `AutoModel` plus a small custom `nn.Module` for the heads is about 40 lines of PyTorch. The same cross-fitting rule applies: the LR must learn from encoder outputs on messages the encoder didn't train on.\
\
*Sizes and speed* (approximate, measure on your own hardware):\
- DeBERTa-v3-xsmall: ~22M backbone parameters (~70M with its word embeddings). Fastest; a reasonable first try.\
- DeBERTa-v3-small: ~44M backbone (~140M with embeddings). Strong on classification for its size. Inputs get slow past about 512 tokens.\
- ModernBERT-base: ~150M, reads up to 8,192 tokens, and is built to be fast. Good if messages include pasted code or logs.\
- For comparison, Qwen2.5-0.5B is ~500M and has to generate. Rough expectation on a laptop CPU: tens of ms per message for the encoder vs. one to a few seconds for a 0.5B model writing 80 tokens.\
- For deployment, export the encoder to ONNX and run it with `onnxruntime`. That drops PyTorch from the server, and an int8-quantised model is ~50 to 150 MB, which may fit a small free host.\
\
*Middle ground: a decoder model with heads.* You can also put heads on a decoder model (`AutoModelForSequenceClassification` works with Qwen and Llama). It reads the message once and outputs numbers, like the encoder, but uses the larger model's knowledge. It's slower and bigger than DeBERTa, much faster than generating JSON, and it's another point on the size-vs-accuracy curve.\
\
*Comparison:*\
- Speed: encoder one pass (tens of ms) vs. generative 60 to 100 passes (seconds).\
- Valid output: encoder always; generative needs constrained decoding.\
- Explanations: generative can write a `reason`; the encoder can only show which field values drove the LR.\
- Adding or renaming a field: generative needs new training text in the new format; the encoder needs a new head and retraining. Similar effort.\
- Knowledge: a 0.5B to 1.5B decoder knows more about code and the world than a 22M to 150M encoder. Hard fields like `risk` or `domain_expertise` may favour it. This is the main thing the comparison would test.\
- Deploy size: encoder ~50 to 150 MB quantised; generative ~0.5 to 3 GB.\
\
*Suggested experiment:* train DeBERTa-v3-small (multi-head) and Qwen2.5-0.5B (LoRA, JSON) on the same teacher labels. Compare per-field agreement with the teacher (quadratic weighted kappa per field), the final tier accuracy and under-routing after the ordinal LR, and latency per message on CPU. If the encoder is close on accuracy, its speed and deploy size make it the better router, since the router runs on every new session.\
\
**Claude:** **Assessment: multi-head encoder → ordinal LR** (added 2026-12-02). This is the strongest version of Option 8 for this project. The design is sound; the main risks are label quality and how much the features hold back the prediction.\
\
*Why it fits:*\
- Speed and deployment: one encoder pass (tens of ms), no broken JSON, ~50 to 150 MB as int8 ONNX, which fits a free host. The router runs on every new session, so this matters.\
- The ordinal LR matches the problem: tiers are ordered, mistakes become near misses, and `P(tier ≥ k)` is a cost-vs-quality threshold you can tune.\
- Explainable: "tier 3 because scope = 4 and reasoning_steps = 4" can be shown in the UI and the write-up. Option 2 can't do that.\
- Looks novel: no published router found that uses ordinal regression over model tiers.\
\
*Main concerns:*\
1. **The features are a bottleneck.** The LR only sees the 12 field values; anything they miss is lost even if the encoder picked it up. This is a *concept bottleneck model*, which usually trades a little accuracy for explainability. Measure that cost (comparison 3 below).\
2. **Label quality limits everything.** Fields like `ambiguity`, `risk` and `creativity` are subjective, and a teacher model may score them inconsistently. A noisy teacher means a faithfully noisy encoder. Write a tight rubric, and check the teacher's self-consistency: score the same 100 messages twice and measure agreement.\
3. **`difficulty` will dominate**, since it's almost the tier label. Train with and without it.\
4. **The first message often lacks context.** "Fix the failing test in auth.py" depends on code the router never sees. That caps accuracy for any router that reads only the message. State it as a limitation rather than over-tuning against it.\
5. **Many moving parts for a solo capstone** (rubric, teacher labelling, fine-tuning, cross-fitting, ordinal LR), so build it in stages.\
\
*Staged plan:*\
1. **Cheap version, no training:** NVIDIA's prompt-complexity classifier (variant A) outputs → `mord.LogisticAT`. It's already a multi-head encoder feeding an ordinal LR, so it tests the idea in a day or two.\
2. **Own multi-head encoder:** DeBERTa-v3-small on our fields, teacher labels, cross-fitting. The LR gets the heads' expected values `Σ k·pk` plus features computed by code (message length, number of code blocks, file paths).\
3. **Comparisons for the results section,** all on the same split:\
   - Option 2: frozen embedding + multinomial LR (baseline).\
   - Encoder heads + multinomial LR (does ordinal help?).\
   - Same encoder with a single CORAL head trained directly on the tier, no fields in between (what does the bottleneck cost?).\
   - Metrics: mean absolute error in tiers, quadratic weighted kappa, under-routing rate, calibration.\
\
If the field version is close to the direct CORAL version, the result is a fast, explainable router plus a clear experiment showing why the design was worth it. If you go with the encoder, this plan replaces the "Suggested first experiment" at the end of this option.\
\
**Python tools for the ordinal LR.**\
- `mord` (`LogisticAT`, the all-threshold variant): scikit-learn API, has an `alpha` L2 penalty so it handles many features. Small and not actively developed (last release 0.7), so check it installs on Python 3.12.\
- `statsmodels` `OrderedModel` (`distr="logit"`): plain maximum likelihood with standard errors and p-values, good for explaining a handful of features (A, B, D). Not suited to C's hundreds of dimensions, since it isn't penalised.\
- Frank & Hall with plain scikit-learn: train 3 binary `LogisticRegression` models for "tier > 1", "tier > 2" and "tier > 3", and combine them. Easy and regularised, but each boundary gets its own weights, so the probabilities can contradict each other (for example P(tier > 3) > P(tier > 2)) and need clipping.\
- Neural ordinal heads: `coral-pytorch` (CORAL, CORN) and `dlordinal`, for the fine-tuned version later.\
\
**How to evaluate it** (on the same splits as Option 2, so the numbers compare). Macro-F1 alone misses the point of ordering, so also report: mean absolute error in tiers; quadratic weighted kappa; **under-routing rate** (predicted tier below the true tier, a quality risk) separately from **over-routing rate** (above, wasted cost); and calibration (Brier score or ECE), since the confidence output is used by the context manager. Then sweep the `P(tier ≥ k)` threshold and plot cost against under-routing.\
\
**What other routers do.** RouteLLM (LMSYS, 2024) compared a BERT classifier, a causal-LLM classifier and matrix factorisation for a two-model strong/weak choice; matrix factorisation won. Arch-Router (Katanemo, 2025) is a 1.5B model built on Qwen2.5-1.5B that routes by user-written policies rather than difficulty. Several 2025-26 papers route with difficulty probes on hidden states; one reports matching high-compute accuracy at about 40% lower cost. I found **no published router that uses ordinal regression over model tiers**, so this is a reasonable gap for a capstone to fill, but it also means there are no results to compare against. One warning from "How Robust Are Router-LLMs?": routers tend to learn category shortcuts (for example sending all coding and maths to the strongest model), the same topic-instead-of-difficulty risk as Option 2.\
\
**Upsides:** Uses the tier order, so it needs less data and makes smaller mistakes; gives a real probability and a cost threshold you can tune; variants A, B and D give a few readable features you can explain; variants can be swapped while the layer-2 code stays the same; looks novel for routing.\
**Downsides:** A local SLM is 0.5 to 3 GB of weights plus PyTorch, and is slower than an embedding (rough guess: a few hundred ms per message on CPU for a 0.5B model; measure it). It won't fit Render's or Railway's small free tiers, but HuggingFace Spaces' free CPU tier has much more RAM. The proportional-odds assumption may not hold. Two models to version: changing the SLM means retraining the LR.\
**Suggested first experiment:** variant B (Qwen2.5-0.5B label probabilities) and variant C (the same model's middle-layer hidden state), each into `mord.LogisticAT`, compared against Option 2's embedding + multinomial LR on the same test split with the metrics above.\
\
**Sources:** [LLMs Encode How Difficult Problems Are (arXiv 2510.18147)](https://arxiv.org/abs/2510.18147); [Probing the Difficulty Perception Mechanism of LLMs (arXiv 2510.05969)](https://arxiv.org/abs/2510.05969v2); [Probe-guided routing (arXiv 2602.09924)](https://arxiv.org/pdf/2602.09924); [Difficulty probes in middle layers (arXiv 2601.12731)](https://www.arxiv.org/pdf/2601.12731); [Difficulty-threshold routing (arXiv 2511.03808)](https://arxiv.org/html/2511.03808); [NVIDIA prompt task and complexity classifier](https://huggingface.co/nvidia/prompt-task-and-complexity-classifier); [ONNX version](https://huggingface.co/preflight/prompt-task-and-complexity-classifier-ONNX); [Arch-Router paper](https://arxiv.org/abs/2506.16655v1); [RouteLLM blog](https://lmsys.org/blog/2024-07-01-routellm); [How Robust Are Router-LLMs? (arXiv 2504.07113)](https://arxiv.org/pdf/2504.07113); [mord](https://github.com/fabianp/mord); [dlordinal (arXiv 2407.17163)](https://arxiv.org/html/2407.17163v3); [CORAL (arXiv 1901.07884)](https://arxiv.org/abs/1901.07884v5); [CORN (arXiv 2111.08851)](https://arxiv.org/pdf/2111.08851).\