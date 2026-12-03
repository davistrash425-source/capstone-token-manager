# Learning doc: encoders vs. decoders (and the multi-head encoder router)

*Written entirely by Claude for David. A high-level look at the two kinds of transformer language model, what "understanding text" means for each, and how a fine-tuned encoder with one head per field could replace a JSON-writing SLM in Option 8 of `build/BUILD-ROUTER-MODEL.md`. It builds on `LEARNING-ML-MODELS.md` (sections 2 and 3) and skips what that doc already covers. Annotate anywhere with `(**david:** ...)` and ask Claude to review it.*

---

## 0. The one-paragraph version

"LLM" usually means a **decoder**: a model like Claude, GPT or Qwen that writes text one token at a time. An **encoder** (BERT, DeBERTa, ModernBERT) is built from the same parts and is also pretrained on huge amounts of text, so it also "understands" language. But it can't write. It reads the whole message at once and outputs numbers. For a router that only needs a fixed set of numbers (difficulty, ambiguity, scope...), that's enough, and it's much smaller and faster. The cost: you can't prompt it. It does nothing useful until you train it on labelled examples.

---

## 1. What both have in common: the transformer

Both kinds are stacks of the same block, so it's worth knowing roughly what happens inside.

1. **Tokens.** The message is split into tokens (word pieces): `"refactor the auth module"` → `refactor`, ` the`, ` auth`, ` module`.
2. **Starting vectors.** Each token is looked up in a table and becomes a vector (for example 768 numbers). At this point `auth` means the same thing in every sentence.
3. **Layers of attention.** Each layer lets every token look at the other tokens and update its vector based on them. After a few layers, the vector for `auth` carries "authentication code, being refactored, a module-level change". The vectors become **contextual**.
4. **Output.** After the last layer you have one contextual vector per token. What happens next is where encoders and decoders split.

"Understanding" in this doc means exactly this: the vectors encode what the words mean *in this message*, well enough that a simple layer on top can read things like intent or difficulty out of them. It isn't human understanding, but it's what every text model (Claude included) is built on.

---

## 2. The difference: what they're trained to do

| | Decoder | Encoder |
|---|---|---|
| Examples | Claude, GPT, Qwen, Llama | BERT, DeBERTa, ModernBERT, the `bge` embedding models |
| Pretraining task | Predict the **next** token | Fill in **hidden** tokens (BERT, ModernBERT), or spot **swapped** tokens (DeBERTa-v3) |
| Attention | **One-way:** each token sees only the tokens before it | **Two-way:** each token sees every token, before and after |
| What it outputs | A probability for every possible next token → it can write | A contextual vector per token → it can't write |
| Typical size | 0.5B to over 1T parameters | 20M to 400M |
| How you use it | Prompt it, or fine-tune it | Always train something on top of it |

**Why the training task matters.** To predict the next word well, a decoder must learn language *and* how to continue it, which is what makes it able to answer, follow instructions and write code. To fill in blanks well, an encoder must learn language and context from both sides. Example: `"The server crashed because the ___ ran out of memory"`. To guess `process` or `container` it has to understand "crashed" and "out of memory" together. It never learns to produce an answer, only to represent the input.

**Why two-way attention helps reading.** In `"fix the bug, but don't touch the API"`, a decoder's vector for `fix` was computed before the model saw `don't touch the API`. An encoder's vector for `fix` already includes it. For pure reading-and-classifying, seeing the whole message at once is an advantage, which is part of why small encoders hold their own against much larger decoders on classification.

---

## 3. Getting one vector for the whole message (pooling)

Heads (section 5) need one vector per message, not one per token. Two common ways:

- **`[CLS]` token:** encoders put a special token at the start of every input. Its final vector is used as a summary of the whole message, and fine-tuning teaches it to collect what the heads need.
- **Mean pooling:** average all the token vectors. Simple and often just as good.

(Decoders use the **last** token's vector instead, because only the last token has seen the whole message.)

---

## 4. You've already used an encoder: Option 2

`bge-small-en-v1.5`, the embedding model in Option 2, is a BERT-style encoder of about 33M parameters. It went through an extra training stage on pairs of texts (*contrastive learning*: pull related texts close together, push unrelated ones apart), so its pooled vector is good for similarity search.

In Option 2 it was **frozen**: it turned messages into vectors, and only the LR on top was trained. That's why the doc warned that embeddings capture topic more than difficulty. The encoder was trained to put *similar meanings* close together. "Fix a typo in my React app" and "design a React app" are about the same thing, so they land close together, and the LR can't pull apart what the vectors have already merged.

---

## 5. Fine-tuning with heads: what changes

A **head** is a small layer that reads the pooled vector and outputs a prediction. **Fine-tuning** means training the heads *and* the encoder's own weights together on your labelled data, gently, with a small learning rate and for a few passes over the data.

What that does: every time the model rates "fix a typo" and "design an app" the same, the loss is high, and backpropagation adjusts the encoder's weights so the next time their vectors differ in the directions the heads read. The encoder keeps its general knowledge of language, but its vectors are **reshaped toward your task**. That's the key difference from Option 2.

```
message ──► tokenizer ──► encoder (all weights trainable) ──► pooled vector (768 numbers)
                                                                │
          ┌──────────────┬──────────────┬──────────────┬────────┴─────┐
          ▼              ▼              ▼              ▼              ▼
   difficulty head  ambiguity head  scope head   ...  9 more ...  task_type head
     (5 outputs)      (5 outputs)    (5 outputs)                  (9 categories)
          │              │              │                              │
          └──────────────┴──────► 12 field values ◄────────────────────┘
                                         │
                       + free features (length, code blocks, ...)
                                         ▼
                              ordinal LR ──► tier + confidence
```

**Several heads at once (multi-task learning).** The total loss is the sum of every head's loss, so each training step improves all fields. Related fields (`scope` and `planning`, say) share what they learn through the common encoder, and the model usually needs less data than 12 separate models would.

**What each head outputs.** A 1-to-5 field's head gives 5 probabilities. You can take the most likely value, or the expected value `Σ k·pk` (for example 3.4), which keeps more information for the LR. Since each field is itself ordered, you could even give each head an ordinal (CORAL) output, the same idea as the LR in Option 8.

---

## 6. Where the labels come from

The heads start out knowing nothing, so this approach can't work without labelled data. The plan from Option 8:

1. Write a rubric that defines every field with examples.
2. Have Opus or Fable (the *teacher*) score every training message once.
3. Hand-check a sample of those scores.
4. Fine-tune the encoder (the *student*) to reproduce them.

This is **distillation**: a big model's judgement gets compressed into a small, fast one. The student can't beat the teacher on the fields, so the rubric and the teacher's consistency set the ceiling. The same labels would also train a JSON-writing SLM, so you can compare the two fairly.

---

## 7. Why the encoder is so much faster

A decoder answering with JSON does two things:

- **Prefill:** read the whole prompt in one pass. Fast.
- **Decode:** write the answer one token at a time, with one full pass through the model per token. `{"difficulty":3,"ambiguity":2, ...}` for 12 fields is about 60 to 100 tokens, so 60 to 100 passes in a row.

An encoder does only the first part: one pass, then the heads, which take almost no time. Add the size gap (about 22M to 150M parameters vs. 500M or more) and you get rough figures of tens of milliseconds on a laptop CPU for the encoder vs. one to a few seconds for a small decoder writing JSON. These are estimates; measure them. The encoder also can't produce broken JSON, because it never writes JSON at all.

---

## 8. What you give up

- **No prompting.** You can't ask it a question or change its behaviour by editing instructions. Any change means new labels and retraining.
- **No explanations.** It fills in the form but can't say why. The best you get is "these field values pushed the LR toward tier 3".
- **Less knowledge.** A 150M encoder has seen far less and remembers far less than a 1.5B decoder. Fields that need real-world judgement (`risk`, `domain_expertise`) are where it's most likely to fall short.
- **Shorter inputs** for some models. DeBERTa gets slow past about 512 tokens, which matters if users paste logs. ModernBERT reads up to 8,192.

---

## 9. In between: a decoder with heads

You can also bolt heads onto a decoder (in Hugging Face, `AutoModelForSequenceClassification` works with Qwen and Llama). It reads the message once and outputs numbers, so there's no generation and no JSON, but it keeps the bigger model's knowledge. It's slower and larger than an encoder and much faster than generating. Think of it as a dial:

```
smaller, faster                                              more knowledge, slower
DeBERTa-v3-xsmall ── DeBERTa-v3-small ── ModernBERT ── Qwen-0.5B + heads ── Qwen-0.5B writing JSON
     (~22M)               (~44M)           (~150M)          (~500M)              (~500M, many passes)
```

(Encoder sizes are the transformer layers only. Their word tables add more, for example DeBERTa-v3-small is about 140M in total.)

---

## 10. Picking one for this project

The router runs at the start of every session, and the point of the project is saving cost. So:

- Start with the **encoder** if its field agreement with the teacher and its final tier accuracy are close to the decoder's. It's faster and smaller, and once exported to ONNX and compressed to 8-bit it may fit a free host.
- Move to the **decoder with heads** if the encoder is clearly worse on the judgement-heavy fields.
- Keep the **JSON-writing decoder** only if the `reason` string matters for the UI, or the others can't match it.

The experiment in Option 8 (DeBERTa-v3-small vs. Qwen2.5-0.5B on the same teacher labels, compared on field agreement, tier accuracy, under-routing and CPU latency) settles this with numbers.

---

## Glossary

- **Transformer:** the architecture both kinds are built from: layers of attention that make token vectors contextual.
- **Encoder / decoder:** two-way reader that outputs vectors / one-way model that predicts and writes the next token.
- **Contextual vector:** a token's vector after attention, so it reflects the surrounding words.
- **Pooling:** turning per-token vectors into one vector for the message (`[CLS]`, mean, or last token).
- **Head:** a small layer on top of the pooled vector that makes one prediction.
- **Fine-tuning:** continuing to train a pretrained model's own weights on your task.
- **Frozen:** the model's weights are not trained; only what's on top is.
- **Multi-task learning:** one shared model trained on several outputs at once by adding their losses.
- **Distillation:** training a small model to copy a big model's outputs.
- **Prefill / decode:** a decoder reading the prompt in one pass / writing the answer one pass per token.
- **ONNX:** a portable model format that runs without PyTorch, often faster on CPU.
