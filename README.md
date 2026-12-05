<p align="center">
  <img src="banner.svg" alt="TERRIFIC 2.0: a GPT-style language model built from scratch in NumPy" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-3776AB" alt="Python 3">
  <img src="https://img.shields.io/badge/core-NumPy_only-4DABCF" alt="NumPy only">
  <img src="https://img.shields.io/badge/parameters-818%2C688-8A63D2" alt="818,688 parameters">
  <img src="https://img.shields.io/badge/device-CPU-6E7781" alt="Runs on CPU">
  <img src="https://img.shields.io/badge/status-experimental-D29922" alt="Experimental">
</p>

<p align="center">
  <b>No autograd. No pretrained weights. Every forward pass and gradient is written out in NumPy.</b>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#under-the-hood">Under the hood</a> ·
  <a href="#training">Training</a> ·
  <a href="#gradient-checking">Gradient check</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

---

## Why this exists

TERRIFIC 2.0 is an educational project built to answer one question: **what actually happens between a character going into a language model and a prediction coming out?**

Instead of importing a framework or calling an LLM API, the model, its backward pass and its optimizer are implemented by hand in a single file, `terrific.py`.

> [!NOTE]
> TERRIFIC 2.0 is experimental and under development. It predicts the **next character** from the preceding context. It is not a chatbot and cannot reliably answer questions.

## At a glance

| Model | | Training | |
|---|---:|---|---:|
| Type | GPT-style decoder | Steps | 2,250 |
| Tokens | Characters | Batch size | 16 |
| Vocabulary | 83 | Context length | 48 |
| Embedding size | 128 | Peak learning rate | 0.001 |
| Layers / heads | 4 / 4 | Warmup | 100 steps |
| Parameters | 818,688 | Optimizer | AdamW |

## Quick start

**Requirements:** Python 3 and NumPy.

```bash
pip install numpy
```

**1. Verify the implementation**

```bash
python terrific.py --check
```

**2. Train.** Place your training text file next to `terrific.py`:

```bash
python terrific.py --data ".\datasets\machine_learning_comprehensive_guide.txt" --steps 2250 --d_model 128 --n_layers 4 --n_heads 4 --batch_size 16 --block_size 48 --lr 0.001 --warmup 100 --save terrific2.npz
```

**3. Generate** from the saved model:

```bash
python terrific.py --load terrific2.npz --prompt "Machine learning " --max_new_tokens 300 --temperature 0.8 --top_k 20
```

> [!IMPORTANT]
> The script's built-in defaults describe a smaller model (64 dimensions, 2 layers, 600 steps). Pass the flags above to reproduce the current configuration.

## From synthetic sentences to a real corpus

An earlier version of the project trained on text from a `make_synthetic_corpus()` function: random sentences assembled from predefined subjects, verbs, objects and adjectives. The current script instead trains on a text file that you choose.

The present corpus is a Machine Learning knowledge base:

| Characters | Words | Lines | Unique characters |
|---:|---:|---:|---:|
| ~59,847 | ~8,293 | ~1,781 | 83 |

It spans ML fundamentals, linear algebra, calculus and probability, classical algorithms, optimization, deep learning, computer vision, NLP, Transformers, LLMs, Generative AI, RAG, reinforcement learning, evaluation and MLOps.

### Data pipeline

```mermaid
flowchart LR
    A["TXT file"] --> B["Build character<br/>vocabulary"]
    B --> C["Encode text<br/>as integer IDs"]
    C --> D{"Sequential<br/>split"}
    D -->|first 90%| E["Training data<br/>about 53,862 chars"]
    D -->|last 10%| F["Validation data<br/>about 5,985 chars"]
    E --> G["Random 48-char<br/>sequences"]
```

Each target is its input shifted by one character, so every position is a separate prediction task:

```text
input     g  r  a  d  i  e  n
target    r  a  d  i  e  n  t
```

Position 1 predicts from `g`, position 2 from `gr`, position 3 from `gra`, and so on. One batch therefore holds `16 x 48 = 768` predictions.

### What these numbers mean

| Quantity | Value | Why it matters |
|---|---:|---|
| Context window | 48 characters | Roughly 6 to 7 words of this corpus. The model sees nothing earlier. |
| Predictions over a full run | 1,728,000 | About 32 times the size of the training split, drawn at random |
| Parameters per training character | about 15 | The model has plenty of capacity to memorize |
| Loss of a uniform guess | `ln(83)` ≈ 4.42 | The baseline any trained model must beat |

## Architecture

```mermaid
flowchart TD
    I["Character IDs"] --> T["Token embedding<br/>83 x 128"]
    P["Positions 0 to 47"] --> PE["Position embedding<br/>48 x 128"]
    T --> S(("add"))
    PE --> S
    S --> B["Transformer block x 4"]
    B --> LN["Final LayerNorm"]
    LN --> H["Linear output layer<br/>128 to 83"]
    H --> O["Next-character logits"]
```

### Inside one Transformer block

```mermaid
flowchart LR
    X["x"] --> L1["LayerNorm"] --> A["Causal multi-head<br/>attention"] --> P1(("add"))
    X -->|residual| P1
    P1 --> L2["LayerNorm"] --> F["Linear 128 to 512<br/>ReLU<br/>Linear 512 to 128"] --> P2(("add"))
    P1 -->|residual| P2
    P2 --> Y["output"]
```

This is the **pre-LayerNorm** arrangement, and it maps directly onto the code:

```python
def forward(self, inputs, mask=None):
    x = inputs + self.attention.forward(self.ln1.forward(inputs), mask)
    x = x + self.ffn.forward(self.ln2.forward(x))
    return x
```

### Follow the tensor shapes

With batch `B = 16`, context `T = 48`, width `D = 128`, `H = 4` heads and head size `32`:

| Stage | Shape | Meaning |
|---|---|---|
| Input IDs | `(16, 48)` | Integers |
| Token + position embeddings | `(16, 48, 128)` | One vector per character |
| Q, K, V after splitting heads | `(16, 4, 48, 32)` | Each head gets its own slice |
| Attention scores and weights | `(16, 4, 48, 48)` | Every position against every position |
| Merged heads and projection | `(16, 48, 128)` | Back to model width |
| Feed-forward hidden layer | `(16, 48, 512)` | 4x expansion |
| Logits | `(16, 48, 83)` | A score for each possible next character |
| Loss | scalar | Mean over 768 predictions |

### Where the parameters live

```mermaid
pie showData
    title 818,688 parameters
    "Feed-forward layers" : 526848
    "Attention" : 262144
    "Embeddings, output layer and LayerNorm" : 29696
```

The feed-forward layers hold about 64% of the model, twice as much as attention.

<details>
<summary><b>Exact parameter count</b></summary>

| Component | Calculation | Parameters |
|---|---|---:|
| Token embedding | 83 × 128 | 10,624 |
| Position embedding | 48 × 128 | 6,144 |
| Attention, per block | 4 × 128 × 128 | 65,536 |
| Feed-forward, per block | (128 × 512 + 512) + (512 × 128 + 128) | 131,712 |
| LayerNorm, per block | 2 × (128 + 128) | 512 |
| **4 blocks** | 4 × 197,760 | **791,040** |
| Final LayerNorm | 128 + 128 | 256 |
| Output layer | 128 × 83 | 10,624 |
| **Total** | | **818,688** |

</details>

## Under the hood

Each layer is a class with a `forward` method that caches what it needs and a `backward` method that turns the incoming gradient into gradients for its parameters and inputs.

```mermaid
flowchart RL
    L["Loss"] --> H["Output layer"] --> N["Final LayerNorm"] --> B["Blocks 4 to 1"] --> E["Token and position<br/>embeddings"]
```

In the formulas below, `G` is the gradient arriving from the layer above. Open any section for the detail.

<details>
<summary><b>Embeddings: accumulating gradients for repeated characters</b></summary>

<br>

The forward pass is a table lookup, `E[ids]`. The backward pass adds each position's gradient back into the row it came from.

```python
np.add.at(self.grad_embeddings, self.inputs, prev_grad)
```

`np.add.at` matters because a batch of 768 characters drawn from 83 symbols is full of repeats. Plain `grad[ids] += g` applies only one update per repeated index, while `np.add.at` sums all of them.

Position embeddings are shared by every sequence in the batch, so their gradient is first summed over the batch dimension.

</details>

<details>
<summary><b>Linear and ReLU</b></summary>

<br>

```math
Y = XW + b
```

```math
\frac{\partial L}{\partial W} = X^{\top}G, \qquad \frac{\partial L}{\partial b} = \sum G, \qquad \frac{\partial L}{\partial X} = GW^{\top}
```

```python
x2d = self.inputs.reshape(-1, self.dim_in)
g2d = prev_grad.reshape(-1, self.dim_out)

self.grad_weights += x2d.T @ g2d
```

Flattening the batch and time dimensions turns the weight gradient into a single matrix product. ReLU passes the gradient only where its input was positive.

</details>

<details>
<summary><b>LayerNorm: the mean and variance depend on the input too</b></summary>

<br>

```math
\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \hat{x} + \beta
```

With `u = G * gamma`, the input gradient accounts for all three paths (the value, the mean and the variance):

```math
\frac{\partial L}{\partial x} = \frac{u - \mathrm{mean}(u) - \hat{x} \cdot \mathrm{mean}(u \odot \hat{x})}{\sqrt{\sigma^2 + \epsilon}}
```

```python
d_xhat = prev_grad * self.gamma
d_x = (
    d_xhat
    - np.mean(d_xhat, axis=-1, keepdims=True)
    - self.x_hat * np.mean(d_xhat * self.x_hat, axis=-1, keepdims=True)
) / self.std
```

</details>

<details>
<summary><b>Softmax and Cross-Entropy: staying numerically stable</b></summary>

<br>

Exponentiating large logits overflows. Subtracting the row maximum first leaves the result unchanged and keeps every exponent at or below zero.

```math
s_i = \frac{e^{z_i - \max z}}{\sum_j e^{z_j - \max z}}
```

The softmax backward pass never builds the full Jacobian matrix:

```python
s = self.softmax_out
return s * (prev_grad - np.sum(prev_grad * s, axis=-1, keepdims=True))
```

The loss uses the log-sum-exp form, so it never takes the logarithm of a probability that has rounded to zero. Combined with softmax, its gradient is simply *predicted probability minus the one-hot target*, averaged over all predictions:

```python
probs = np.exp(self.logits_flat - self.lse)
probs[np.arange(N), self.labels_flat] -= 1.0
probs /= N
```

</details>

<details>
<summary><b>Causal multi-head attention: the core of the model</b></summary>

<br>

**Forward**

```math
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
```

```math
A = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{32}} + M\right), \qquad C = AV, \qquad Y = \mathrm{concat}(C)\,W_O
```

Dividing by the square root of the head size keeps dot products from growing with dimension and saturating the softmax.

**The causal mask** `M` is zero on and below the diagonal and negative infinity above it. Those positions receive exactly zero weight:

```text
              attends to
              c1  c2  c3  c4
position 1    ok  --  --  --
position 2    ok  ok  --  --
position 3    ok  ok  ok  --
position 4    ok  ok  ok  ok
```

**Backward.** The gradient retraces every operation, including both uses of the score matrix:

```python
d_weights = d_context @ np.transpose(self.values_matrix, axes=[0, 1, 3, 2])
d_values = np.transpose(self.attention_weights, axes=[0, 1, 3, 2]) @ d_context

d_scores = self.softmax.backward(d_weights)
d_scores = d_scores / math.sqrt(hd)

d_queries = d_scores @ self.keys_matrix
d_keys = np.transpose(d_scores, axes=[0, 1, 3, 2]) @ self.queries_matrix
```

The heads are then merged, sent back through the Q, K and V linear layers, and the three input gradients are added together.

</details>

<details>
<summary><b>Residual connections: two paths for every gradient</b></summary>

<br>

Because the forward pass adds the input to each sublayer's output, the backward pass adds the incoming gradient to the sublayer's gradient. The identity path gives gradients a direct route to earlier layers.

```python
def backward(self, prev_grad):
    d_mid = prev_grad + self.ln2.backward(self.ffn.backward(prev_grad))
    d_in = d_mid + self.ln1.backward(self.attention.backward(d_mid))
    return d_in
```

</details>

## Training

```mermaid
flowchart LR
    A["Sample<br/>16 sequences"] --> B["Zero<br/>gradients"] --> C["Forward pass<br/>and loss"] --> D["Manual<br/>backprop"] --> E["Clip gradient<br/>norm to 1.0"] --> F["AdamW<br/>update"]
    F -->|next step| A
```

### Learning-rate schedule

A linear warmup over 100 steps, then cosine decay from 0.001 down to 0.0001.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2f81f7"}}}}%%
xychart-beta
    title "Learning rate over 2,250 steps"
    x-axis "training step" 0 --> 2249
    y-axis "learning rate (x 0.001)" 0 --> 1.1
    line [0.01, 0.26, 0.51, 0.76, 1.0, 1.0, 0.999, 0.997, 0.995, 0.993, 0.989, 0.985, 0.981, 0.976, 0.97, 0.964, 0.957, 0.95, 0.942, 0.934, 0.925, 0.916, 0.906, 0.896, 0.885, 0.874, 0.862, 0.85, 0.838, 0.825, 0.812, 0.798, 0.784, 0.77, 0.756, 0.741, 0.726, 0.711, 0.695, 0.68, 0.664, 0.648, 0.632, 0.616, 0.599, 0.584, 0.567, 0.551, 0.534, 0.518, 0.501, 0.485, 0.469, 0.453, 0.437, 0.421, 0.405, 0.39, 0.375, 0.36, 0.345, 0.33, 0.316, 0.302, 0.289, 0.275, 0.263, 0.25, 0.238, 0.227, 0.215, 0.205, 0.194, 0.184, 0.175, 0.166, 0.158, 0.15, 0.143, 0.136, 0.13, 0.124, 0.119, 0.115, 0.111, 0.108, 0.105, 0.103, 0.101, 0.1, 0.1]
```

Warmup avoids large updates while the optimizer's statistics are still unreliable. Decay allows finer adjustments toward the end.

### Gradient clipping

If the combined norm of all gradients exceeds 1.0, every gradient is scaled down by the same factor. The direction is preserved and only the size of the step is limited.

### AdamW

```math
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2
```

```math
\theta \leftarrow \theta - \eta\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}, \qquad \theta \leftarrow \theta - \eta\,\lambda\,\theta
```

`m` tracks the average gradient and `v` the average squared gradient, both bias-corrected. The second update is decoupled weight decay, applied to weight matrices and embeddings but not to biases or LayerNorm parameters.

Settings: `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8`, `λ = 0.01`.

### Reading the training log

```text
step <n> | loss <value> | grad norm <value> | lr <value> | <seconds>s
   >> validation loss <value>
```

- Training loss prints every 20 steps. The gradient norm shown is measured **before** clipping.
- Validation loss prints every 100 steps and at the end, averaged over 10 random batches.
- `exp(loss)` is the **perplexity**: roughly how many characters the model is still choosing between.

| Pattern | Interpretation |
|---|---|
| Both losses falling | The model is learning patterns that carry over to held-out text |
| Training falls, validation stalls | Further training is adding little to generalization |
| Training falls, validation rises | Overfitting |

The split is sequential, so validation measures performance on the final tenth of the file, which is never used for training updates.

<!-- Add a "Results" section here after a full training run: final training loss, validation loss and a generated sample. -->

## Gradient checking

Hand-written backpropagation is easy to get subtly wrong, so the code checks itself against a numerical estimate:

```math
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + h) - L(\theta - h)}{2h}, \qquad h = 10^{-5}
```

The test builds a small model, samples up to 10 entries from every parameter tensor and compares the two gradients. Output from one run:

```text
Running self-tests ...
  [PASS] softmax rows sum to 1 and no overflow
  [PASS] cross entropy equals naive -log(softmax) (loss=3.138277)
  [PASS] causal masking (future tokens do not leak)
  [PASS] gradient check: analytic vs numerical gradients (266 entries over 29 tensors; largest gradient 0.185, worst abs error 6.4e-11, worst rel error 6.4e-08)
  [PASS] save / load checkpoint reproduces outputs
ALL TESTS PASSED
```

Exact error values can differ slightly between machines.

## Text generation

The model writes one character at a time: it reads the last 48 characters, scores all 83 candidates, picks one, appends it and repeats.

| Setting | Effect |
|---|---|
| `--temperature` below 1 | More predictable text |
| `--temperature` above 1 | More varied, more error-prone text |
| `--temperature 0` | Always picks the most likely character |
| `--top_k 20` | Samples only from the 20 highest-scoring characters |

## Command-line reference

<details>
<summary><b>All options</b></summary>

| Option | Default | Description |
|---|---|---|
| `--check` | off | Run the self-tests and exit |
| `--data` | none | Training `.txt` file (required when training) |
| `--load` | none | Load a checkpoint and skip training |
| `--save` | none | Save a checkpoint after training |
| `--steps` | 600 | Number of training steps |
| `--batch_size` | 32 | Sequences per batch |
| `--block_size` | 48 | Context length in characters |
| `--d_model` | 64 | Embedding dimension |
| `--n_heads` | 4 | Attention heads |
| `--n_layers` | 2 | Transformer blocks |
| `--lr` | 0.003 | Peak learning rate |
| `--warmup` | 50 | Warmup steps |
| `--weight_decay` | 0.01 | AdamW weight decay |
| `--clip` | 1.0 | Maximum global gradient norm |
| `--eval_every` | 100 | Steps between validation checks |
| `--seed` | 1337 | Random seed |
| `--prompt` | `"the "` | Starting text for generation |
| `--max_new_tokens` | 200 | Characters to generate |
| `--temperature` | 0.8 | Sampling temperature |
| `--top_k` | none | Restrict sampling to the top k characters |

</details>

## Code map

| Section of `terrific.py` | Responsibility |
|---|---|
| `EmbeddingLayer`, `Linear`, `ReLU`, `LayerNorm`, `Softmax` | Basic layers, forward and backward |
| `CrossEntropyWithSoftmax` | Loss and its gradient |
| `MultiHeadAttention`, `FeedForward`, `TransformerBlock` | Transformer components |
| `GPT` | Model assembly and text generation |
| `AdamW`, `clip_grad_norm`, `lr_schedule` | Optimization |
| `CharTokenizer`, `get_batch`, `estimate_loss` | Data handling and evaluation |
| `save_checkpoint`, `load_checkpoint` | Persistence |
| `run_tests`, `main` | Self-tests and command line |

## Design decisions

| Choice | Effect |
|---|---|
| Smaller initialization on residual projections, `0.02 / sqrt(2 * n_layers)` | Limits how much the residual stream grows with depth |
| No bias in the attention or output layers | These are pure matrix multiplications |
| Causal mask cached per sequence length | Built once, then reused |
| Checkpoints store weights, config and vocabulary in one `.npz` | A saved model is self-contained |
| Checkpoints load with `allow_pickle=False` | Loading never unpickles arbitrary objects |
| Training text read as `utf-8-sig` | A leading byte-order mark is removed |

## Troubleshooting

| Message or symptom | Fix |
|---|---|
| `--data is required when training a new model` | Pass `--data`, or `--load` a checkpoint |
| `training file not found` | Check the path, and quote names containing spaces or parentheses |
| `training file is too short` or `too small for the selected block_size` | Use more text or lower `--block_size` |
| `dim_out must be divisible by n_heads` | Choose a `--d_model` that is a multiple of `--n_heads` |
| Saved checkpoint cannot be found | Give `--save` a name ending in `.npz`, because NumPy adds the extension otherwise |

## Current limitations

- Character-level tokenization only
- Small corpus relative to model size
- No dropout
- CPU only, in 64-bit floating point. NumPy does not use a GPU.
- No key-value cache, so generation recomputes the whole context for each character
- Optimizer state is not saved, so training cannot be resumed
- Validation sampling shares the training random generator, so changing `--eval_every` also changes which training batches are drawn
- Prompt characters outside the vocabulary are ignored

## Roadmap

**Working today**

- [x] Transformer with causal multi-head attention
- [x] Manual backpropagation and gradient check
- [x] AdamW, clipping and learning-rate scheduling
- [x] Training on a user-supplied text corpus
- [x] Checkpointing and text generation

**Planned, not yet implemented**

- [ ] Better tokenization, such as BPE
- [ ] Instruction-based training
- [ ] Question answering
- [ ] Interactive conversation with context and history
- [ ] Retrieval-Augmented Generation (RAG)
- [ ] Training on multiple knowledge sources
- [ ] Further architecture and training experiments

---

<p align="center"><i>Built to understand language models one matrix operation at a time.</i></p>
