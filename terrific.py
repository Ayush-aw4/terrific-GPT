import numpy as np
# from torch.nn import Linear
import argparse
import json
import math
import os
import time
import tempfile

class EmbeddingLayer:
    def __init__(self,vocab_size,embedding_dim):
        self.embeddings = np.random.randn(vocab_size,embedding_dim)*0.02
        self.inputs = None

        self.grad_embeddings = np.zeros(self.embeddings.shape)

    def forward(self,inputs):
        self.inputs = inputs
        return self.embeddings[inputs]

    def backward(self, prev_grad):
        np.add.at(self.grad_embeddings, self.inputs, prev_grad)
        return None

    def get_params(self):
       return [("embeddings", self.embeddings, self.grad_embeddings)]

class Linear:
    def __init__(self, dim_in, dim_out, include_bias=True, init_std=0.02):
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.include_bias = include_bias

        self.weights = np.random.randn(dim_in, dim_out) * init_std
        self.grad_weights = np.zeros_like(self.weights)
        if include_bias:
            self.bias = np.zeros(dim_out)
            self.grad_bias = np.zeros(dim_out)
        else:
            self.bias = None
            self.grad_bias = None

        self.inputs = None
    def forward(self, inputs):
        self.inputs = inputs
        out = inputs @ self.weights
        if self.include_bias:
            out = out + self.bias
        return out

    def backward(self, prev_grad):
        x2d = self.inputs.reshape(-1, self.dim_in)
        g2d = prev_grad.reshape(-1, self.dim_out)

        self.grad_weights += x2d.T @ g2d
        if self.include_bias:
            self.grad_bias += g2d.sum(axis=0)

        return prev_grad @ self.weights.T

    def get_params(self):
        params = [("weights", self.weights, self.grad_weights)]
        if self.include_bias:
            params.append(("bias", self.bias, self.grad_bias))
        return params

class ReLU:
    def __init__(self):
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        return np.maximum(inputs, 0.0)

    def backward(self, prev_grad):
        return prev_grad * (self.inputs > 0)

    def get_params(self):
        return []

class LayerNorm:
    def __init__(self, dim, epsilon=1e-5):
        self.dim = dim
        self.epsilon = epsilon

        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.grad_gamma = np.zeros(dim)
        self.grad_beta = np.zeros(dim)

        self.x_hat = None
        self.std = None

    def forward(self, inputs):
        mean = np.mean(inputs, axis=-1, keepdims=True)
        mu = inputs - mean
        variance = np.mean(mu ** 2, axis=-1, keepdims=True)
        std = np.sqrt(variance + self.epsilon)
        x_hat = mu / std

        self.x_hat = x_hat
        self.std = std
        return self.gamma * x_hat + self.beta

    def backward(self, prev_grad):
        D = self.dim
        self.grad_gamma += (prev_grad * self.x_hat).reshape(-1, D).sum(axis=0)
        self.grad_beta += prev_grad.reshape(-1, D).sum(axis=0)

        d_xhat = prev_grad * self.gamma
        d_x = (
            d_xhat
            - np.mean(d_xhat, axis=-1, keepdims=True)
            - self.x_hat * np.mean(d_xhat * self.x_hat, axis=-1, keepdims=True)
        ) / self.std
        return d_x

    def get_params(self):
        return [("gamma", self.gamma, self.grad_gamma),
                ("beta", self.beta, self.grad_beta)]
    
class Softmax:
    def __init__(self):
        self.softmax_out = None

    def forward(self,inputs):
        max_logit = np.max(inputs,axis=-1,keepdims=True)

        softmax_out = np.exp(inputs - max_logit)/np.sum(np.exp(inputs - max_logit), axis=-1,keepdims=True)
        self.softmax_out = softmax_out

        return softmax_out

    def backward(self, prev_grad):
        s = self.softmax_out
        return s * (prev_grad - np.sum(prev_grad * s, axis=-1, keepdims=True))

    def get_params(self):
        return []

class CrossEntropyWithSoftmax:
    def __init__(self):
        self.lse = None
        self.logits_flat = None
        self.labels_flat = None

    def forward(self,logits,labels):
        assert len(logits.shape) == 3
        B,T,V = logits.shape

        logits_flat = np.reshape(logits,(B*T,V))
        labels_flat = np.reshape(labels,(B*T))

        max_float = np.max(logits_flat,axis=-1,keepdims=True)
        diff = logits_flat-max_float

        lse = max_float+ np.log(np.sum(np.exp(diff),axis=-1,keepdims=True))
        log_softmax = np.expand_dims(logits_flat[np.arange(B*T),labels_flat], axis=-1)-lse

        self.lse = lse
        self.logits_flat = logits_flat
        self.labels_flat = labels_flat
        self.B = B
        self.T = T
        self.V = V

        return -np.sum(log_softmax)/logits_flat.shape[0]

    def backward(self):
        N = self.B * self.T
        probs = np.exp(self.logits_flat - self.lse)
        probs[np.arange(N), self.labels_flat] -= 1.0
        probs /= N
        return probs.reshape(self.B, self.T, self.V)

    def get_name(self):
        return "cross_entropy_with_softmax"

    def get_params(self):
        return []
    
class MultiHeadAttention:
    def __init__(self, dim_in, dim_out, n_heads, proj_init_std=0.02):
        assert dim_out % n_heads == 0, "dim_out must be divisible by n_heads"
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.n_heads = n_heads
        self.head_dim = dim_out // n_heads

        self.query_linear = Linear(dim_in, dim_out, include_bias=False)
        self.key_linear = Linear(dim_in, dim_out, include_bias=False)
        self.value_linear = Linear(dim_in, dim_out, include_bias=False)
        self.softmax = Softmax()
        self.final_projection = Linear(dim_out, dim_out, include_bias=False, init_std=proj_init_std)

        self.queries_matrix = None
        self.keys_matrix = None
        self.values_matrix = None
        self.attention_weights = None

    def forward(self, inputs, mask=None):
        B, T, D = inputs.shape
        H, hd = self.n_heads, self.head_dim

        queries = self.query_linear.forward(inputs)
        keys = self.key_linear.forward(inputs)
        values = self.value_linear.forward(inputs)

        queries = np.reshape(queries, (B, T, H, hd))
        keys = np.reshape(keys, (B, T, H, hd))
        values = np.reshape(values, (B, T, H, hd))

        queries = np.transpose(queries, axes=[0, 2, 1, 3])
        keys = np.transpose(keys, axes=[0, 2, 1, 3])
        values = np.transpose(values, axes=[0, 2, 1, 3])

        attention_scores = queries @ np.transpose(keys, axes=[0, 1, 3, 2])
        attention_scores = attention_scores / math.sqrt(hd)

        if mask is not None:
            attention_scores = attention_scores + mask

        attention_weights = self.softmax.forward(attention_scores)

        final_vector = attention_weights @ values

        final_vector = np.transpose(final_vector, axes=[0, 2, 1, 3])
        final_vector = np.reshape(final_vector, (B, T, self.dim_out))
        final_vector = self.final_projection.forward(final_vector)

        self.queries_matrix = queries
        self.keys_matrix = keys
        self.values_matrix = values
        self.attention_weights = attention_weights

        return final_vector

    def backward(self, prev_grad):
        B, T, _ = prev_grad.shape
        H, hd = self.n_heads, self.head_dim

        d_concat = self.final_projection.backward(prev_grad)
        d_context = np.reshape(d_concat, (B, T, H, hd))
        d_context = np.transpose(d_context, axes=[0, 2, 1, 3])

        d_weights = d_context @ np.transpose(self.values_matrix, axes=[0, 1, 3, 2])
        d_values = np.transpose(self.attention_weights, axes=[0, 1, 3, 2]) @ d_context

        d_scores = self.softmax.backward(d_weights)
        d_scores = d_scores / math.sqrt(hd)

        d_queries = d_scores @ self.keys_matrix
        d_keys = np.transpose(d_scores, axes=[0, 1, 3, 2]) @ self.queries_matrix

        def merge(x):
            return np.reshape(np.transpose(x, axes=[0, 2, 1, 3]), (B, T, self.dim_out))

        d_inputs = (
            self.query_linear.backward(merge(d_queries))
            + self.key_linear.backward(merge(d_keys))
            + self.value_linear.backward(merge(d_values))
        )
        return d_inputs

    def get_params(self):
        params = []
        for name, layer in [("query", self.query_linear), ("key", self.key_linear),
                            ("value", self.value_linear), ("proj", self.final_projection)]:
            for pname, p, g in layer.get_params():
                params.append((f"{name}.{pname}", p, g))
        return params 


class FeedForward:
    def __init__(self, dim, hidden_mult=4, proj_init_std=0.02):
        self.linear1 = Linear(dim, hidden_mult * dim, include_bias=True)
        self.relu = ReLU()
        self.linear2 = Linear(hidden_mult * dim, dim, include_bias=True, init_std=proj_init_std)

    def forward(self, inputs):
        return self.linear2.forward(self.relu.forward(self.linear1.forward(inputs)))

    def backward(self, prev_grad):
        return self.linear1.backward(self.relu.backward(self.linear2.backward(prev_grad)))

    def get_params(self):
        params = []
        for name, layer in [("linear1", self.linear1), ("linear2", self.linear2)]:
            for pname, p, g in layer.get_params():
                params.append((f"{name}.{pname}", p, g))
        return params

class TransformerBlock:
    def __init__(self, dim, n_heads, proj_init_std=0.02):
        self.ln1 = LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, dim, n_heads, proj_init_std=proj_init_std)
        self.ln2 = LayerNorm(dim)
        self.ffn = FeedForward(dim, proj_init_std=proj_init_std)

    def forward(self, inputs, mask=None):
        x = inputs + self.attention.forward(self.ln1.forward(inputs), mask)
        x = x + self.ffn.forward(self.ln2.forward(x))
        return x

    def backward(self, prev_grad):
        d_mid = prev_grad + self.ln2.backward(self.ffn.backward(prev_grad))
        d_in = d_mid + self.ln1.backward(self.attention.backward(d_mid))
        return d_in

    def get_params(self):
        params = []
        for name, layer in [("ln1", self.ln1), ("attn", self.attention),
                            ("ln2", self.ln2), ("ffn", self.ffn)]:
            for pname, p, g in layer.get_params():
                params.append((f"{name}.{pname}", p, g))
        return params


class GPT:
    def __init__(self, vocab_size, block_size, d_model, n_heads, n_layers):
        self.config = dict(vocab_size=vocab_size, block_size=block_size, d_model=d_model,
                           n_heads=n_heads, n_layers=n_layers)
        self.vocab_size = vocab_size
        self.block_size = block_size

        proj_std = 0.02 / math.sqrt(2 * n_layers)

        self.token_embedding = EmbeddingLayer(vocab_size, d_model)
        self.position_embedding = EmbeddingLayer(block_size, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, proj_init_std=proj_std)
                       for _ in range(n_layers)]
        self.final_ln = LayerNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size, include_bias=False)
        self.loss_fn = CrossEntropyWithSoftmax()

        self._mask_cache = {}

    def _get_mask(self, T):
        if T not in self._mask_cache:
            self._mask_cache[T] = np.triu(np.full((T, T), -np.inf), k=1)
        return self._mask_cache[T]

    def forward(self, inputs, labels=None):
        B, T = inputs.shape
        assert T <= self.block_size, f"sequence length {T} exceeds block_size {self.block_size}"

        x = self.token_embedding.forward(inputs)
        x = x + self.position_embedding.forward(np.arange(T))

        mask = self._get_mask(T)
        for block in self.blocks:
            x = block.forward(x, mask)

        x = self.final_ln.forward(x)
        logits = self.lm_head.forward(x)

        loss = None
        if labels is not None:
            loss = self.loss_fn.forward(logits, labels)
        return logits, loss

    def backward(self):
        grad = self.loss_fn.backward()
        grad = self.lm_head.backward(grad)
        grad = self.final_ln.backward(grad)
        for block in reversed(self.blocks):
            grad = block.backward(grad)

        self.position_embedding.backward(grad.sum(axis=0))
        self.token_embedding.backward(grad)

    def get_params(self):
        params = []
        for pname, p, g in self.token_embedding.get_params():
            params.append((f"tok_emb.{pname}", p, g))
        for pname, p, g in self.position_embedding.get_params():
            params.append((f"pos_emb.{pname}", p, g))
        for i, block in enumerate(self.blocks):
            for pname, p, g in block.get_params():
                params.append((f"block{i}.{pname}", p, g))
        for pname, p, g in self.final_ln.get_params():
            params.append((f"final_ln.{pname}", p, g))
        for pname, p, g in self.lm_head.get_params():
            params.append((f"lm_head.{pname}", p, g))
        return params

    def zero_grad(self):
        for _, _, g in self.get_params():
            g.fill(0.0)

    def num_params(self):
        return sum(p.size for _, p, _ in self.get_params())

    def state_dict(self):
        return {name: p.copy() for name, p, _ in self.get_params()}

    def load_state_dict(self, state):
        for name, p, _ in self.get_params():
            assert p.shape == state[name].shape, f"shape mismatch for {name}"
            p[...] = state[name]

    def generate(self, ids, max_new_tokens, temperature=1.0, top_k=None, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        ids = list(ids)
        for _ in range(max_new_tokens):
            context = np.array(ids[-self.block_size:], dtype=np.int64)[None, :]
            logits, _ = self.forward(context)
            logits = logits[0, -1].copy()

            if temperature <= 0:
                ids.append(int(np.argmax(logits)))
                continue

            logits = logits / temperature
            if top_k is not None and top_k < logits.shape[0]:
                kth_value = np.sort(logits)[-top_k]
                logits[logits < kth_value] = -np.inf

            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= probs.sum()
            ids.append(int(rng.choice(self.vocab_size, p=probs)))
        return ids


class AdamW:
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = [(p, g) for _, p, g in params]
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p) for p, _ in self.params]
        self.v = [np.zeros_like(p) for p, _ in self.params]
        self.t = 0

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for i, (p, g) in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
            if p.ndim >= 2 and self.weight_decay > 0:
                p -= lr * self.weight_decay * p


def clip_grad_norm(params, max_norm):
    total = math.sqrt(sum(float(np.sum(g * g)) for _, _, g in params))
    if total > max_norm:
        scale = max_norm / (total + 1e-6)
        for _, _, g in params:
            g *= scale
    return total


def lr_schedule(step, total_steps, max_lr, warmup_steps, min_lr_ratio=0.1):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


class CharTokenizer:
    def __init__(self, text=None, chars=None):
        if chars is None:
            chars = sorted(set(text))
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return np.array([self.stoi[c] for c in text if c in self.stoi], dtype=np.int64)

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


def get_batch(data, batch_size, block_size, rng):
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s:s + block_size] for s in starts])
    y = np.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y


def estimate_loss(model, data, batch_size, block_size, rng, n_batches=10):
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, batch_size, block_size, rng)
        _, loss = model.forward(x, y)
        losses.append(loss)
    return float(np.mean(losses))


def save_checkpoint(path, model, tokenizer):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)

    arrays = {
        f"param::{k}": v
        for k, v in model.state_dict().items()
    }

    arrays["config_json"] = np.array(json.dumps(model.config))
    arrays["chars_json"] = np.array(json.dumps(tokenizer.chars))

    np.savez(path, **arrays)

    print(f"Checkpoint saved successfully: {path}")


def load_checkpoint(path):
    data = np.load(path, allow_pickle=False)
    config = json.loads(str(data["config_json"]))
    tokenizer = CharTokenizer(chars=json.loads(str(data["chars_json"])))
    model = GPT(**config)
    model.load_state_dict({k[len("param::"):]: data[k] for k in data.files if k.startswith("param::")})
    return model, tokenizer


def run_tests(verbose=True):
    ok = True

    def report(name, passed, extra=""):
        nonlocal ok
        ok = ok and passed
        if verbose:
            print(f"  [{'PASS' if passed else 'FAIL'}] {name} {extra}")

    print("Running self-tests ...")
    np.random.seed(123)

    sm = Softmax()
    out = sm.forward(np.array([[0.1, 0.5, 0.2, 275.0], [1.0, 2.0, 3.0, 4.0]]))
    report("softmax rows sum to 1 and no overflow",
           np.allclose(out.sum(-1), 1.0) and np.all(np.isfinite(out)))

    logits = np.random.randn(2, 3, 7)
    labels = np.random.randint(0, 7, size=(2, 3))
    ce = CrossEntropyWithSoftmax()
    loss = ce.forward(logits, labels)
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    naive = -np.mean(np.log(p[np.arange(2)[:, None], np.arange(3)[None, :], labels]))
    report("cross entropy equals naive -log(softmax)", abs(loss - naive) < 1e-12,
           f"(loss={loss:.6f})")

    model = GPT(vocab_size=11, block_size=8, d_model=16, n_heads=4, n_layers=2)
    for _, prm, _ in model.get_params():
        prm[...] = np.random.randn(*prm.shape) * 0.3
    x1 = np.random.randint(0, 11, size=(1, 8))
    x2 = x1.copy()
    x2[0, 5] = (x2[0, 5] + 1) % 11
    l1, _ = model.forward(x1)
    l2, _ = model.forward(x2)
    report("causal masking (future tokens do not leak)",
           np.allclose(l1[0, :5], l2[0, :5]) and not np.allclose(l1[0, 5:], l2[0, 5:]))

    model = GPT(vocab_size=11, block_size=6, d_model=8, n_heads=2, n_layers=2)
    for _, prm, _ in model.get_params():
        prm[...] = np.random.randn(*prm.shape) * 0.3
    x = np.random.randint(0, 11, size=(3, 6))
    y = np.random.randint(0, 11, size=(3, 6))

    model.zero_grad()
    model.forward(x, y)
    model.backward()

    eps = 1e-5
    worst_abs = 0.0
    worst_rel = 0.0
    max_grad = 0.0
    n_checked = 0
    failures = []
    rng = np.random.default_rng(0)
    for name, prm, grad in model.get_params():
        flat_p = prm.reshape(-1)
        flat_g = grad.reshape(-1)
        n = min(10, flat_p.size)
        for idx in rng.choice(flat_p.size, size=n, replace=False):
            old = flat_p[idx]
            flat_p[idx] = old + eps
            _, l_plus = model.forward(x, y)
            flat_p[idx] = old - eps
            _, l_minus = model.forward(x, y)
            flat_p[idx] = old
            numeric = (l_plus - l_minus) / (2 * eps)
            analytic = flat_g[idx]
            diff = abs(numeric - analytic)
            scale = max(abs(numeric), abs(analytic))
            worst_abs = max(worst_abs, diff)
            worst_rel = max(worst_rel, diff / max(scale, 1e-3))
            max_grad = max(max_grad, scale)
            if diff > 1e-7 + 1e-5 * scale:
                failures.append(name)
            n_checked += 1
    report("gradient check: analytic vs numerical gradients", not failures,
           f"({n_checked} entries over {len(model.get_params())} tensors; "
           f"largest gradient {max_grad:.3f}, worst abs error {worst_abs:.1e}, "
           f"worst rel error {worst_rel:.1e})")
    if failures:
        print("     failing tensors:", sorted(set(failures)))

    tok = CharTokenizer(text="abcdefghijk")
    # Use a temporary directory so this self-test works on Windows and Linux.
    with tempfile.TemporaryDirectory() as test_dir:
        test_path = os.path.join(test_dir, "_terrific_test.npz")
        save_checkpoint(test_path, model, tok)
        model2, tok2 = load_checkpoint(test_path)
        la, _ = model.forward(x)
        lb, _ = model2.forward(x)
        report("save / load checkpoint reproduces outputs",
               np.allclose(la, lb) and tok2.chars == tok.chars)

    print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description="GPT from scratch in NumPy")
    ap.add_argument("--check", action="store_true", help="run self-tests / gradient check and exit")
    ap.add_argument("--data", type=str, default=None, help="path to the .txt training file (required when training)")
    ap.add_argument("--load", type=str, default=None, help="load a checkpoint and skip training")
    ap.add_argument("--save", type=str, default=None, help="save a checkpoint after training")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--block_size", type=int, default=48)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--prompt", type=str, default="the ")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=None)
    args = ap.parse_args()

    if args.check:
        raise SystemExit(0 if run_tests() else 1)

    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if args.load:
        model, tokenizer = load_checkpoint(args.load)
        print(f"Loaded {args.load} ({model.num_params():,} parameters)")
    else:
        if not args.data:
            ap.error("--data is required when training a new model. Provide the path to your .txt file.")
        if not os.path.isfile(args.data):
            ap.error(f"training file not found: {args.data!r}. Check the path and try again.")

        with open(args.data, "r", encoding="utf-8-sig") as f:
            text = f.read()
        if not text.strip():
            ap.error(f"training file is empty: {args.data!r}")
        if len(text) <= args.block_size + 1:
            ap.error(
                f"training file is too short ({len(text)} characters) for block_size={args.block_size}. "
                f"Provide a longer .txt file or reduce --block_size."
            )
        print(f"Loaded {args.data}: {len(text):,} characters")

        tokenizer = CharTokenizer(text)
        data = tokenizer.encode(text)
        split = int(0.9 * len(data))
        train_data, val_data = data[:split], data[split:]
        if len(train_data) <= args.block_size + 1 or len(val_data) <= args.block_size + 1:
            ap.error(
                "the .txt file is too small for the selected block_size and 90/10 train-validation split. "
                f"It produced {len(train_data)} training characters and {len(val_data)} validation characters. "
                "Provide a longer text file or reduce --block_size."
            )
        print(f"vocab size = {tokenizer.vocab_size}, train tokens = {len(train_data):,}, val tokens = {len(val_data):,}")

        model = GPT(tokenizer.vocab_size, args.block_size, args.d_model, args.n_heads, args.n_layers)
        print(f"Model has {model.num_params():,} parameters")

        optimizer = AdamW(model.get_params(), lr=args.lr, weight_decay=args.weight_decay)
        params = model.get_params()
        t0 = time.time()

        for step in range(args.steps):
            lr = lr_schedule(step, args.steps, args.lr, args.warmup)

            x, y = get_batch(train_data, args.batch_size, args.block_size, rng)
            model.zero_grad()
            _, loss = model.forward(x, y)
            model.backward()
            grad_norm = clip_grad_norm(params, args.clip)
            optimizer.step(lr)

            if step % 20 == 0 or step == args.steps - 1:
                print(f"step {step:5d} | loss {loss:.4f} | grad norm {grad_norm:.3f} | lr {lr:.5f} | {time.time() - t0:6.1f}s")
            if (step > 0 and step % args.eval_every == 0) or step == args.steps - 1:
                val_loss = estimate_loss(model, val_data, args.batch_size, args.block_size, rng)
                print(f"   >> validation loss {val_loss:.4f}")

        if args.save:
            save_checkpoint(args.save, model, tokenizer)
            print(f"Saved checkpoint to {args.save}")

    prompt_ids = tokenizer.encode(args.prompt)
    if len(prompt_ids) == 0:
        prompt_ids = np.array([0], dtype=np.int64)
    out_ids = model.generate(prompt_ids, args.max_new_tokens, temperature=args.temperature,
                             top_k=args.top_k, rng=rng)
    print("\n----- generated text -----")
    print(tokenizer.decode(out_ids))
    print("--------------------------")


if __name__ == "__main__":
    main()