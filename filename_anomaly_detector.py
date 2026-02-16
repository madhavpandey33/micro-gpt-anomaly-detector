"""
The most atomic way to train and inference a GPT in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.

@karpathy
"""

import os       # os.path.exists
import math     # math.log, math.exp
import random   # random.seed, random.choices, random.gauss, random.shuffle
import json     # json.dump, json.load  — for saving/loading model weights
random.seed(42) # Let there be order among chaos

# Let there be an input dataset `docs`: list[str] of documents (e.g. a dataset of filenames)
DATA_FILE = 'filename.txt'
assert os.path.exists(DATA_FILE), f"Data file '{DATA_FILE}' not found!"
docs = [l.strip() for l in open(DATA_FILE).read().strip().split('\n') if l.strip()]
random.shuffle(docs)

# Train / validation split (80% train, 20% validation)
split_idx = int(len(docs) * 0.8)
train_docs = docs[:split_idx]
val_docs = docs[split_idx:]
print(f"num docs: {len(docs)} (train: {len(train_docs)}, val: {len(val_docs)})")

# Let there be a Tokenizer to translate strings to discrete symbols and back
uchars = sorted(set(''.join(docs))) # unique characters in the dataset become token ids 0..n-1
BOS = len(uchars) # token id for the special Beginning of Sequence (BOS) token
vocab_size = len(uchars) + 1 # total number of unique tokens, +1 is for BOS
print(f"vocab size: {vocab_size}")

# Let there be Autograd, to recursively apply the chain rule through a computation graph
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads') # Python optimization for memory usage

    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # scalar value of this node calculated during forward pass
        self.grad = 0                   # derivative of the loss w.r.t. this node, calculated in backward pass
        self._children = children       # children of this node in the computation graph
        self._local_grads = local_grads # local derivative of this node w.r.t. its children

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# Initialize the parameters, to store the knowledge of the model.
n_embd = 32     # embedding dimension
n_head = 4      # number of attention heads
n_layer = 2     # number of layers
block_size = 96 # maximum sequence length (filenames can be 70+ chars + 2 BOS tokens)
head_dim = n_embd // n_head # dimension of each head
matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
state_dict = {'wte': matrix(vocab_size, n_embd), 'wpe': matrix(block_size, n_embd), 'lm_head': matrix(vocab_size, n_embd)}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)
params = [p for mat in state_dict.values() for row in mat for p in row] # flatten params into a single list[Value]
print(f"num params: {len(params)}")

# --- Model save / load utilities ---
MODEL_PATH = 'model.json'

def save_model(path=MODEL_PATH):
    """Save all model weights (as plain floats) and metadata to a JSON file."""
    serialized = {}
    for name, mat in state_dict.items():
        serialized[name] = [[v.data for v in row] for row in mat]
    payload = {
        'hyperparams': {
            'n_embd': n_embd, 'n_head': n_head, 'n_layer': n_layer,
            'block_size': block_size, 'head_dim': head_dim,
        },
        'vocab': uchars,          # list of characters
        'vocab_size': vocab_size,
        'weights': serialized,
    }
    with open(path, 'w') as f:
        json.dump(payload, f)
    print(f"Model saved to {path} ({os.path.getsize(path)/1024:.1f} KB)")

def load_model(path=MODEL_PATH):
    """Load weights from a JSON file back into the existing state_dict Value objects."""
    with open(path, 'r') as f:
        payload = json.load(f)
    saved_weights = payload['weights']
    for name, mat in state_dict.items():
        saved_mat = saved_weights[name]
        for i, row in enumerate(mat):
            for j, val in enumerate(row):
                val.data = saved_mat[i][j]
    print(f"Model loaded from {path}")
    return payload.get('hyperparams', {})

# Define the model architecture: a stateless function mapping token sequence and parameters to logits over what comes next.
# Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values):
    tok_emb = state_dict['wte'][token_id] # token embedding
    pos_emb = state_dict['wpe'][pos_id] # position embedding
    x = [t + p for t, p in zip(tok_emb, pos_emb)] # joint token and position embedding
    x = rmsnorm(x)

    for li in range(n_layer):
        # 1) Multi-head attention block
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            attn_logits = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(k_h))]
            attn_weights = softmax(attn_logits)
            head_out = [sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h))) for j in range(head_dim)]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        # 2) MLP block
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    logits = linear(x, state_dict['lm_head'])
    return logits

# ----------------------------
# Add: scoring / anomaly helpers
# ----------------------------

import math
from collections import deque

def tokenize_line(line, stoi, bos_id, block_size):
    """
    Convert line string -> list of token ids (with BOS padding as in the script)
    Truncate/pad as the original training loop does.
    """
    # the original script expects tokens like: [BOS, c0, c1, ..., BOS]
    toks = [bos_id] + [stoi[c] for c in line if c in stoi] + [bos_id]
    # optionally clip to block_size+1 (so we can access next token for each position)
    if len(toks) > block_size + 1:
        toks = toks[:block_size+1]
    return toks

def compute_nll_for_line(toks, gpt_fn, params, vocab_size, block_size):
    """
    toks: list of token ids (with BOS at start, maybe BOS at end)
    gpt_fn: function that given input token id & position & keys/values returns logits (list-like of Value)
    Returns: negative log-likelihood as a float (sum of -log P(target) across positions)
    NOTE: This assumes gpt_fn returns logits as list of Value with length vocab_size for current position
    """
    # Reset KV caches exactly like training/inference does:
    keys = [[] for _ in range(n_layer)]   # n_layer must be available in outer scope
    values = [[] for _ in range(n_layer)]
    total_nll = 0.0
    # iterate positions where we have a next token (target)
    for pos in range(len(toks)-1):
        token_id = toks[pos]
        target_id = toks[pos+1]
        # forward pass for this single position (no backward)
        logits = gpt_fn(token_id, pos, keys, values)  # logits: list/array of Value objects length vocab_size
        # convert logits (Value objects) to numeric floats for softmax
        logit_vals = [l.data for l in logits]  # list of floats
        # numeric stable softmax log-prob of target
        max_logit = max(logit_vals)
        exps = [math.exp(x - max_logit) for x in logit_vals]
        s = sum(exps)
        prob_target = exps[target_id] / s
        # guard
        if prob_target <= 0:
            # extremely unlikely numerically, set large penalty
            nll = 1e6
        else:
            nll = -math.log(prob_target)
        total_nll += nll
    return total_nll

def compute_dataset_nll(lines, stoi, bos_id, block_size, gpt_fn):
    """
    lines: iterable of strings (each line already cleaned)
    returns: list of (line, nll)
    """
    scores = []
    for line in lines:
        toks = tokenize_line(line.strip(), stoi, bos_id, block_size)
        if len(toks) < 2:
            continue
        nll = compute_nll_for_line(toks, gpt_fn, None, len(stoi), block_size)
        scores.append((line, nll))
    return scores

def fit_threshold_from_scores(scores, method="percentile", percentile=95):
    """
    scores: list of (line, nll)
    method: "percentile" or "mean_std"
    returns threshold float
    """
    vals = [v for (_, v) in scores]
    import statistics
    if method == "percentile":
        vals_sorted = sorted(vals)
        k = int(len(vals_sorted) * percentile / 100)
        k = min(max(k,0), len(vals_sorted)-1)
        return vals_sorted[k]
    else:
        mu = statistics.mean(vals)
        sigma = statistics.pstdev(vals)
        # choose threshold as mean + 2 * std by default
        return mu + 2*sigma

def is_anomalous(line, stoi, bos_id, block_size, gpt_fn, threshold):
    toks = tokenize_line(line.strip(), stoi, bos_id, block_size)
    nll = compute_nll_for_line(toks, gpt_fn, None, len(stoi), block_size)
    return nll, (nll > threshold)

# --- Helper: compute average loss over a set of docs (no gradient) ---
def eval_loss(doc_list):
    """Compute mean per-document loss on a list of docs (forward pass only, no backward)."""
    total_loss = 0.0
    for doc in doc_list:
        tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
        n = min(block_size, len(tokens) - 1)
        keys_e, values_e = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        doc_loss = 0.0
        for pos_id in range(n):
            token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
            logits = gpt(token_id, pos_id, keys_e, values_e)
            logit_vals = [l.data for l in logits]
            max_l = max(logit_vals)
            exps = [math.exp(x - max_l) for x in logit_vals]
            s = sum(exps)
            prob_target = exps[target_id] / s
            doc_loss += -math.log(prob_target) if prob_target > 0 else 1e6
        total_loss += doc_loss / n
    return total_loss / len(doc_list)

# --- Load saved model or train from scratch ---
if os.path.exists(MODEL_PATH):
    print(f"\nFound saved model at '{MODEL_PATH}', loading weights...")
    load_model(MODEL_PATH)
else:
    print(f"\nNo saved model found. Training from scratch...")

    # Let there be Adam, the blessed optimizer and its buffers
    learning_rate, beta1, beta2, eps_adam = 0.005, 0.85, 0.99, 1e-8
    m = [0.0] * len(params) # first moment buffer
    v = [0.0] * len(params) # second moment buffer

    # Loss history for plotting
    history_steps = []
    history_train = []
    history_val = []

    # --- Plot train vs validation loss (pure-Python SVG, no dependencies) ---
    def plot_svg(steps, train_vals, val_vals, path='training_loss.svg'):
        W, H = 800, 400          # canvas size
        pad_l, pad_r, pad_t, pad_b = 70, 30, 40, 50  # padding
        pw, ph = W - pad_l - pad_r, H - pad_t - pad_b  # plot area

        x_min, x_max = min(steps), max(steps)
        y_min = min(min(train_vals), min(val_vals))
        y_max = max(max(train_vals), max(val_vals))
        y_pad = (y_max - y_min) * 0.08 or 0.1
        y_min -= y_pad
        y_max += y_pad

        def sx(v): return pad_l + (v - x_min) / (x_max - x_min) * pw if x_max != x_min else pad_l + pw / 2
        def sy(v): return pad_t + ph - (v - y_min) / (y_max - y_min) * ph if y_max != y_min else pad_t + ph / 2

        def polyline(xs, ys, color, dashed=False):
            pts = ' '.join(f'{sx(x):.1f},{sy(y):.1f}' for x, y in zip(xs, ys))
            dash = ' stroke-dasharray="8,5"' if dashed else ''
            return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"{dash}/>'

        # grid lines + tick labels
        grid = ''
        n_yticks = 6
        for i in range(n_yticks + 1):
            yv = y_min + (y_max - y_min) * i / n_yticks
            yp = sy(yv)
            grid += f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{W - pad_r}" y2="{yp:.1f}" stroke="#e0e0e0" stroke-width="1"/>'
            grid += f'<text x="{pad_l - 8}" y="{yp:.1f}" text-anchor="end" dominant-baseline="middle" font-size="11" fill="#555">{yv:.2f}</text>'
        n_xticks = min(len(steps), 8)
        step_idx = [int(i * (len(steps) - 1) / n_xticks) for i in range(n_xticks + 1)]
        for idx in step_idx:
            xv = steps[idx]
            xp = sx(xv)
            grid += f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{H - pad_b}" stroke="#e0e0e0" stroke-width="1"/>'
            grid += f'<text x="{xp:.1f}" y="{H - pad_b + 18}" text-anchor="middle" font-size="11" fill="#555">{xv}</text>'

        svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" fill="#fafafa" rx="6"/>
  {grid}
  <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#ccc" stroke-width="1"/>
  {polyline(steps, train_vals, '#2563eb')}
  {polyline(steps, val_vals, '#dc2626', dashed=True)}
  <text x="{W // 2}" y="22" text-anchor="middle" font-size="16" font-weight="bold" fill="#222">Training vs Validation Loss</text>
  <text x="{W // 2}" y="{H - 6}" text-anchor="middle" font-size="12" fill="#555">Training step</text>
  <text x="16" y="{H // 2}" text-anchor="middle" font-size="12" fill="#555" transform="rotate(-90,16,{H // 2})">Loss (avg NLL)</text>
  <!-- legend -->
  <line x1="{W - 200}" y1="{pad_t + 12}" x2="{W - 175}" y2="{pad_t + 12}" stroke="#2563eb" stroke-width="2.5"/>
  <text x="{W - 170}" y="{pad_t + 16}" font-size="12" fill="#333">Train loss</text>
  <line x1="{W - 200}" y1="{pad_t + 32}" x2="{W - 175}" y2="{pad_t + 32}" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="8,5"/>
  <text x="{W - 170}" y="{pad_t + 36}" font-size="12" fill="#333">Val loss</text>
</svg>'''
        with open(path, 'w') as f:
            f.write(svg)
        print(f"Loss plot saved to {path} (open in any browser)")

    # Early stopping state
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 5          # stop after 5 consecutive val checks with no improvement
    min_delta = 0.001     # minimum decrease in val loss to count as improvement
    best_weights = None   # snapshot of model weights at best val loss
    best_step = 0         # step number where best val loss was observed

    # Repeat in sequence
    num_steps = 1000 # number of training steps (safety ceiling; early stopping should trigger before)
    val_interval = 50  # evaluate validation loss every N steps
    for step in range(num_steps):

        # Take single document from *training* set, tokenize it, surround with BOS
        doc = train_docs[step % len(train_docs)]
        tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
        n = min(block_size, len(tokens) - 1)

        # Forward the token sequence through the model, building up the computation graph all the way to the loss.
        keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        losses = []
        for pos_id in range(n):
            token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
            logits = gpt(token_id, pos_id, keys, values)
            probs = softmax(logits)
            loss_t = -probs[target_id].log()
            losses.append(loss_t)
        loss = (1 / n) * sum(losses) # final average loss over the document sequence. May yours be low.

        # Backward the loss, calculating the gradients with respect to all model parameters.
        loss.backward()

        # Adam optimizer update: update the model parameters based on the corresponding gradients.
        lr_t = learning_rate * (1 - step / num_steps) # linear learning rate decay
        for i, p in enumerate(params):
            m[i] = beta1 * m[i] + (1 - beta1) * p.grad
            v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
            m_hat = m[i] / (1 - beta1 ** (step + 1))
            v_hat = v[i] / (1 - beta2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
            p.grad = 0

        # Log training loss + periodic validation loss
        if (step + 1) % val_interval == 0 or step == 0:
            val_loss = eval_loss(val_docs)
            train_loss = eval_loss(train_docs[:len(val_docs)])  # sample same size for fair comparison
            history_steps.append(step + 1)
            history_train.append(train_loss)
            history_val.append(val_loss)
            print(f"step {step+1:4d} / {num_steps:4d} | train loss {loss.data:.4f} | train(avg) {train_loss:.4f} | val {val_loss:.4f} | patience {patience_counter}/{patience}")

            # --- Live SVG plot (updated every val checkpoint) ---
            if len(history_steps) >= 2:
                plot_svg(history_steps, history_train, history_val)

            # --- Early stopping check ---
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                best_step = step + 1
                # Snapshot current weights
                best_weights = {name: [[v.data for v in row] for row in mat] for name, mat in state_dict.items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping triggered at step {step+1}. Best val loss: {best_val_loss:.4f} at step {best_step}.")
                    break
        else:
            print(f"step {step+1:4d} / {num_steps:4d} | train loss {loss.data:.4f}")

    # --- Restore best weights if early stopping was used ---
    if best_weights is not None:
        print(f"Restoring best weights from step {best_step} (val loss {best_val_loss:.4f})...")
        for name, mat in state_dict.items():
            saved_mat = best_weights[name]
            for i, row in enumerate(mat):
                for j, val in enumerate(row):
                    val.data = saved_mat[i][j]

    # Save the trained model for future use
    save_model(MODEL_PATH)

    # Final plot after training completes
    if len(history_steps) >= 2:
        plot_svg(history_steps, history_train, history_val)

# --- Fit anomaly threshold on the validation set ---
print("\n--- fitting anomaly threshold on validation set ---")
stoi = {ch: i for i, ch in enumerate(uchars)}  # char -> token id mapping
val_scores = compute_dataset_nll(val_docs, stoi, BOS, block_size, gpt)
threshold = fit_threshold_from_scores(val_scores, method="percentile", percentile=95)
print(f"anomaly threshold (95th percentile of val NLL): {threshold:.4f}")
print(f"val NLL stats: min={min(v for _,v in val_scores):.2f}, max={max(v for _,v in val_scores):.2f}, "
      f"mean={sum(v for _,v in val_scores)/len(val_scores):.2f}")

# Inference: may the model babble back to us
temperature = 0.5 # in (0, 1], control the "creativity" of generated text, low to high
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id = BOS
    sample = []
    for pos_id in range(block_size):
        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")

