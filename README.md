# microgpt

A GPT trained and run in pure Rust, no dependencies. Ported from [Andrej Karpathy's microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95).

Trains a character-level GPT on a dataset of names, then generates new ones:

```
step    1 / 1000 | loss 3.2377
step    2 / 1000 | loss 3.2608
...
step 1000 / 1000 | loss 2.2794

--- inference (new, hallucinated names) ---
sample  1: keria
sample  2: damahi
sample  3: damath
...
```

## Performance

| Version | Time | Speedup |
|---------|------|---------|
| Python  | 82.65s | 1x |
| **Rust** | **0.33s** | **~250x** |

Measured on the same machine (1000 training steps + 20 inference samples). Both converge
to similar loss ranges (~2.0-2.6) and produce plausible names. Outputs differ because the
RNG implementations are different (xorshift64 vs Python's Mersenne Twister), but the
algorithm is identical.

## Usage

```
cargo run --release
```

On first run, downloads `input.txt` (a names dataset) via `curl`.

## Design decisions

### Tape-based autograd instead of a reference graph

The Python original uses a `Value` class where each object holds references to its
children, forming a heap-allocated DAG traversed by recursive topological sort during
`backward()`. A direct translation would require `Rc<RefCell<Node>>` everywhere --
functional but unidiomatic and slow.

This port uses a **Wengert list (tape)**: all computation nodes live in a flat `Vec<Node>`,
and a `Val` is just a `usize` index into it. Because nodes are only ever appended, and a
node's children always have lower indices, the tape's insertion order *is* topological
order. Backward becomes a single reverse scan with no allocation, no recursion, and no
visited-set bookkeeping:

```rust
for i in (0..self.nodes.len()).rev() {
    let grad = grads[i];
    for d in 0..node.n_deps as usize {
        let (child, local_grad) = node.deps[d];
        grads[child] += local_grad * grad;
    }
}
```

Gradients are stored in a separate `Vec<f64>` returned by `backward()`, keeping the
tape itself immutable during the backward pass and sidestepping borrow-checker friction.

### Fixed-size dependency array

Every operation in the original (add, mul, pow, exp, log, relu) is either unary or binary
-- no node ever has more than two children. The `Node` struct exploits this with a
`[(usize, f64); 2]` array and a `n_deps: u8` count, avoiding a per-node heap allocation
that a `Vec` would require. At 40 bytes per node, a typical training step's ~100k-node
tape fits in ~4 MB.

### Flat parameter vector with `Mat` descriptors

Python stores weights as nested `list[list[Value]]` in a dict. This port keeps all
parameter values in a single `Vec<f64>` and describes each weight matrix as a `Mat { offset, rows, cols }` -- a view into that flat array. At the start of each training step,
parameters are loaded into a fresh tape as the first N scalars, so parameter `i` always
has index `Val(i)`. The `Mat::val(row, col)` method computes the `Val` index arithmetically
with no lookup.

### Rebuild the tape each step

Rather than trying to mutate an existing graph, the tape is thrown away and rebuilt from
scratch every step. This matches the Python semantics (intermediate `Value` objects are
garbage-collected between steps) and is actually *faster* in Rust -- a single
`Vec::with_capacity` + sequential pushes is cheaper than managing a persistent graph with
incremental mutation.

### Zero external dependencies

The original proclaims "pure, dependency-free Python." This port preserves that spirit for
Rust. The only non-`std` tool is `curl`, invoked as a subprocess for the one-time dataset
download. Random number generation uses xorshift64 with Box-Muller for Gaussian sampling;
no `rand` crate needed.

### Constants for hyperparameters

Model dimensions (`N_EMBD`, `N_HEAD`, `N_LAYER`, `BLOCK_SIZE`) are Rust `const` values.
This lets the compiler optimize loop bounds and array sizes at compile time, while keeping
them as obviously tweakable knobs at the top of the file -- matching the original's
"config block" style.

### Explicit tape threading

Operations like `tape.add(a, b)` require an `&mut Tape` reference, passed explicitly
through every function (`linear`, `softmax`, `rmsnorm`, `gpt`). This is more verbose than
Python's implicit graph construction via operator overloading, but makes the data flow
completely transparent -- you can see exactly where the computation graph is being built.
An alternative would be thread-local storage or `Rc<RefCell<Tape>>`, but explicit passing
is idiomatic Rust and costs nothing at runtime.

## Architecture

Same as the original -- a GPT-2 variant:

- Character-level tokenizer (26 letters + BOS token)
- Learned token and position embeddings
- RMSNorm (not LayerNorm), no biases
- Multi-head causal self-attention with KV cache
- MLP with ReLU (not GeLU)
- Adam optimizer with linear learning rate decay
- Temperature-scaled sampling for inference

The default config (16-dim embeddings, 4 heads, 1 layer, 4192 parameters) trains in
about a minute on a modern CPU.
