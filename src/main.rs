//! microgpt: A GPT trained and run in pure Rust, no dependencies.
//! Ported from Andrej Karpathy's microgpt.py.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::process::Command;

// ─── Hyperparameters ───────────────────────────────────────────────────────────

const N_EMBD: usize = 16;
const N_HEAD: usize = 4;
const N_LAYER: usize = 1;
const BLOCK_SIZE: usize = 16;
const HEAD_DIM: usize = N_EMBD / N_HEAD;
const NUM_STEPS: usize = 1000;

// ─── RNG (xorshift64 + Box-Muller) ─────────────────────────────────────────────

struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed.max(1), spare: None }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self, mean: f64, std_dev: f64) -> f64 {
        if let Some(spare) = self.spare.take() {
            return mean + std_dev * spare;
        }
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare = Some(r * theta.sin());
        mean + std_dev * r * theta.cos()
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_u64() as usize % (i + 1);
            slice.swap(i, j);
        }
    }

    fn weighted_choice(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut r = self.uniform() * total;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }
}

// ─── Tape-based Autograd ────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct Val(usize);

struct Node {
    data: f64,
    deps: [(usize, f64); 2], // (child_index, local_gradient)
    n_deps: u8,
}

struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    fn with_capacity(cap: usize) -> Self {
        Tape { nodes: Vec::with_capacity(cap) }
    }

    #[inline]
    fn data(&self, v: Val) -> f64 {
        self.nodes[v.0].data
    }

    fn scalar(&mut self, x: f64) -> Val {
        let i = self.nodes.len();
        self.nodes.push(Node { data: x, deps: [(0, 0.0); 2], n_deps: 0 });
        Val(i)
    }

    fn unary(&mut self, data: f64, a: Val, da: f64) -> Val {
        let i = self.nodes.len();
        self.nodes.push(Node { data, deps: [(a.0, da), (0, 0.0)], n_deps: 1 });
        Val(i)
    }

    fn binary(&mut self, data: f64, a: Val, da: f64, b: Val, db: f64) -> Val {
        let i = self.nodes.len();
        self.nodes.push(Node { data, deps: [(a.0, da), (b.0, db)], n_deps: 2 });
        Val(i)
    }

    fn add(&mut self, a: Val, b: Val) -> Val {
        self.binary(self.data(a) + self.data(b), a, 1.0, b, 1.0)
    }

    fn sub(&mut self, a: Val, b: Val) -> Val {
        self.binary(self.data(a) - self.data(b), a, 1.0, b, -1.0)
    }

    fn mul(&mut self, a: Val, b: Val) -> Val {
        let (ad, bd) = (self.data(a), self.data(b));
        self.binary(ad * bd, a, bd, b, ad)
    }

    fn div(&mut self, a: Val, b: Val) -> Val {
        let (ad, bd) = (self.data(a), self.data(b));
        self.binary(ad / bd, a, 1.0 / bd, b, -ad / (bd * bd))
    }

    fn scale(&mut self, a: Val, s: f64) -> Val {
        self.unary(self.data(a) * s, a, s)
    }

    fn pow(&mut self, a: Val, exp: f64) -> Val {
        let ad = self.data(a);
        self.unary(ad.powf(exp), a, exp * ad.powf(exp - 1.0))
    }

    fn log(&mut self, a: Val) -> Val {
        let ad = self.data(a);
        self.unary(ad.ln(), a, 1.0 / ad)
    }

    fn exp(&mut self, a: Val) -> Val {
        let e = self.data(a).exp();
        self.unary(e, a, e)
    }

    fn relu(&mut self, a: Val) -> Val {
        let ad = self.data(a);
        self.unary(ad.max(0.0), a, if ad > 0.0 { 1.0 } else { 0.0 })
    }

    fn sum_vals(&mut self, vals: &[Val]) -> Val {
        vals.iter().copied().reduce(|a, b| self.add(a, b)).unwrap()
    }

    fn backward(&self, root: Val) -> Vec<f64> {
        let mut grads = vec![0.0; self.nodes.len()];
        grads[root.0] = 1.0;
        for i in (0..self.nodes.len()).rev() {
            let grad = grads[i];
            let node = &self.nodes[i];
            for d in 0..node.n_deps as usize {
                let (child, local_grad) = node.deps[d];
                grads[child] += local_grad * grad;
            }
        }
        grads
    }
}

// ─── Weight Matrix Layout ───────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct Mat {
    offset: usize,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn val(&self, r: usize, c: usize) -> Val {
        Val(self.offset + r * self.cols + c)
    }
}

fn alloc_matrix(params: &mut Vec<f64>, rng: &mut Rng, rows: usize, cols: usize) -> Mat {
    let offset = params.len();
    params.extend((0..rows * cols).map(|_| rng.gauss(0.0, 0.08)));
    Mat { offset, rows, cols }
}

// ─── Model Structure ────────────────────────────────────────────────────────────

struct TransformerLayer {
    attn_wq: Mat,
    attn_wk: Mat,
    attn_wv: Mat,
    attn_wo: Mat,
    mlp_fc1: Mat,
    mlp_fc2: Mat,
}

struct Model {
    wte: Mat,
    wpe: Mat,
    lm_head: Mat,
    layers: Vec<TransformerLayer>,
}

// ─── Neural Network Ops ─────────────────────────────────────────────────────────

fn linear(tape: &mut Tape, x: &[Val], w: Mat) -> Vec<Val> {
    (0..w.rows)
        .map(|r| {
            let prods: Vec<Val> = (0..w.cols).map(|c| tape.mul(w.val(r, c), x[c])).collect();
            tape.sum_vals(&prods)
        })
        .collect()
}

fn softmax(tape: &mut Tape, logits: &[Val]) -> Vec<Val> {
    let max_val = logits.iter().map(|&v| tape.data(v)).fold(f64::NEG_INFINITY, f64::max);
    let max_v = tape.scalar(max_val);
    let exps: Vec<Val> = logits
        .iter()
        .map(|&v| {
            let diff = tape.sub(v, max_v);
            tape.exp(diff)
        })
        .collect();
    let total = tape.sum_vals(&exps);
    exps.iter().map(|&e| tape.div(e, total)).collect()
}

fn rmsnorm(tape: &mut Tape, x: &[Val]) -> Vec<Val> {
    let n = x.len();
    let sq: Vec<Val> = x.iter().map(|&xi| tape.mul(xi, xi)).collect();
    let sum = tape.sum_vals(&sq);
    let ms = tape.scale(sum, 1.0 / n as f64);
    let eps = tape.scalar(1e-5);
    let ms_eps = tape.add(ms, eps);
    let scale = tape.pow(ms_eps, -0.5);
    x.iter().map(|&xi| tape.mul(xi, scale)).collect()
}

// ─── GPT Forward Pass ───────────────────────────────────────────────────────────

fn gpt(
    tape: &mut Tape,
    model: &Model,
    token_id: usize,
    pos_id: usize,
    keys: &mut [Vec<Vec<Val>>],
    values: &mut [Vec<Vec<Val>>],
) -> Vec<Val> {
    let mut x: Vec<Val> = (0..N_EMBD)
        .map(|c| tape.add(model.wte.val(token_id, c), model.wpe.val(pos_id, c)))
        .collect();
    x = rmsnorm(tape, &x);

    for li in 0..N_LAYER {
        let layer = &model.layers[li];

        // Multi-head attention
        let x_res = x.clone();
        x = rmsnorm(tape, &x);
        let q = linear(tape, &x, layer.attn_wq);
        let k = linear(tape, &x, layer.attn_wk);
        let v = linear(tape, &x, layer.attn_wv);
        keys[li].push(k);
        values[li].push(v);

        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mut x_attn = Vec::with_capacity(N_EMBD);
        for h in 0..N_HEAD {
            let hs = h * HEAD_DIM;
            let attn_logits: Vec<Val> = keys[li]
                .iter()
                .map(|k_t| {
                    let dots: Vec<Val> =
                        (0..HEAD_DIM).map(|j| tape.mul(q[hs + j], k_t[hs + j])).collect();
                    let dot = tape.sum_vals(&dots);
                    tape.scale(dot, scale)
                })
                .collect();

            let attn_weights = softmax(tape, &attn_logits);

            for j in 0..HEAD_DIM {
                let weighted: Vec<Val> = (0..values[li].len())
                    .map(|t| tape.mul(attn_weights[t], values[li][t][hs + j]))
                    .collect();
                x_attn.push(tape.sum_vals(&weighted));
            }
        }

        x = linear(tape, &x_attn, layer.attn_wo);
        x = x.iter().zip(&x_res).map(|(&a, &b)| tape.add(a, b)).collect();

        // MLP
        let x_res = x.clone();
        x = rmsnorm(tape, &x);
        x = linear(tape, &x, layer.mlp_fc1);
        x = x.iter().map(|&xi| tape.relu(xi)).collect();
        x = linear(tape, &x, layer.mlp_fc2);
        x = x.iter().zip(&x_res).map(|(&a, &b)| tape.add(a, b)).collect();
    }

    linear(tape, &x, model.lm_head)
}

// ─── Main ───────────────────────────────────────────────────────────────────────

fn main() {
    // Download dataset if needed
    if !Path::new("input.txt").exists() {
        let url = "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt";
        Command::new("curl")
            .args(["-sL", "-o", "input.txt", url])
            .status()
            .expect("failed to download dataset");
    }

    let text = fs::read_to_string("input.txt").expect("failed to read input.txt");
    let mut docs: Vec<String> = text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    let mut rng = Rng::new(42);
    rng.shuffle(&mut docs);
    println!("num docs: {}", docs.len());

    // Tokenizer: unique characters → token ids, plus a BOS token
    let mut uchars: Vec<char> = docs
        .iter()
        .flat_map(|d| d.chars())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    uchars.sort();
    let bos = uchars.len();
    let vocab_size = uchars.len() + 1;
    println!("vocab size: {vocab_size}");

    // Initialize parameters
    let mut params: Vec<f64> = Vec::new();
    let model = Model {
        wte: alloc_matrix(&mut params, &mut rng, vocab_size, N_EMBD),
        wpe: alloc_matrix(&mut params, &mut rng, BLOCK_SIZE, N_EMBD),
        lm_head: alloc_matrix(&mut params, &mut rng, vocab_size, N_EMBD),
        layers: (0..N_LAYER)
            .map(|_| TransformerLayer {
                attn_wq: alloc_matrix(&mut params, &mut rng, N_EMBD, N_EMBD),
                attn_wk: alloc_matrix(&mut params, &mut rng, N_EMBD, N_EMBD),
                attn_wv: alloc_matrix(&mut params, &mut rng, N_EMBD, N_EMBD),
                attn_wo: alloc_matrix(&mut params, &mut rng, N_EMBD, N_EMBD),
                mlp_fc1: alloc_matrix(&mut params, &mut rng, 4 * N_EMBD, N_EMBD),
                mlp_fc2: alloc_matrix(&mut params, &mut rng, N_EMBD, 4 * N_EMBD),
            })
            .collect(),
    };
    println!("num params: {}", params.len());

    // Adam optimizer buffers
    let (lr, beta1, beta2, eps) = (0.01, 0.85, 0.99, 1e-8);
    let mut m_buf = vec![0.0f64; params.len()];
    let mut v_buf = vec![0.0f64; params.len()];

    // Training loop
    for step in 0..NUM_STEPS {
        let doc = &docs[step % docs.len()];
        let mut tokens = Vec::with_capacity(doc.len() + 2);
        tokens.push(bos);
        tokens.extend(doc.chars().map(|ch| uchars.iter().position(|&c| c == ch).unwrap()));
        tokens.push(bos);
        let n = BLOCK_SIZE.min(tokens.len() - 1);

        // Forward pass: build computation graph all the way to the loss
        let mut tape = Tape::with_capacity(params.len() + 200_000);
        for &p in &params {
            tape.scalar(p);
        }

        let mut keys = vec![Vec::new(); N_LAYER];
        let mut values = vec![Vec::new(); N_LAYER];
        let mut losses = Vec::with_capacity(n);

        for pos in 0..n {
            let logits = gpt(&mut tape, &model, tokens[pos], pos, &mut keys, &mut values);
            let probs = softmax(&mut tape, &logits);
            let log_prob = tape.log(probs[tokens[pos + 1]]);
            losses.push(tape.scale(log_prob, -1.0));
        }

        let sum = tape.sum_vals(&losses);
        let loss = tape.scale(sum, 1.0 / n as f64);

        // Backward pass
        let grads = tape.backward(loss);

        // Adam update
        let lr_t = lr * (1.0 - step as f64 / NUM_STEPS as f64);
        for i in 0..params.len() {
            let g = grads[i];
            m_buf[i] = beta1 * m_buf[i] + (1.0 - beta1) * g;
            v_buf[i] = beta2 * v_buf[i] + (1.0 - beta2) * g * g;
            let m_hat = m_buf[i] / (1.0 - beta1.powi(step as i32 + 1));
            let v_hat = v_buf[i] / (1.0 - beta2.powi(step as i32 + 1));
            params[i] -= lr_t * m_hat / (v_hat.sqrt() + eps);
        }

        println!("step {:4} / {:4} | loss {:.4}", step + 1, NUM_STEPS, tape.data(loss));
    }

    // Inference: generate new names
    let temperature = 0.5;
    println!("\n--- inference (new, hallucinated names) ---");
    for idx in 0..20 {
        let mut tape = Tape::with_capacity(params.len() + 50_000);
        for &p in &params {
            tape.scalar(p);
        }

        let mut keys = vec![Vec::new(); N_LAYER];
        let mut values = vec![Vec::new(); N_LAYER];
        let mut token_id = bos;
        let mut name = String::new();

        for pos in 0..BLOCK_SIZE {
            let logits = gpt(&mut tape, &model, token_id, pos, &mut keys, &mut values);
            let scaled: Vec<Val> = logits.iter().map(|&l| tape.scale(l, 1.0 / temperature)).collect();
            let probs = softmax(&mut tape, &scaled);
            let weights: Vec<f64> = probs.iter().map(|&p| tape.data(p)).collect();
            token_id = rng.weighted_choice(&weights);
            if token_id == bos {
                break;
            }
            name.push(uchars[token_id]);
        }

        println!("sample {:2}: {name}", idx + 1);
    }
}
