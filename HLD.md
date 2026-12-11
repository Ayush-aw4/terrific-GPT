# High-Level Design (HLD) — TERRIFIC 2.0

## 1. Overview
TERRIFIC 2.0 is an educational GPT-style language model implemented from scratch in NumPy. It is a decoder-only Transformer trained without an automatic-differentiation framework or pretrained weights.

## 2. Goals
- Demonstrate the core mechanics of a causal language model.
- Implement forward and backward computation manually.
- Train on a user-provided text corpus and generate continuations.
- Make training behavior testable through numerical gradient checks and causal-mask tests.

## 3. Scope
**Included**
- Text preprocessing/tokenization used by the implementation.
- Decoder-only Transformer with causal self-attention.
- Manual backpropagation, AdamW optimization and cosine learning-rate decay.
- Training, validation, checkpointing and top-k sampling.

**Out of scope unless implemented later**
- Pretraining on web-scale data, distributed training, GPU acceleration, instruction tuning, retrieval augmentation and production serving.

## 4. Architecture
```text
Text corpus
   |
   v
Preprocessing / tokenizer
   |
   v
Training sequence batches
   |
   v
Token + positional representations
   |
   v
Decoder Transformer blocks (4 layers)
   |  causal self-attention + feed-forward path
   v
Language-model output projection
   |
   v
Next-token loss
   |
   v
Manual gradients -> AdamW -> updated parameters
   |
   +---- validation / checkpointing
   |
   v
Top-k autoregressive generation
```

## 5. Key Design Facts
- Implementation: NumPy.
- Model: decoder-only Transformer.
- Depth: 4 layers.
- Parameter count reported in the project resume: 818,688.
- Optimization: AdamW with cosine learning-rate decay.
- Sampling: top-k.
- Reported experiment: 2,250 training steps on 59,847 characters.
- Reported validation loss: approximately 1.36, compared with 4.42 for uniform guessing. The experiment showed overfitting.

## 6. Quality and Validation
- Numerical gradient check across 266 entries; worst reported relative error: 6.4e-08.
- Causal-mask leakage test.
- Track training and validation loss to detect overfitting.
- Record corpus version, tokenizer settings, hyperparameters and random seed for reproducibility.

## 7. Risks and Constraints
- Small training corpus can cause overfitting and limited generalization.
- Pure NumPy execution may be slow for larger models or datasets.
- Manual gradient code is sensitive to tensor-shape and derivative errors.
- Results depend on the exact corpus, tokenizer and training configuration.

## 8. Deployment / Interfaces
The resume establishes a command-line training/generation implementation, but does not specify a deployed service. Document any CLI commands, API or UI only after confirming they exist.

## 9. Open Decisions
- Exact tokenizer and vocabulary size.
- Context length, embedding width, number of attention heads and feed-forward width.
- Corpus licensing and preprocessing rules.
- Checkpoint format and inference interface.
