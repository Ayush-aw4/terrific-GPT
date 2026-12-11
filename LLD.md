# Low-Level Design (LLD) — TERRIFIC 2.0

## 1. Module Breakdown
| Module | Responsibility |
|---|---|
| Data loading | Read the training text and validate encoding/content |
| Tokenizer | Map text to token IDs and decode generated IDs |
| Batch sampler | Produce input/target sequences for next-token prediction |
| Model | Implement embeddings, positional information, Transformer blocks and output projection |
| Attention | Compute masked causal self-attention |
| Loss | Compute next-token cross-entropy |
| Backpropagation | Derive and propagate gradients manually |
| Optimizer | Apply AdamW updates |
| Scheduler | Apply cosine learning-rate decay |
| Trainer | Coordinate batches, updates, validation and logging |
| Checkpointing | Persist model and training state |
| Generation | Generate tokens autoregressively using top-k sampling |
| Tests | Verify gradients, masking and basic shape/invariant behavior |

## 2. Data Flow
1. Read corpus text.
2. Fit or load the tokenizer vocabulary.
3. Encode text into integer token IDs.
4. Sample a sequence window.
5. Use all but the final token as model input and the shifted sequence as targets.
6. Run the forward pass and compute cross-entropy.
7. Backpropagate gradients manually.
8. Update parameters using AdamW and the learning-rate schedule.
9. Periodically evaluate on a held-out validation split.
10. Save the checkpoint and generate text from a prompt.

## 3. Core Contracts
- Tokenizer encode: `text -> integer token sequence`.
- Tokenizer decode: `integer token sequence -> text`.
- Model forward: `token_ids -> logits`.
- Loss: `logits, target_ids -> scalar loss`.
- Backward: `loss gradient -> parameter gradients`.
- Optimizer step: `parameters, gradients -> updated parameters`.
- Generation: `prompt_ids, generation_config -> generated_ids`.

These are conceptual contracts; align names and signatures with the actual source code.

## 4. Tensor and Mask Requirements
- Batch-first or sequence-first layout must be consistent throughout the implementation.
- Attention scores must be masked so position *t* cannot attend to future positions.
- The causal mask must broadcast correctly across batch and attention heads.
- Target token IDs must be aligned one position ahead of input token IDs.
- Document the exact tensor shapes in the implementation before changing architecture dimensions.

## 5. Training State
A resumable checkpoint should include:
- Model parameters.
- Optimizer state (including Adam moments and step count).
- Scheduler step or global training step.
- Tokenizer vocabulary/configuration.
- Training configuration and random seed.
- Training/validation history.

Only claim fields that the implementation actually saves. Add missing fields if reliable resume is a project goal.

## 6. Error Handling
- Reject empty corpora and invalid tokenizer configurations.
- Detect sequences shorter than the configured context window.
- Check for non-finite loss/gradients.
- Validate checkpoint compatibility before loading.
- Report clear errors for missing or malformed input files.

## 7. Tests
- Gradient-check selected parameters against numerical finite differences.
- Confirm future-token changes do not affect earlier-position outputs.
- Check output and loss shapes.
- Verify one optimizer step changes parameters when gradients are non-zero.
- Verify save/load preserves generated logits for a fixed input.

## 8. Configuration to Document
Record actual values for vocabulary size, context length, model width, heads, layers, dropout, batch size, learning rate, weight decay, total steps, validation interval and top-k. The resume confirms 4 layers and 2,250 steps for one experiment; other values are not specified there.
