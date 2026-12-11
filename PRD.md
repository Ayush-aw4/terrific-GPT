# Product Requirements Document (PRD) — TERRIFIC 2.0

## 1. Product Summary
TERRIFIC 2.0 is a from-scratch, educational language-model project that lets a developer train a small decoder-only Transformer on a text corpus and generate text from a prompt.

## 2. Problem
Many users can call pretrained language-model APIs without understanding the mechanics behind them. This project makes the training and inference pipeline inspectable by implementing the model and gradients directly in NumPy.

## 3. Target Users
- Students learning neural networks and Transformers.
- Developers interested in language-model internals.
- Open-source contributors studying numerical optimization and model testing.

## 4. User Stories
- As a user, I can provide a text corpus and train the model on it.
- As a user, I can monitor training and validation loss.
- As a user, I can save and reload a trained checkpoint.
- As a user, I can provide a prompt and sample a continuation.
- As a contributor, I can run tests for gradient correctness and causal masking.

## 5. Functional Requirements
1. Load a plain-text corpus.
2. Convert text into token IDs using the project's documented tokenizer.
3. Create shifted input/target training sequences.
4. Train the decoder-only Transformer using manual backpropagation.
5. Apply the configured optimizer and learning-rate schedule.
6. Evaluate on a held-out validation set.
7. Save and load model checkpoints.
8. Generate text autoregressively with top-k sampling.
9. Expose configuration values and useful training logs.

## 6. Non-Functional Requirements
- Reproducibility through recorded configuration and random seeds.
- Numerical correctness supported by gradient checks.
- No future-token leakage in causal attention.
- Clear setup instructions and understandable error messages.
- Honest reporting of limitations and experimental results.

## 7. Acceptance Criteria
- A documented command can start training from a text file.
- A training run reports loss and validation metrics.
- A saved checkpoint can be loaded for generation.
- Gradient-check and causal-mask tests pass.
- README explains how to reproduce the reported experiment.
- Reported results identify dataset size, training steps and evaluation split.

## 8. Success Metrics
For the reported experiment: 2,250 steps, 59,847 training characters, validation loss around 1.36, and a gradient-check worst relative error of 6.4e-08. These are historical experiment results, not guaranteed results for every corpus or configuration.

## 9. Risks / Limitations
The model is small and trained on a limited corpus; overfitting was observed. It should be presented as an educational implementation, not as a general-purpose assistant or production-grade LLM.

## 10. Release Checklist
- [ ] README with setup, training and generation instructions
- [ ] Requirements / environment file
- [ ] Dataset instructions and licensing notes (do not commit private or unlicensed corpora)
- [ ] Example configuration
- [ ] Tests and reproducibility details
- [ ] Sample outputs clearly labeled as examples
- [ ] Model/checkpoint licensing and size considerations
