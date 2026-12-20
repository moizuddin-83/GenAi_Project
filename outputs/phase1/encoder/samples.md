# Encoder-only classifier - qualitative sanity checks

Test accuracy **0.833**, macro-F1 **0.830** (majority-class baseline 0.348).

## Example 1 (held-out test abstract)
> Contrastive Language-Image Pre-training (CLIP) compares L2-normalized features, discarding their pre-normalized norms from cross-modal matching. These discarded norms, however, may still be informative; we observe that retrieval failures anchored by low-norm images tend to drift toward weakly related captions, whereas those anchored by high-norm images still describe similar scenes. As a modeling ...

- true: **NLP**  predicted: **CV** (WRONG)  - probabilities: NLP=0.01, CV=0.96, ML=0.04

## Example 2 (held-out test abstract)
> The growing use of large language models to create social media content highlights the need for machine-generated text detectors that remain effective across varying distributions. However, existing training-based detectors often struggle to generalize beyond their training distribution, with substantial performance drops under distribution shift. To address this limitation, we propose DR-Detect, ...

- true: **NLP**  predicted: **ML** (WRONG)  - probabilities: NLP=0.03, CV=0.34, ML=0.63

## Example 3 (held-out test abstract)
> Deployment of streaming vision-language models (VLMs), especially on edge devices, is constrained by strict memory, power, and latency budgets. Processing videos at a fixed frame rate is computationally inefficient, particularly for videos with long static periods and brief task-relevant events. Prior work has shown that the optimal frame rate is highly task-dependent: denser sampling can capture ...

- true: **CV**  predicted: **CV** (correct)  - probabilities: NLP=0.00, CV=0.97, ML=0.03

## Example 4 (held-out test abstract)
> We study the first-order convergence problem for local minimax points posed by Chae, Kim, and Kim (2023). For payoffs with locally Lipschitz gradients, we construct a deterministic gradient method that needs no Lipschitz bound. Whenever its reported sequence converges, the limit is a local minimax point, and every local minimax point is attained by starting there. A solution isolated among station...

- true: **ML**  predicted: **ML** (correct)  - probabilities: NLP=0.00, CV=0.02, ML=0.97

## Example 5 (hand-written input)
> We propose a convolutional backbone with deformable attention that improves object detection and instance segmentation on COCO while running in real time on images and video.

- true: **CV**  predicted: **CV** (correct)  - probabilities: NLP=0.01, CV=0.98, ML=0.02

## Example 6 (hand-written input)
> We fine-tune a large language model on multilingual instruction data and evaluate machine translation, question answering and summarization across twenty languages, improving BLEU and ROUGE.

- true: **NLP**  predicted: **NLP** (correct)  - probabilities: NLP=0.99, CV=0.01, ML=0.01

## Example 7 (hand-written input)
> We prove convergence guarantees for stochastic gradient descent with adaptive step sizes on non-convex objectives and derive generalization bounds for overparameterized neural networks.

- true: **ML**  predicted: **ML** (correct)  - probabilities: NLP=0.03, CV=0.00, ML=0.96
