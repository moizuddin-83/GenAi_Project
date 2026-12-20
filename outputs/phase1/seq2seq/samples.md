# Encoder-decoder TL;DR generator - qualitative sanity checks

Data: SciTLDR-A (abstract -> TL;DR). Test ROUGE-L **0.209** (first-sentence baseline 0.229).

## Example 1
**Abstract:** Incremental class learning involves sequentially learning classes in bursts of examples from the same class. This violates the assumptions that underlie  methods for training standard deep neural networks, and will cause them to suffer from catastrophic forgetting. Arguably, the best method for incremental class learning is iCaRL, but it requires storing  training examples for each class, making it challenging to scale. Here, we propose FearNet for incremental class learning. FearNet is a genera...

- reference TL;DR: FearNet is a memory efficient neural-network, inspired by memory formation in the mammalian brain, that is capable of incremental class learning without catastrophic forgetting.
- generated TL;DR: **we propose a new method for learning to solve the first - based on a new algorithm.**

## Example 2
**Abstract:** Multi-view learning can provide self-supervision when different views are available of the same data. Distributional hypothesis provides another form of useful self-supervision from adjacent sentences which are plentiful in large unlabelled corpora. Motivated by the asymmetry in the two hemispheres of the human brain as well as the observation that different learning architectures tend to emphasise different aspects of sentence meaning, we present two multi-view frameworks for learning sentence ...

- reference TL;DR: Multi-view learning improves unsupervised sentence representation learning
- generated TL;DR: **we propose a novel method for learning and propose a multi - learning algorithm for learning.**

## Example 3
**Abstract:** We show how discrete objects can be learnt in an unsupervised fashion from pixels, and how to perform reinforcement learning using this object representation.

 More precisely, we construct a differentiable mapping from an image to a discrete tabular list of objects, where each object consists of a differentiable position, feature vector, and scalar presence value that allows the representation to be learnt using an attention mechanism.

 Applying this mapping to Atari games, together with an in...

- reference TL;DR: We show how discrete objects can be learnt in an unsupervised fashion from pixels, and how to perform reinforcement learning using this object representation.
- generated TL;DR: **we propose a novel method for learning and propose a new method for unsupervised learning and show that can be used to improve the performance of the state of - art results.**

## Example 4
**Abstract:** Most recent gains in visual recognition have originated from the inclusion of attention mechanisms in deep convolutional networks (DCNs). Because these networks are optimized for object recognition, they learn where to attend using only a weak form of supervision derived from image class labels. Here, we demonstrate the benefit of using stronger supervisory signals by teaching DCNs to attend to image regions that humans deem important for object recognition. We first describe a large-scale onlin...

- reference TL;DR: A large-scale dataset for training attention models for object recognition leads to more accurate, interpretable, and human-like object recognition.
- generated TL;DR: **we propose a new approach to learn high - attention that can be used to improve the same same same.**

## Example 5
**Abstract:** In recent years, deep neural networks have demonstrated outstanding performancein many machine learning tasks. However, researchers have discovered that thesestate-of-the-art models are vulnerable to adversarial examples:  legitimate examples added by small perturbations which are unnoticeable to human eyes. Adversarial training, which augments the training data with adversarial examples duringthe training process,  is a well known defense to improve the robustness of themodel against adversaria...

- reference TL;DR: We proposed a time-efficient defense method against one-step and iterative adversarial attacks.
- generated TL;DR: **we propose a new adversarial training method for adversarial training and adversarial training, and adversarial attacks.**
