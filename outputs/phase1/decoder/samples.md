# Decoder-only LM - qualitative sanity checks

Test perplexity **161.8** (a uniform guess over the vocabulary would be 12000).

## Prompt 1: `in this paper, we propose`
- top-5 next tokens: 'a' 0.67, 'an' 0.10, 'to' 0.05, 'the' 0.02, '<unk>' 0.02
- greedy (repetition penalty 1.3): in this paper, we propose a novel approach to learn the problem of deep learning. our method is able to be used for training data augmentation and can be trained on the dataset. we show that the proposed algorithm can be applied
- sampled (T=0.8, top-k=40): in this paper, we propose a novel approach to make the need to solve reinforcement learning for learning. we introduce a simple method to learn a new learning to improve the problem of natural language. existing reinforcement learning algorithms learn in an adversarial

## Prompt 2: `large language models`
- top-5 next tokens: '(' 0.33, 'are' 0.09, 'have' 0.06, 'can' 0.04, 'for' 0.03
- greedy (repetition penalty 1.3): large language models (llms) have been shown to be used in the most of a variety of tasks. however, existing methods typically rely on natural language modeling and often lack of agents that are not only when they do
- sampled (T=0.8, top-k=40): large language models can model knowledge to a task - specific answer model using a natural language model, but they can be used to provide a training model to learn a large language model. in this paper, we propose

## Prompt 3: `we evaluate our method on`
- top-5 next tokens: 'the' 0.16, 'a' 0.15, 'two' 0.03, 'several' 0.02, 'deep' 0.02
- greedy (repetition penalty 1.3): we evaluate our method on the of a variety of tasks. in this paper, we propose an approach to learn a novel task for learning and show that it is able to be used as well - specific knowledge from data.
- sampled (T=0.8, top-k=40): we evaluate our method on which we show that a high - dimensional generative model trained using image data from a set of the corresponding image and the data, that it can be trained using a large variety of tasks. however

## Prompt 4: `convolutional neural networks`
- top-5 next tokens: '(' 0.42, 'have' 0.10, 'are' 0.09, 'to' 0.03, 'can' 0.03
- greedy (repetition penalty 1.3): convolutional neural networks (cnns) have been shown to be used in the most of deep learning models. however, existing methods are often limited by a wide range of tasks such as well - dimensional data and can be easily
- sampled (T=0.8, top-k=40): convolutional neural networks (gans) are increasingly used to train neural networks with the high - dimensional image - dimensional representations. we provide the use of deep learning. we provide a novel variant of neural network (e. g
