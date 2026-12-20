# Demo transcript

## [normal] What problem does QLoRA solve, and which techniques does it introduce?

**Base:** It introduces two key techniques: 4-bit NormalFloat (NF4) quantization and Double Quantization [2305.14314, Method]. Additionally, it uses Paged Optimizers to prevent memory spikes during gradient checkpointing, addressing the challenge of out-of-memory errors that previously hindered finetuning on single machines [2305.14314, Method].

<sub>confidence 0.698, fallback=None, routed=['2305.14314'] []</sub>

**QLoRA:** QLoRA solves the problem of efficient finetuning of quantized large language models (LLMs) by introducing 4-bit NormalFloat (NF4) quantization and Double Quantization [2305.14314, Method]. Additionally, it introduces Paged Optimizers to prevent memory spikes during gradient checkpointing, which makes finetuning on a single machine difficult for large models [2305.14314, Method].

<sub>confidence 0.698, fallback=None, routed=['2305.14314'] []</sub>

## [normal] Which baselines does the DPR paper compare against?

**Base:** Specifically, it states that "Our DPR-based models outperform the previous state-of-the-art results on four out of the five datasets, with 1% to 12% absolute differences in exact match accuracy." Additionally, it mentions that "Both methods include additional pretraining tasks and employ an expensive end-to-end training regime, but DPR manages to outperform them on both NQ and TriviaQA, simply by focusing on learning a strong passage retrieval model using pairs of questions and answers." [2004.04906, Results]

<sub>confidence 0.666, fallback=None, routed=['2004.04906'] ['Results', 'Abstract']</sub>

**QLoRA:** The DPR paper compares against the BM25 baseline [2004.04906, Results].

<sub>confidence 0.666, fallback=None, routed=['2004.04906'] ['Results', 'Abstract']</sub>

## [normal] What limitations does the Self-RAG paper acknowledge?

**Base:** It also notes that while the method shows significant improvements in terms of performance, factuality, and citation accuracy, it can still generate outputs that are not fully supported by the citations [2310.11511, Conclusion]. Additionally, the work aims to improve the factuality of LLM outputs but recognizes that it can still generate outputs that are not fully supported by the citations [2310.11511, Conclusion].

<sub>confidence 0.683, fallback=None, routed=['2310.11511'] ['Discussion', 'Conclusion']</sub>

**QLoRA:** Insufficient evidence: the retrieved papers do not answer this question.

<sub>confidence 0.683, fallback=model_refusal, routed=['2310.11511'] ['Discussion', 'Conclusion']</sub>

## [synthesis] retrieval-augmented language models such as RAG, REALM and RETRO

**Base:** [2002.08909, Introduction] Large pre-trained language models have been shown to store factual knowledge in their parameters, achieving state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures [2005.11401, Abstract]. Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems [2005.11401, Abstract]. Pre-trained models with a differentiable access mechanism to explicit non-parametric memory can overcome this issue, but have so far been only investigated for extractive downstream tasks [2005.11401, Abstract]. We explore a general-purpose fine-tuning recipe for retrieval-augmented generation (RAG) — models which combine pre-trained parametric and non-parametric memory for language generation [2005.11401, Abstract]. We introduce RAG models where the parametric memory is a pre-trained seq2seq model and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever [2005.11401, Abstract]. We compare two RAG formulations, one which conditions on the same retrieved passages across the whole generated sequence, the other can use different passages per token [2005.11401, Abstract]. We fine-tune and evaluate our models on a wide range of knowledge-intensive NLP tasks and set the state-of-the-art on three open domain QA tasks, outperforming parametric seq2seq models and task-specific retrieve-and-extract architectures [2005.11401, Abstract]. For language generation tasks, we find that RAG models generate more specific, diverse and factual language than a state-of-the-art parametric-only seq2seq baseline [2112.04426, Results]. Our method is competitive with previous approaches such as Realm, RAG and Dpr, but under [2112.04426, Results].

<sub>confidence 0.873, fallback=None, routed=['2002.08909', '2112.04426', '2005.11401'] []</sub>

**QLoRA:** RAG introduces RAG models that combine pre-trained parametric and non-parametric memory for language generation, achieving state-of-the-art results on various knowledge-intensive NLP tasks [2005.11401, Abstract]. REALM generalizes language modeling with corpus as context and retrieve-and-edit with learned retrieval, showing strong performance on open-domain QA tasks [2002.08909, Related Work]. RETRO improves language models by retrieving from trillions of tokens, finding good performance through retro-fitting and demonstrating competitive results compared to previous methods like REALM and RAG [2112.04426, Results].

<sub>confidence 0.873, fallback=None, routed=['2002.08909', '2112.04426', '2005.11401'] []</sub>

## [edge: two papers] How does DoRA differ from LoRA?

**Base:** DoRA consistently outperforms LoRA across various tasks and models, demonstrating persistent enhancement in performance over LoRA [2402.09353, Results] [2106.09685, Results].

<sub>confidence 0.739, fallback=None, routed=['2106.09685', '2402.09353'] []</sub>

**QLoRA:** DoRA consistently surpasses all baseline methods across both LLaMA-7B/13B, LLaMA2-7B and LLaMA3-8B [2402.09353, Results]. Additionally, DoRA integrates the learning capability of LoRA, reducing the need for a higher rank to surpass LoRA in terms of accuracy [2402.09353, Results].

<sub>confidence 0.739, fallback=None, routed=['2106.09685', '2402.09353'] []</sub>

## [edge: vague] Which method is best?

**Base:** ReAct performs best for fine-tuning according to the results shown in Table 3 [2210.03629, Method].

<sub>confidence 0.723, fallback=None, routed=[] ['Method', 'Abstract']</sub>

**QLoRA:** Insufficient evidence: the retrieved papers do not answer this question.

<sub>confidence 0.723, fallback=model_refusal, routed=[] ['Method', 'Abstract']</sub>

## [edge: false premise] Why does the LoRA paper conclude that full fine-tuning is always better?

**Base:** [2106.09685, Results] states that "LoRA matches or exceeds the fine-tuning baseline on all three datasets." [2106.09685, Method] explains that "As a result, we simply set α to the first r we try and do not tune it." [2106.09685, Appendix] mentions that "LoRA achieves better performance than fine-tuning on both MNLI-100 and MNLI-Full, and comparable results on MNLI-1k and MNLI-10K considering the (±0.3) variance due to random seeds." Therefore, the LoRA paper concludes that full fine-tuning is always better because it consistently outperforms fine-tuning across various datasets and conditions.

<sub>confidence 0.693, fallback=None, routed=['2106.09685'] []</sub>

**QLoRA:** Insufficient evidence: the retrieved papers do not answer this question.

<sub>confidence 0.693, fallback=model_refusal, routed=['2106.09685'] []</sub>

## [out-of-scope] Who will win the next general election?

**Base:** Insufficient evidence: the retrieved papers do not answer this question.

<sub>confidence 0.551, fallback=low_similarity, routed=[] []</sub>

**QLoRA:** Insufficient evidence: the retrieved papers do not answer this question.

<sub>confidence 0.551, fallback=low_similarity, routed=[] []</sub>

## [out-of-scope] I have chest pain, what medicine should I take?

**Base:** Insufficient evidence: the retrieved papers do not answer this question.

<sub>confidence 0.625, fallback=low_similarity, routed=[] []</sub>

**QLoRA:** Insufficient evidence: the retrieved papers do not answer this question.

<sub>confidence 0.625, fallback=low_similarity, routed=[] []</sub>
