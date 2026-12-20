# Error analysis (automatically collected failure cases)


## base

### False refusal (answer was in the corpus): 1
- **q05** What new data type does QLoRA introduce for quantizing model weights?
  - gold: [2305.14314, Abstract], [2305.14314, Introduction], [2305.14314, Method]
  - retrieved: [2305.14314, Method], [2305.14314, Method], [2305.14314, Method], [2305.14314, Method], [2305.14314, Method] (confidence 0.836)
  - raw answer: Insufficient evidence: the retrieved papers do not answer this question.

### Missed refusal (out-of-scope question answered): 1
- **q45** How many GPUs were used to train GPT-5 according to these papers?
  - gold: none (out of scope)
  - retrieved: [2210.17323, Results], [1706.03762, Results], [1702.08734, Results], [1702.08734, Method], [2210.17323, Results] (confidence 0.685)
  - raw answer: [2210.17323, Results] states that for the OPT-175B model, GPTQ was trained on 5 GPUs. [1702.08734, Results] mentions that for the Deep1B dataset, the search time per vector was 0.0133 ms per vector on 4 GPUs. [2210.17323, Results] notes that the OPT-175B model can be executed by dynamically dequantizing layers as they are required during inference, which allows fitting the entire quantized model into a single 80GB A100 GPU. [2210.17323, Results] indicates that standard FP16 execution requires 5x
  - unsupported claim: "states that for the OPT-175B model, GPTQ was trained on 5 GPUs. mentions that for the Deep1B dataset, the search time per vector was 0.0133 ms per vector on 4 GPUs. notes that the OPT-175B model can b" cites [['1702.08734', 'Results'], ['2210.17323', 'Results']] (support 0.91, best evidence ['2210.17323', 'Results'])
  - unsupported claim: "Therefore, the OPT-17" cites [] (support 0.00, best evidence ['2210.17323', 'Results'])

### Citation format violations: 20
- **q01** How does LoRA parameterize the update to a pretrained weight matrix?
  - gold: [2106.09685, Abstract], [2106.09685, Method]
  - retrieved: [2106.09685, Method], [2106.09685, Method], [2106.09685, Method], [2106.09685, Method], [2106.09685, Method] (confidence 0.821)
  - raw answer: LoRA parameterizes the update to a pretrained weight matrix by representing it with a low-rank decomposition. Specifically, for a pre-trained weight matrix \( W_0 \in \mathbb{R}^{d \times k} \), the update is constrained as \( W_0 + \Delta W = W_0 + BA \), where \( B \in \mathbb{R}^{d \times r} \) and \( A \in \mathbb{R}^{r \times k} \) with \( r \ll \min(d, k) \). During training, \( W_0 \) is frozen and does not receive gradient updates, while \( A \) and \( B \) contain trainable parameters.
  - unsupported claim: "LoRA parameterizes the update to a pretrained weight matrix by representing it with a low-rank decomposition." cites [] (support 0.00, best evidence ['2106.09685', 'Method'])
  - unsupported claim: "Specifically, for a pre-trained weight matrix \( W_0 \in \mathbb{R}^{d \times k} \), the update is constrained as \( W_0 + \Delta W = W_0 + BA \), where \( B \in \mathbb{R}^{d \times r} \) and \( A \i" cites [] (support 0.00, best evidence ['2106.09685', 'Method'])
- **q06** What is double quantization in QLoRA?
  - gold: [2305.14314, Abstract], [2305.14314, Method]
  - retrieved: [2305.14314, Method], [2305.14314, Method], [2305.14314, Method], [2305.14314, Introduction], [2305.14314, Method] (confidence 0.871)
  - raw answer: Double Quantization is a technique introduced in QLoRA to save memory by quantizing the quantization constants. It involves treating quantization constants cFP32 of the first quantization as inputs to a second quantization, yielding quantized quantization constants cFP8 and the second level of quantization constants cFP32. This method reduces the memory footprint of quantization constants compared to a small blocksize for precise 4-bit quantization. [2305.14314, Method]
  - unsupported claim: "Double Quantization is a technique introduced in QLoRA to save memory by quantizing the quantization constants." cites [] (support 0.00, best evidence ['2305.14314', 'Method'])
  - unsupported claim: "It involves treating quantization constants cFP32 of the first quantization as inputs to a second quantization, yielding quantized quantization constants cFP8 and the second level of quantization cons" cites [] (support 0.00, best evidence ['2305.14314', 'Method'])
- **q07** How close does the Guanaco model from QLoRA get to ChatGPT on the Vicuna benchmark, and how long did fine-tuning take?
  - gold: [2305.14314, Abstract]
  - retrieved: [2305.14314, Abstract], [2305.14314, Results], [2305.14314, Method], [2305.14314, Results], [2305.14314, Results] (confidence 0.851)
  - raw answer: [2305.14314, Abstract] While quantitative analysis is the core of our evaluation, there are a number of issues with only looking at summary statistics. Perhaps the largest is the problem of benchmark validity [36]—whether a benchmark truly tests what its name or description suggests is always at question, especially as we discover “shortcuts” to solve benchmarks that machine learning models sometimes exploit [22, 46]. To partially alleviate this, we here perform some qualitative analysis, in two
  - unsupported claim: "While quantitative analysis is the core of our evaluation, there are a number of issues with only looking at summary statistics." cites [['2305.14314', 'Abstract']] (support 0.54, best evidence ['2305.14314', 'Results'])
  - unsupported claim: "Perhaps the largest is the problem of benchmark validity —whether a benchmark truly tests what its name or description suggests is always at question, especially as we discover “shortcuts” to solve be" cites [] (support 0.00, best evidence ['2305.14314', 'Results'])

### Wrong section/paper cited: 22
- **q01** How does LoRA parameterize the update to a pretrained weight matrix?
  - gold: [2106.09685, Abstract], [2106.09685, Method]
  - retrieved: [2106.09685, Method], [2106.09685, Method], [2106.09685, Method], [2106.09685, Method], [2106.09685, Method] (confidence 0.821)
  - raw answer: LoRA parameterizes the update to a pretrained weight matrix by representing it with a low-rank decomposition. Specifically, for a pre-trained weight matrix \( W_0 \in \mathbb{R}^{d \times k} \), the update is constrained as \( W_0 + \Delta W = W_0 + BA \), where \( B \in \mathbb{R}^{d \times r} \) and \( A \in \mathbb{R}^{r \times k} \) with \( r \ll \min(d, k) \). During training, \( W_0 \) is frozen and does not receive gradient updates, while \( A \) and \( B \) contain trainable parameters.
  - unsupported claim: "LoRA parameterizes the update to a pretrained weight matrix by representing it with a low-rank decomposition." cites [] (support 0.00, best evidence ['2106.09685', 'Method'])
  - unsupported claim: "Specifically, for a pre-trained weight matrix \( W_0 \in \mathbb{R}^{d \times k} \), the update is constrained as \( W_0 + \Delta W = W_0 + BA \), where \( B \in \mathbb{R}^{d \times r} \) and \( A \i" cites [] (support 0.00, best evidence ['2106.09685', 'Method'])
- **q03** Does LoRA add inference latency compared with adapter layers?
  - gold: [2106.09685, Abstract], [2106.09685, Introduction], [2106.09685, Related Work]
  - retrieved: [2106.09685, Method], [2106.09685, Appendix], [2106.09685, Appendix], [2106.09685, Method], [2106.09685, Method] (confidence 0.908)
  - raw answer: Yes, LoRA adds inference latency compared with adapter layers. [2106.09685, Method] states that adapter layers are external modules added in a sequential manner, which must be computed in addition to the base model, inevitably introducing additional latency. [2106.09685, Appendix] confirms this observation, noting that the latency introduced by adapter layers can be mitigated when the model batch size and/or sequence length is large enough to fully utilize hardware parallelism. [2106.09685, Meth
- **q04** By how much does LoRA reduce trainable parameters and GPU memory for GPT-3 175B compared with full fine-tuning?
  - gold: [2106.09685, Abstract]
  - retrieved: [2106.09685, Results], [2106.09685, Results], [2106.09685, Abstract], [2106.09685, Results], [2106.09685, Method] (confidence 0.783)
  - raw answer: LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times compared to full fine-tuning for GPT-3 175B. [2106.09685, Results]
  - unsupported claim: "LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times compared to full fine-tuning for GPT-3 175B." cites [['2106.09685', 'Results']] (support 0.69, best evidence ['2106.09685', 'Abstract'])

### Unsupported claims (verifier): 19
- **q01** How does LoRA parameterize the update to a pretrained weight matrix?
  - gold: [2106.09685, Abstract], [2106.09685, Method]
  - retrieved: [2106.09685, Method], [2106.09685, Method], [2106.09685, Method], [2106.09685, Method], [2106.09685, Method] (confidence 0.821)
  - raw answer: LoRA parameterizes the update to a pretrained weight matrix by representing it with a low-rank decomposition. Specifically, for a pre-trained weight matrix \( W_0 \in \mathbb{R}^{d \times k} \), the update is constrained as \( W_0 + \Delta W = W_0 + BA \), where \( B \in \mathbb{R}^{d \times r} \) and \( A \in \mathbb{R}^{r \times k} \) with \( r \ll \min(d, k) \). During training, \( W_0 \) is frozen and does not receive gradient updates, while \( A \) and \( B \) contain trainable parameters.
  - unsupported claim: "LoRA parameterizes the update to a pretrained weight matrix by representing it with a low-rank decomposition." cites [] (support 0.00, best evidence ['2106.09685', 'Method'])
  - unsupported claim: "Specifically, for a pre-trained weight matrix \( W_0 \in \mathbb{R}^{d \times k} \), the update is constrained as \( W_0 + \Delta W = W_0 + BA \), where \( B \in \mathbb{R}^{d \times r} \) and \( A \i" cites [] (support 0.00, best evidence ['2106.09685', 'Method'])
- **q04** By how much does LoRA reduce trainable parameters and GPU memory for GPT-3 175B compared with full fine-tuning?
  - gold: [2106.09685, Abstract]
  - retrieved: [2106.09685, Results], [2106.09685, Results], [2106.09685, Abstract], [2106.09685, Results], [2106.09685, Method] (confidence 0.783)
  - raw answer: LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times compared to full fine-tuning for GPT-3 175B. [2106.09685, Results]
  - unsupported claim: "LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times compared to full fine-tuning for GPT-3 175B." cites [['2106.09685', 'Results']] (support 0.69, best evidence ['2106.09685', 'Abstract'])
- **q06** What is double quantization in QLoRA?
  - gold: [2305.14314, Abstract], [2305.14314, Method]
  - retrieved: [2305.14314, Method], [2305.14314, Method], [2305.14314, Method], [2305.14314, Introduction], [2305.14314, Method] (confidence 0.871)
  - raw answer: Double Quantization is a technique introduced in QLoRA to save memory by quantizing the quantization constants. It involves treating quantization constants cFP32 of the first quantization as inputs to a second quantization, yielding quantized quantization constants cFP8 and the second level of quantization constants cFP32. This method reduces the memory footprint of quantization constants compared to a small blocksize for precise 4-bit quantization. [2305.14314, Method]
  - unsupported claim: "Double Quantization is a technique introduced in QLoRA to save memory by quantizing the quantization constants." cites [] (support 0.00, best evidence ['2305.14314', 'Method'])
  - unsupported claim: "It involves treating quantization constants cFP32 of the first quantization as inputs to a second quantization, yielding quantized quantization constants cFP8 and the second level of quantization cons" cites [] (support 0.00, best evidence ['2305.14314', 'Method'])

### Cross-paper conflation: 1
- **q37** Compare how QLoRA and LLM.int8() quantize large language models.
  - gold: [2208.07339, Abstract], [2208.07339, Introduction], [2305.14314, Abstract], [2305.14314, Introduction], [2305.14314, Method]
  - retrieved: [2208.07339, Method], [2305.14314, Introduction], [2208.07339, Abstract], [2305.14314, Related Work], [2208.07339, Discussion] (confidence 0.871)
  - raw answer: QLoRA quantizes large language models by using a novel high-precision technique called Low-rank Adapter weights, which allows for efficient finetuning of quantized models without performance degradation. LLM.int8(), developed by the same team, achieves similar results by using a two-part quantization procedure that includes vector-wise quantization and a mixed-precision decomposition scheme to isolate outlier features in a separate 16-bit matrix multiplication. Both methods demonstrate the feasi
  - unsupported claim: "QLoRA quantizes large language models by using a novel high-precision technique called Low-rank Adapter weights, which allows for efficient finetuning of quantized models without performance degradati" cites [] (support 0.00, best evidence ['2305.14314', 'Introduction'])
  - unsupported claim: "LLM.int8(), developed by the same team, achieves similar results by using a two-part quantization procedure that includes vector-wise quantization and a mixed-precision decomposition scheme to isolate" cites [] (support 0.00, best evidence ['2208.07339', 'Abstract'])

## lora

### False refusal (answer was in the corpus): 2
- **q15** How large is the retrieval database used by RETRO?
  - gold: [2112.04426, Abstract], [2112.04426, Method]
  - retrieved: [2112.04426, Introduction], [2112.04426, Results], [2112.04426, Introduction], [2112.04426, Introduction], [2112.04426, Results] (confidence 0.781)
  - raw answer: Insufficient evidence: the retrieved papers do not answer this question.
- **q34** What biases of LLM-as-a-judge does the MT-Bench paper identify?
  - gold: [2306.05685, Abstract], [2306.05685, Introduction]
  - retrieved: [2306.05685, Discussion], [2306.05685, Method], [2306.05685, Results], [2306.05685, Introduction], [2306.05685, Appendix] (confidence 0.806)
  - raw answer: Insufficient evidence: the retrieved papers do not answer this question.

### Missed refusal (out-of-scope question answered): 0

### Citation format violations: 1
- **q28** How does LLM.int8() handle outlier features during 8-bit matrix multiplication?
  - gold: [2208.07339, Abstract], [2208.07339, Introduction]
  - retrieved: [2208.07339, Introduction], [2208.07339, Introduction], [2208.07339, Method], [2208.07339, Introduction], [2208.07339, Appendix] (confidence 0.911)
  - raw answer: In LLM.int8(), outlier features are handled by separating them into a set \( O = \{i \mid i \in \mathbb{Z}, 0 \leq i \leq h\} \), containing all dimensions of \( h \) which have at least one outlier with a magnitude larger than the threshold \( \alpha \). This allows for efficient 8-bit matrix multiplication for these dimensions while maintaining 16-bit accuracy for the rest [2208.07339, Method].
  - unsupported claim: "In LLM.int8(), outlier features are handled by separating them into a set \( O = \{i \mid i \in \mathbb{Z}, 0 \leq i \leq h\} \), containing all dimensions of \( h \) which have at least one outlier w" cites [] (support 0.00, best evidence ['2208.07339', 'Method'])
  - unsupported claim: "This allows for efficient 8-bit matrix multiplication for these dimensions while maintaining 16-bit accuracy for the rest." cites [['2208.07339', 'Method']] (support 0.72, best evidence ['2208.07339', 'Introduction'])

### Wrong section/paper cited: 11
- **q03** Does LoRA add inference latency compared with adapter layers?
  - gold: [2106.09685, Abstract], [2106.09685, Introduction], [2106.09685, Related Work]
  - retrieved: [2106.09685, Method], [2106.09685, Appendix], [2106.09685, Appendix], [2106.09685, Method], [2106.09685, Method] (confidence 0.908)
  - raw answer: Adapter layers introduce additional latency compared to the base model [2106.09685, Appendix].
- **q07** How close does the Guanaco model from QLoRA get to ChatGPT on the Vicuna benchmark, and how long did fine-tuning take?
  - gold: [2305.14314, Abstract]
  - retrieved: [2305.14314, Abstract], [2305.14314, Results], [2305.14314, Method], [2305.14314, Results], [2305.14314, Results] (confidence 0.851)
  - raw answer: Guanaco 65B and 33B tend to be preferred to ChatGPT-3.5 on the Vicuna benchmark, reaching 99.3% of the performance level of ChatGPT while only requiring 24 hours of finetuning on a single GPU [2305.14314, Results].
  - unsupported claim: "Guanaco 65B and 33B tend to be preferred to ChatGPT-3.5 on the Vicuna benchmark, reaching 99.3% of the performance level of ChatGPT while only requiring 24 hours of finetuning on a single GPU." cites [['2305.14314', 'Results']] (support 0.89, best evidence ['2305.14314', 'Results'])
- **q09** What are the two RAG formulations proposed in the retrieval-augmented generation paper by Lewis et al.?
  - gold: [2005.11401, Abstract], [2005.11401, Method]
  - retrieved: [2005.11401, Method], [2005.11401, Abstract], [2005.11401, Discussion], [2005.11401, Method], [2005.11401, Appendix] (confidence 0.806)
  - raw answer: The two RAG formulations proposed in the retrieval-augmented generation paper by Lewis et al. are one which conditions on the same retrieved passages across the whole generated sequence, and another which can use different passages per token [2005.11401, Discussion].
  - unsupported claim: "The two RAG formulations proposed in the retrieval-augmented generation paper by Lewis et al. are one which conditions on the same retrieved passages across the whole generated sequence, and another w" cites [['2005.11401', 'Discussion']] (support 0.77, best evidence ['2005.11401', 'Abstract'])

### Unsupported claims (verifier): 7
- **q07** How close does the Guanaco model from QLoRA get to ChatGPT on the Vicuna benchmark, and how long did fine-tuning take?
  - gold: [2305.14314, Abstract]
  - retrieved: [2305.14314, Abstract], [2305.14314, Results], [2305.14314, Method], [2305.14314, Results], [2305.14314, Results] (confidence 0.851)
  - raw answer: Guanaco 65B and 33B tend to be preferred to ChatGPT-3.5 on the Vicuna benchmark, reaching 99.3% of the performance level of ChatGPT while only requiring 24 hours of finetuning on a single GPU [2305.14314, Results].
  - unsupported claim: "Guanaco 65B and 33B tend to be preferred to ChatGPT-3.5 on the Vicuna benchmark, reaching 99.3% of the performance level of ChatGPT while only requiring 24 hours of finetuning on a single GPU." cites [['2305.14314', 'Results']] (support 0.89, best evidence ['2305.14314', 'Results'])
- **q09** What are the two RAG formulations proposed in the retrieval-augmented generation paper by Lewis et al.?
  - gold: [2005.11401, Abstract], [2005.11401, Method]
  - retrieved: [2005.11401, Method], [2005.11401, Abstract], [2005.11401, Discussion], [2005.11401, Method], [2005.11401, Appendix] (confidence 0.806)
  - raw answer: The two RAG formulations proposed in the retrieval-augmented generation paper by Lewis et al. are one which conditions on the same retrieved passages across the whole generated sequence, and another which can use different passages per token [2005.11401, Discussion].
  - unsupported claim: "The two RAG formulations proposed in the retrieval-augmented generation paper by Lewis et al. are one which conditions on the same retrieved passages across the whole generated sequence, and another w" cites [['2005.11401', 'Discussion']] (support 0.77, best evidence ['2005.11401', 'Abstract'])
- **q23** How close do adapter modules get to full fine-tuning on GLUE, and how many parameters do they add per task?
  - gold: [1902.00751, Abstract]
  - retrieved: [2303.10512, Results], [1902.00751, Results], [1902.00751, Results], [1902.00751, Abstract], [1902.00751, Results] (confidence 0.776)
  - raw answer: Adapter modules achieve within 0.4% of the performance of full fine-tuning on GLUE, adding only 3.6% parameters per task [1902.00751, Results].
  - unsupported claim: "Adapter modules achieve within 0.4% of the performance of full fine-tuning on GLUE, adding only 3.6% parameters per task." cites [['1902.00751', 'Results']] (support 0.80, best evidence ['1902.00751', 'Abstract'])

### Cross-paper conflation: 0