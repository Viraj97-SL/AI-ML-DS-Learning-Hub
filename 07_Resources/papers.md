# Essential Research Papers — Every Practitioner Should Know

> You don't need to read every paper. These are the landmark ones that shaped the field.
> Start with the abstracts. Come back to the math later.

**Difficulty:** Foundational | Intermediate | Advanced

---

## The "You Must Read These" List

### 1. Attention Is All You Need (2017)
**Authors:** Vaswani et al. (Google Brain)
**Link:** [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
**Why it matters:** Introduced the Transformer architecture. Every LLM (GPT, Claude, Gemini, Llama) is based on this. The most cited ML paper of the decade.
**Read when:** After understanding neural networks basics.

---

### 2. BERT: Pre-training of Deep Bidirectional Transformers (2018)
**Authors:** Devlin et al. (Google)
**Link:** [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
**Why it matters:** Showed that large-scale pre-training + fine-tuning dominates NLP. Sparked the transfer learning revolution.

---

### 3. Language Models are Few-Shot Learners (GPT-3) (2020)
**Authors:** Brown et al. (OpenAI)
**Link:** [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
**Why it matters:** Demonstrated emergent few-shot and zero-shot capabilities at scale. The paper that changed everything.

---

### 4. Training Language Models to Follow Instructions with Human Feedback (InstructGPT / RLHF) (2022)
**Authors:** Ouyang et al. (OpenAI)
**Link:** [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
**Why it matters:** Introduced RLHF for aligning LLMs to human intent. The technique behind ChatGPT.

---

### 5. Constitutional AI: Harmlessness from AI Feedback (2022)
**Authors:** Bai et al. (Anthropic)
**Link:** [arXiv:2212.08073](https://arxiv.org/abs/2212.08073)
**Why it matters:** Anthropic's approach to AI safety without human feedback for every step. Important for AI alignment.

---

### 6. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG) (2020)
**Authors:** Lewis et al. (Facebook AI)
**Link:** [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
**Why it matters:** Introduced RAG — the dominant architecture for grounding LLMs with external knowledge. Essential for AI Engineers.

---

### 7. LoRA: Low-Rank Adaptation of Large Language Models (2021)
**Authors:** Hu et al. (Microsoft)
**Link:** [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
**Why it matters:** Made LLM fine-tuning affordable. 99% of fine-tuning done today uses LoRA or its variants.

---

### 8. Scaling Laws for Neural Language Models (2020)
**Authors:** Kaplan et al. (OpenAI)
**Link:** [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
**Why it matters:** Showed that model performance scales predictably with compute, data, and parameters. Guides how companies train big models.

---

## Deep Learning Foundations

| Paper | Authors | Year | What It Introduced |
|-------|---------|------|-------------------|
| **ImageNet Classification with Deep CNNs (AlexNet)** | Krizhevsky et al. | 2012 | Modern CNNs, deep learning revival |
| **Batch Normalization** | Ioffe, Szegedy | 2015 | Training stability, faster convergence |
| **Deep Residual Learning (ResNet)** | He et al. (Microsoft) | 2015 | Skip connections, very deep networks |
| **Dropout** | Srivastava et al. | 2014 | Regularization technique |
| **Adam Optimizer** | Kingma, Ba | 2014 | Adaptive learning rate — the default optimizer |
| **GAN: Generative Adversarial Nets** | Goodfellow et al. | 2014 | Generative models, GANs |
| **LSTM** | Hochreiter, Schmidhuber | 1997 | Long-term memory in RNNs |

---

## Transformer & LLM Papers

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| Attention Is All You Need | 2017 | Transformer architecture |
| BERT | 2018 | Bidirectional pre-training |
| GPT-2 | 2019 | Language generation at scale |
| GPT-3 | 2020 | Few-shot learning |
| T5: Exploring Limits of Transfer Learning | 2020 | Text-to-text unified framework |
| Chinchilla | 2022 | Compute-optimal training (Hoffmann et al.) |
| LLaMA | 2023 | Open-source large language models |
| Llama 2 | 2023 | Open-source chat + code models |
| Mistral 7B | 2023 | Efficient small LLM |
| Gemini Technical Report | 2023 | Multimodal LLM at scale |
| Claude's Model Card | 2023 | AI safety and capabilities documentation |
| GPT-4 Technical Report | 2023 | Multimodal capabilities |

---

## NLP Papers

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| Word2Vec | 2013 | Word embeddings |
| GloVe | 2014 | Global word vectors |
| ELMo | 2018 | Contextual embeddings |
| Sentence-BERT | 2019 | Sentence embeddings |
| XLNet | 2019 | Permutation language modeling |
| RoBERTa | 2019 | Optimized BERT pre-training |
| BART | 2019 | Denoising auto-encoder for seq2seq |
| GPT-NeoX | 2022 | Open-source LLM (EleutherAI) |

---

## Computer Vision Papers

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| AlexNet | 2012 | Deep CNN for ImageNet |
| VGG | 2014 | Very deep convolutional networks |
| Inception (GoogLeNet) | 2014 | Efficient wide networks |
| ResNet | 2015 | Deep residual networks |
| DenseNet | 2016 | Dense connections |
| YOLO | 2016 | Real-time object detection |
| ViT: An Image is Worth 16x16 Words | 2020 | Vision Transformers |
| CLIP | 2021 | Connecting text and images |
| DALL-E | 2021 | Text-to-image generation |
| Stable Diffusion (LDM) | 2022 | Latent diffusion models |
| Segment Anything (SAM) | 2023 | Universal segmentation model |

---

## ML Theory & Algorithms

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| A Few Useful Things to Know About ML | Domingos | 2012 | Practical ML wisdom |
| XGBoost: A Scalable Tree Boosting System | Chen, Guestrin | 2016 | The tree boosting standard |
| Dropout | Srivastava et al. | 2014 | Regularization |
| Batch Normalization | Ioffe, Szegedy | 2015 | Training stability |
| Deep Q-Network (DQN) | Mnih et al. (DeepMind) | 2013 | Deep reinforcement learning |
| AlphaGo | Silver et al. (DeepMind) | 2016 | RL for complex games |
| Attention and Augmented RNNs | Olah, Carter | 2016 | Visualizing attention (distill.pub) |

---

## MLOps & Systems Papers

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| **Hidden Technical Debt in ML Systems** | Sculley et al. (Google) | 2015 | Why ML in production is hard |
| **Machine Learning: The High-Interest Credit Card of Technical Debt** | Google | 2014 | ML systems maintenance |
| **Lessons from Deploying ML** | Uber | 2018 | Real production ML challenges |
| **MLflow: A System for the Complete ML Lifecycle** | Zaharia et al. | 2018 | ML experiment tracking |
| **Kubeflow: A Composable, Portable, Scalable ML Stack** | Google | 2018 | ML on Kubernetes |
| **Continuous Delivery for ML** | Sato et al. | 2019 | MLOps CD/CT practices |

---

## AI Engineering & LLM Papers (2023-2025)

| Paper | Key Topic |
|-------|----------|
| **RAGAS: Automated Evaluation of RAG** | RAG evaluation metrics |
| **Self-RAG** | Selective retrieval for better RAG |
| **HyDE: Hypothetical Document Embeddings** | Better RAG retrieval |
| **ReAct: Synergizing Reasoning and Acting in LLMs** | Agent architecture |
| **Toolformer** | Teaching LLMs to use tools |
| **Gorilla: LLM Connected with Massive APIs** | Tool use |
| **LLM Powered Autonomous Agents** | Agent survey (Lilian Weng) |
| **Direct Preference Optimization (DPO)** | Alternative to RLHF |
| **QLoRA: Efficient Fine-Tuning of Quantized LLMs** | Efficient fine-tuning |
| **FlashAttention** | Efficient attention computation |
| **Mixtral of Experts** | Mixture of experts architecture |
| **Chain-of-Thought Prompting Elicits Reasoning** | CoT prompting |
| **Large Language Models are Zero-Shot Reasoners** | Let's think step by step |
| **SELF-REFINE: Iterative Refinement with Self-Feedback** | LLM self-improvement |

---

## 2025–2026: What to Add to Your Reading List

Each entry was checked on its arXiv (or journal) page in December 2026.

### Reasoning and RL Post-Training

| Paper | Date | Why read it |
|-------|------|-------------|
| [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) | Jan 2025 | RL alone elicits reasoning without human-written traces — the paper that opened up open-weight reasoning models |
| [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) | Apr 2025 | The sceptical counterpoint: RL improves hit rate but may not extend what the base model can solve. NeurIPS 2025 runner-up |
| [Nemotron-Cascade](https://arxiv.org/abs/2512.13607) | Dec 2025 | Domain-by-domain cascaded RL. NeurIPS 2026 Best Paper — [digest](../11_Recent_Topics/paper_digests/nemotron_cascade.md) |
| [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871) | Oct 2025 | A two-layer recursive model that beats far larger ones on puzzle reasoning |

### Agents

| Paper | Date | Why read it |
|-------|------|-------------|
| [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131) | Jun 2025 | Evolutionary search with an LLM coding agent and automatic evaluators |
| [LLMs Get Lost In Multi-Turn Conversation](https://arxiv.org/abs/2505.06120) | May 2025 | Reliability drops sharply from single-turn to multi-turn use. ICLR 2026 Outstanding Paper |

### Retrieval and Memory

| Paper | Date | Why read it |
|-------|------|-------------|
| [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038) | Aug 2025 | Embedding dimension caps which top-k sets are retrievable at all — the theory behind hybrid search |
| [Memory in the Age of AI Agents](https://arxiv.org/abs/2512.13564) | Dec 2025 | Survey organising agent memory by forms, functions and dynamics. Then read the [2026 memory digest](../11_Recent_Topics/paper_digests/agent_memory_2026.md) |

### Evaluation

| Paper | Date | Why read it |
|-------|------|-------------|
| [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499) | Mar 2025 | Introduces the task "time horizon" metric now quoted for every frontier model |
| [Artificial Hivemind: The Open-Ended Homogeneity of Language Models](https://arxiv.org/abs/2510.22954) | Oct 2025 | Models converge on the same answers, within and across vendors. NeurIPS 2025 Best Paper |
| Benchmark validity (four 2026 sources) | 2026 | See the [Benchmark Saturation digest](../11_Recent_Topics/paper_digests/benchmark_saturation_2026.md) |

### Architecture and Small Models

| Paper | Date | Why read it |
|-------|------|-------------|
| [Gated Attention for Large Language Models](https://arxiv.org/abs/2505.06708) | May 2025 | A sigmoid gate after attention improves training stability. NeurIPS 2025 Best Paper |
| [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) | Mar 2025 | Open multimodal models from 1B to 27B parameters with 128K context |

### Tabular and Time Series Foundation Models

| Paper | Date | Why read it |
|-------|------|-------------|
| [Accurate predictions on small data with a tabular foundation model](https://doi.org/10.1038/s41586-024-08328-6) (TabPFN v2) | Jan 2025, *Nature* | A pretrained transformer that rivals tuned gradient boosting on small tables — with no training |
| [TabPFN-2.5](https://arxiv.org/abs/2511.08667) | Nov 2025 | Scales the approach to 50,000 rows and 2,000 features |
| [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821) | Oct 2025 | Zero-shot forecasting with multivariate inputs and covariates |

### Interpretability and Memorisation

| Paper | Date | Why read it |
|-------|------|-------------|
| [Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496) | Jan 2025 | The field's roadmap, by many of its leading groups |
| [How much do language models memorize?](https://arxiv.org/abs/2505.24832) | May 2025 | Estimates model capacity at about 3.6 bits per parameter. ICML 2026 honourable mention |

### World Models

| Paper | Date | Why read it |
|-------|------|-------------|
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) | Jun 2025 | Self-supervised video world model used for zero-shot robot planning |
| [Training Agents Inside of Scalable World Models](https://arxiv.org/abs/2509.24527) (Dreamer 4) | Sep 2025 | Agents trained inside a learned world model |

### Award Lists

- [NeurIPS 2025 best papers](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)
- [ICLR 2026 outstanding papers](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/)
- [NeurIPS 2026 best papers](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/)

---

## How to Read Papers Effectively

### The 3-Pass Method
1. **Pass 1 (5 min):** Read title, abstract, section headers, figures/captions, conclusion
   - Goal: Understand what the paper claims and roughly how
2. **Pass 2 (30-60 min):** Read the introduction, results, and relevant methodology
   - Goal: Understand the key contributions and experiments
3. **Pass 3 (hours):** Read everything including the math
   - Goal: Be able to reproduce or critique the paper

### Tools for Paper Discovery
- [arXiv.org](https://arxiv.org) — Preprint server for all ML papers
- [Semantic Scholar](https://semanticscholar.org) — AI-powered paper search
- [Connected Papers](https://connectedpapers.com) — Visualize related paper graph
- [Alpha Signal](https://alphasignal.ai) — Curated top papers weekly
- [Hugging Face Papers](https://huggingface.co/papers) — Daily trending papers

---

*Back to: [Resources](.) | [Main README](../README.md)*
