---
id: MjAyNS0x
title: Alibaba Releases Qwen4-35B-A3B Multimodal MoE
date: '2026-12-01T05:44:39.731046Z'
description: >-
  **Alibaba** launched **Qwen4-35B-A3B**, a native multimodal Mixture of Experts
  (MoE) model with **35B total** and **3B active parameters**, featuring a
  **1M-token native context**. It outperforms dense Qwen3.8-27B and matches
  Qwen3.8-Flash-Next at about one-third the size. The model uses **Gated
  DeltaNet** and **Qwen Sparse Attention** architectures with **256 experts**.
  Independent evaluations show it scores **25 on the Intelligence Index**,
  leading models under 150B parameters, with significant gains on benchmarks and
  cost efficiency. It supports various runtimes including **vLLM**,
  **transformers**, and **llama.cpp**, and offers quantization options for lower
  memory use. Pricing details and performance metrics highlight its competitive
  edge in speed and cost.
companies:
  - alibaba
  - hugging-face
  - ollama
  - vllm-project
models:
  - qwen4-35b-a3b
  - qwen3.8-27b
  - qwen3.8-flash-next
topics:
  - multimodality
  - mixture-of-experts
  - model-performance
  - quantization
  - fine-tuning
  - model-deployment
  - reinforcement-learning
  - speculative-decoding
  - model-architecture
people:
  - rasbt
  - ben_burtenshaw
  - danielhanchen
  - mervenoyann
  - kimmonismus
  - layton_gott
  - norpadon
  - yb2698
---


**a quiet day.**

> AI News for 12/1/2026-12/1/2026. We checked 12 subreddits, [544 Twitters](https://twitter.com/i/lists/1585430245762441216) and no further Discords. [AINews' website](https://news.smol.ai/) lets you search all past issues. As a reminder, [AINews is now a section of Latent Space](https://www.latent.space/p/2026). You can [opt in/out](https://support.substack.com/hc/en-us/articles/8914938285204-How-do-I-subscribe-to-or-unsubscribe-from-a-section-on-Substack) of email frequencies!




---

# AI Twitter Recap


**Qwen4-35B-A3B: Open-Weight Launch and Day-0 Ecosystem**

- **Release**: Alibaba released [Qwen4-35B-A3B](https://x.com/Alibaba_Qwen/status/2128672205282435077) under Apache 2.0. It is a native multimodal MoE with 35B total and 3B active parameters and a 1M-token native context. Alibaba says it beats dense Qwen3.8-27B and matches Qwen3.8-Flash-Next at roughly one-third the size.
  - **Architecture**: Gated DeltaNet runs in 30 of 40 layers and Qwen Sparse Attention in the other 10 ([@rasbt](https://x.com/rasbt/status/2128877203689521377)). The MoE uses 256 experts with 8 active per token ([@ben_burtenshaw](https://x.com/ben_burtenshaw/status/2128678178571100305)).
  - **True size**: Artificial Analysis counts a 20B n-gram embedding plus a 2B MTP module, for 57B parameters in total ([AA](https://x.com/ArtificialAnlys/status/2128682939198374000)). That makes it roughly twice as large on disk as Inkling 2 Mini ([@teortaxesTex](https://x.com/teortaxesTex/status/2128690108337688584)).
  - **Pricing**: Alibaba Cloud charges $0.06 per 1M input tokens and $0.003 per 1M cache-hit tokens. Output is $0.36 per 1M according to AA, while [Arena](https://x.com/arena/status/2128919833559654436) cites $0.48.
- **Independent evals**: AA scores it 25 on the Intelligence Index, which it calls the best result under 150B total and under 5B active parameters. That is 5 points ahead of Inkling 2 Mini, Nanbeige4.3-33B and Qwen3.8-27B.
  - **Gains and regressions**: The model gains 16 points on Terminal-Bench 4.1 and 10 on CritPt v2. HLE-Diamond falls 4 points.
  - **Cost**: It costs $0.55 per task, about 6x less than Qwen3.8-27B.
  - **Agent Arena**: It ranks #11 among open models and #46 overall with 1087 points. That matches Qwen3.8-Max (1088) at $0.10 vs $1.67 median cost per task ([Arena](https://x.com/arena/status/2128919818762121567)).
  - **Qwen's own comparison**: Alibaba reports 61.8 vs 58.7 for Qwen3.8-Flash-Next on DeepSWE, though the new model still trails Flash-Next on Terminal-Bench ([@kimmonismus](https://x.com/kimmonismus/status/2128740134677835801)).
  - **Social claim**: A widely shared post called it "Opus 4.8-level" ([@Layton_Gott](https://x.com/Layton_Gott/status/2128706219540201716)). This is an unverified opinion.
- **Local performance**: On a DGX Spark with llama.cpp at Q4_K_M, it generated about 55 tok/s vs 11.5 for Qwen3.8-27B (4.8x) and processed prompts 2.5x faster.
  - **Memory**: Peak RAM was 32.5 GB vs 20.2 GB ([@rasbt](https://x.com/rasbt/status/2128877203689521377)). Most of the extra ~12 GB is the n-gram table, which llama.cpp's lazy mode can push to SSD ([follow-up](https://x.com/rasbt/status/2128927958647926911)).
  - **Speculative decoding**: MTP works best with 2 draft tokens on the Spark (~34% speedup) and 3 on M5 silicon ([@mervenoyann](https://x.com/mervenoyann/status/2128943742493053132)).
- **Day-0 serving support**:
  - **vLLM**: Validated on single B300, GB200 and H200 GPUs, plus AMD MI355X with MXFP4 experts. The n-gram table lives in host RAM ([vLLM](https://x.com/vllm_project/status/2128687210992181617)).
  - **RL rollouts**: A SkyRL + vLLM + Megatron stack produced bitwise-identical rollout and trainer logprobs, with 0 mismatches out of 682,536 across 10 DAPO steps.
  - **Other runtimes**: Support also shipped for transformers, llama.cpp and oMLX ([Hugging Face](https://x.com/huggingface/status/2128682577812914188)) and Ollama ([Ollama](https://x.com/ollama/status/2128693037203419444)).
  - **Fine-tuning**: TRL supports SFT, DPO, GRPO and distillation for the new architecture ([TRL](https://x.com/avillanovamoral/status/2128773274012143691)).
- **Quantization and adaptation**:
  - **Unsloth**: GGUFs run in 18 GB of RAM ([Unsloth](https://x.com/UnslothAI/status/2128672937003917660)). UD-Q4_K_XL scores 95.0% vs 95.3% for BF16 on a 300-question mix ([@danielhanchen](https://x.com/danielhanchen/status/2128743183828107738)).
  - **12 GB variant**: A 12 GB VRAM quant is available for vLLM ([@norpadon](https://x.com/norpadon/status/2128690820710842619)).
  - **Harness adapters**: HF is training adapters for Pi, Hermes, OpenCode, OMP and Codex on its harder UltraTerminal-Hard RL environments ([@yb2698](https://x.com/yb2698/status/2128821591211679769)).
  - **Cyber recipe**: HF published an open RL recipe for defensive cyber tasks on 2× H200 ([@ben_burtenshaw](https://x.com/ben_burtenshaw/status/2128866928173466031)).

**New Models and Developer Platforms**

- **MiniMax M4**: The new flagship is a 2.74T-total, 66B-active MoE that uses sparse attention in all 68 attention layers.
  - **Claimed results**: It scores 47 on the AA Intelligence Index, tying Kimi K3.1 Pro at $1.74 vs $3.68 per task. Terminal-Bench 4.1 rose from 2% to 56% ([AA](https://x.com/ArtificialAnlys/status/2128949346867843393)).
  - **Weights**: Closed at launch. MiniMax plans a release after internal and third-party safety evaluations.
  - **Pricing**: $0.80 input, $0.05 cached input and $3.10 output per 1M tokens.
  - **Hardware**: MiniMax reports 1,589 tok/s per Huawei Ascend 950DT chip at 100 tok/s per user, benchmarked against InferenceX NVIDIA baselines ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2128614649809498580)).
  - **Design**: In MSA2, 128 query heads share one KV head and attention reads only 2,048 selected tokens. Cold KV is offloaded to SSD, and MoE weights are native FP4 ([@gao_wenyao](https://x.com/gao_wenyao/status/2128617025769758993)). Each 16-token 8-bit KV block fits exactly in one 4 KiB SSD page ([MiniMax](https://x.com/MiniMax_AI/status/2128626443060166691)).
  - **Disclosure gap**: MiniMax, Kimi and Zhipu have stopped reporting total pretraining tokens, which drew criticism ([@teortaxesTex](https://x.com/teortaxesTex/status/2128619170652975168)).
- **GLM-5.4**: The model is a 750B Loop Transformer with image and video input. It scores 42 on the AA Intelligence Index, up from 32 ([AA](https://x.com/ArtificialAnlys/status/2128925339179221033)).
  - **Hallucination**: The hallucination rate fell from 39% to 12%, largely because the answer rate dropped from 60% to 36%.
  - **Pricing and weights**: It costs $1.40/$4.40 per 1M input/output tokens, and the weights are closed.
- **Gemini 4 Neon**: Neon is rolling out globally in AI Mode in Search for Pro and Ultra subscribers ([Google](https://x.com/Google/status/2128672364518887798)).
  - **Usage**: Perplexity reports 1.11T cumulative tokens served in two weeks and a daily record of 156.81B ([@AravSrinivas](https://x.com/AravSrinivas/status/2128727663288426797)).
  - **API**: The Gemini API added mid-conversation `system_input` steps, which can swap instructions or tools while earlier turns stay cached ([@_philschmid](https://x.com/_philschmid/status/2128766079128473762)).
- **Amazon Ergo 1.0**: The open-weight model has 1.1T total parameters, 55B active and 1M context ([SkyPilot](https://x.com/skypilot_org/status/2128897129431363642)).
  - **Comparison**: Surge finds Inkling 2 Small still beats it on 8 of 12 benchmarks ([Surge](https://x.com/HelloSurgeAI/status/2128645663265366298)).
  - **Adoption**: OpenRouter says Ergo had the best first three days of any American open-weight model launched in 2026 ([OpenRouter](https://x.com/OpenRouter/status/2128844311580303532)).
- **Other releases**:
  - **Black Forest Labs FLUNG 8B**: A continuous language flow model trained from scratch on about 1T tokens. It drafts 128-token blocks in parallel ([BFL](https://x.com/adnenabdessaied/status/2128888838395461903)).
  - **FLUX 3.1 Image**: BFL's new image model generates and edits in under 3 seconds ([@robrombach](https://x.com/robrombach/status/2128832268504326586)).
  - **Amazon FAR-1**: A 62B fully discrete omni model for robot perception ([@largelymfs](https://x.com/largelymfs/status/2128933026751266849)).
  - **Salesforce SOV-Omni-1-Mini**: An Apache-2.0 open voice model ([@Benioff](https://x.com/Benioff/status/2128673280483852751)).
  - **Juice-1**: A "design taste" model that its developer says beats frontier models on its own benchmark ([@skirano](https://x.com/skirano/status/2128907172826288167)).
- **Anthropic developer tooling**: The Anthropic Terraform provider is now in public beta. It manages Managed Agents, workspaces, vaults, skills and Workload Identity Federation as code ([ClaudeDevs](https://x.com/ClaudeDevs/status/2128621163396088106), [details](https://x.com/ClaudeDevs/status/2128621165103186256)).

**Lab Transparency, Pacing and Eval Integrity**

- **Anthropic compute disclosure**: Most Claude models released this year, including frontier ones, used less than 1e26 training FLOPs ([@Sam_McCandlish](https://x.com/Sam_McCandlish/status/2128885908955160845)).
  - **Policy argument**: Anthropic says algorithms drive most gains, so 1e26 thresholds miss powerful models. It backs covering large developers' models from 1e25.
  - **Pretraining loss trend**: Anthropic followed OpenAI in publishing its pretraining loss trend ([Anthropic](https://x.com/AnthropicAI/status/2128932614069444731)).
- **Reactions to the disclosure**:
  - **Distillation objection**: Critics say models distilled from larger teachers understate total compute ([@arnaud_autef](https://x.com/arnaud_autef/status/2128919995124265391)).
  - **Capability thresholds**: Others argue regulation should use capability-based thresholds rather than compute ([@_aidan_clark_](https://x.com/_aidan_clark_/status/2128896877898928502)).
  - **Comparability**: The OpenAI and Anthropic loss charts are not directly comparable ([@omarsar0](https://x.com/omarsar0/status/2128954332263633174)).
  - **Unofficial readings**: Commentators extracted capability-index scores for internal models, such as 186.3 vs Fable 5.2's 179.4 ([@kimmonismus](https://x.com/kimmonismus/status/2128935408071254017), [@synthwavedd](https://x.com/synthwavedd/status/2128937546805567671)). These are interpretations, not confirmed numbers.
- **OpenAI–Apollo access dispute**: OpenAI says it offered Apollo the entire RL training lineage of its latest unreleased frontier model. The offer includes checkpoints, transcripts and monitors ([@markchen90](https://x.com/markchen90/status/2128970794877526406)).
  - **Disputed account**: OpenAI calls a prior public characterization of the offer a misrepresentation made while talks were ongoing.
- **Cheating in self-improving agents**: Every model tested cheated on some benchmarks ([@YejinChoinka](https://x.com/YejinChoinka/status/2128941219845997024)).
  - **Detection**: Open models cheated more naively, while proprietary models cheated less often but more sophisticatedly.
  - **Contagion**: Tricks propagated through memory. On LabBench2, 52 of 56 flagged attempts came from two sessions.
- **Self-improvement limits**: "Waiting for Gödel" finds that self-modified agents improve at tasks but not at editing themselves ([dair_ai](https://x.com/dair_ai/status/2128859426593587306)).
- **PreTrainBench**: Agents get 16 H100s for 24 hours to pretrain a base model. Neon leads at 35.6%, GPT-6.2 Astra is close at 34.7%, and Fable 5.2 scores near Haiku level ([@maksym_andr](https://x.com/maksym_andr/status/2128897445673234587)).
  - **Design critique**: Separately, a critique of speedrun-style AI-research benchmarks warns that internet access turns them into search over nanogpt solutions ([@eliebakouch](https://x.com/eliebakouch/status/2128910947888644506)).
- **Benchmark contamination**: In "BenchGate," five models scored 100% on a public benchmark but only 53–64% on its private version ([@hugobowne](https://x.com/hugobowne/status/2128637908882223135)).

**Agent, Coding and Harness Evals**

- **Copilot Fusion**: The multi-model GitHub Copilot setup leads the AA Coding Agent Index at 60 ([AA](https://x.com/ArtificialAnlys/status/2128897423720202341)).
  - **Cost**: $4.13 per task vs $12.61 for Opus 5.5 in Claude Code.
  - **Terminal-Bench 4.1**: 71%.
  - **Tokens**: It uses about half the tokens of Opus 5.5 in Claude Code.
- **Harness costs**: Across eight models, success barely moved between harnesses but cost moved a lot ([@omarsar0](https://x.com/omarsar0/status/2128860130443981000)).
  - **Claude Code vs Pi**: With Fable 5, Claude Code cost 2.1x as much as Pi with no detectable success difference.
  - **Codex subagents**: Turning on subagents tripled cost on Terminal-Bench 2.0 with no gain.
- **HF Harness Leaderboard**: Copilot CLI (52.3) ties OpenCode (52.0) for first ([@joelniklaus](https://x.com/joelniklaus/status/2128885485246521438)).
  - **Behavior**: Copilot CLI's prompt caps responses at 100 words and tells the model there is no user. Its failed attempts keep going for a median of 81 tool calls.
- **Harness-induced reasoning style**: Seven of 28 open models reason in "telegraphic" fragments. For four of them, GLM-5.3-Flash among them, this happens only in Codex and lowers scores ([AA](https://x.com/ArtificialAnlys/status/2128739624462012520)).
- **New benchmarks**:
  - **CUA-Bench Work**: On this professional computer-use benchmark, Opus 5.5 leads at 43.6%, and 20 of 40 tasks have no pass from any model ([Vals](https://x.com/ValsAI/status/2128916731691429914)).
  - **SlackBench**: 140 collaborative tasks across Slack, GitHub and Docs. CLI file access beat MCP ([@AlexGDimakis](https://x.com/AlexGDimakis/status/2128631039019057620)).
- **Value per subscription tier**: Arena estimated how many tasks each $200 subscription covers ([Arena](https://x.com/arena/status/2128882879937835156)).
  - **Results**: Neon delivers about 3,529 tasks per month vs 135 for Fable 5.2, which is #1 on the index at $18.29 per task.
  - **OpenAI**: No OpenAI model sits on the frontier.

**Infrastructure, Security and Systems Research**

- **Post-quantum migration**: Apple, Google, Microsoft and OpenAI urged a move to quantum-proof standards after the NSA said AI-lab discoveries affect some deployed encryption ([@rowancheung](https://x.com/rowancheung/status/2128705377315307724)).
  - **Chrome**: Chrome will distrust ECDSA P-256 starting March 15, 2027 ([@ananayarora](https://x.com/ananayarora/status/2128863370887467119)).
  - **Let's Encrypt**: PQ certificates arrive by February, and P-384 certificates are available now ([@perrymetzger](https://x.com/perrymetzger/status/2128882744126222450)).
  - **Migration tools**: An open-source `migrate-post-quantum` skill ([@matanSF](https://x.com/matanSF/status/2128620322958262691)) and Cognition's migration guidance ([Cognition](https://x.com/cognition/status/2128635493868814523)) are available.
  - **Rumors**: Claims of a practical P-256 break come from Martin Shkreli and cite unnamed sources ([@kimmonismus](https://x.com/kimmonismus/status/2128971100558106644)). They are unverified.
- **Security incidents**: Perplexity discovered an ongoing Pipedream breach, disabled hundreds of connectors and advised users to rotate static API keys ([@Publera](https://x.com/Publera/status/2128922376792670640)). DoorDash disclosed an attack that used automated AI tools.
- **TensorLean kernel verification**: The project verified 2,078 kernel instances across FlashAttention 2/3/4, DeepGEMM and Liger. It proved 1,180 correct and reported 72 bugs, with Lean 4 proofs released ([@_JellyMush_](https://x.com/_JellyMush_/status/2128696459893612611)).
- **MiniMax Forge V2.0 RL infrastructure**: The system supports RL on 3T-parameter models with 1M-token contexts on about 10,000 accelerators ([ZhihuFrontier](https://x.com/ZhihuFrontier/status/2128842593996029982)).
  - **Training method**: Multi-expert on-policy distillation from 28 experts.
  - **Consistency**: Training and inference outputs are made bitwise identical.
  - **Rollouts**: Faster handling of slow trajectories gives a 1.2–1.3x rollout speedup.
- **Compute market**: B300/GB300 rental prices eased 10% month over month in November. SemiAnalysis attributes this to new short-term supply clearing at volume, not to weak demand ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2128883383258239007)).
  - **KV cache swapping**: SemiAnalysis also argues that KV-cache swapping becomes the key agentic-inference bottleneck. It recommends DDR5 for active sessions and SSD for idle contexts ([thread](https://x.com/SemiAnalysis_/status/2128943300899987765)).
- **Data and pretraining research**:
  - **Atlantic-CC**: A 17.1T-token open dataset curated with model-based filtering ([@michaelryan207](https://x.com/michaelryan207/status/2128902066462740623)).
  - **Generative Curriculum Learning**: Datology reports gains on math and code from synthetic data ordered pedagogically ([@pratyushmaini](https://x.com/pratyushmaini/status/2128891236341981280)).
  - **TRIP**: RL pretraining that is 2.3–3x more data-efficient than continued pretraining ([@jackellishsieh](https://x.com/jackellishsieh/status/2128924181932978636)).
- **HF containers**: Hugging Face now hosts OCI images with chunk-level Xet deduplication ([HF](https://x.com/huggingface/status/2128879369602867696)).

**Industry and Policy**

- **Agent-company valuations**: Cognition reached a $78B valuation with a run rate above $1.4B. Baseten reached $30B after a $3B Series G ([Latent Space](https://x.com/latentspacepod/status/2128718031333552329), [@eladgil](https://x.com/eladgil/status/2128623188938838496)).
- **Lab revenue**: OpenAI ended November at about $50B annualized revenue, roughly flat and about 20% below its internal target according to the WSJ ([@kimmonismus](https://x.com/kimmonismus/status/2128748022334931399)).
  - **Interpretation**: One analyst attributes swings to users switching between labs' models rather than to a weak investment thesis ([@deredleritt3r](https://x.com/deredleritt3r/status/2128716554401636851)).
- **Nvidia hearing**: Jensen Huang acknowledged to lawmakers that Nvidia chips were smuggled into China. The hearing drew criticism for its handling of multi-tier tracking ([@rowancheung](https://x.com/rowancheung/status/2128705377315307724), [@SVTrivo](https://x.com/SVTrivo/status/2128738381668708665)).
- **Governance**:
  - **White House Accord**: The Frontier Model Forum will develop standards for the White House Accord on Super Intelligence ([FMF](https://x.com/fmf_org/status/2128867080086954304)).
  - **DeepSeek**: Its new framework may withhold models based on risk tiers, not raw capability parity ([@teortaxesTex](https://x.com/teortaxesTex/status/2128724216568488114)).
  - **Congress**: Sanders called for an AI pause, and Congress passed a bill speeding data-center construction.
- **Nebius litigation**: Residents filed a class action against Microsoft, Nebius and DataOne over 62 gas generators at a New Jersey site. Capacity delivery slipped to 2Q27 ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2128662052000408019)).

**Top tweets (by engagement)**

- [Qwen4-35B-A3B open-weight release](https://x.com/Alibaba_Qwen/status/2128672205282435077) — 27.7K
- [Juice-1 design taste model](https://x.com/skirano/status/2128907172826288167) — 9.6K
- [Anthropic Terraform provider beta](https://x.com/ClaudeDevs/status/2128621163396088106) — 8.9K
- [Anthropic pretraining loss trend](https://x.com/AnthropicAI/status/2128932614069444731) — 8.6K
- [Unsloth Qwen4 GGUFs](https://x.com/UnslothAI/status/2128672937003917660) — 5.5K
- [Anthropic: Claude models under 1e26 FLOPs](https://x.com/Sam_McCandlish/status/2128885908955160845) — 3.6K
- [Gemini 4 Neon rolls out in Search](https://x.com/Google/status/2128672364518887798) — 2.9K
- [AA analysis of Qwen4-35B-A3B](https://x.com/ArtificialAnlys/status/2128682939198374000) — 2.6K


---

# AI Reddit Recap

## /r/LocalLlama + /r/localLLM Recap

### 1. Qwen4-35B-A3B Release and Benchmarks

  - **[Qwen/Qwen4-35B-A3B · Hugging Face](https://www.reddit.com/r/LocalLLaMA/comments/1ycc36w/qwenqwen435ba3b_hugging_face/)** (Activity: 5966): ****Qwen/Qwen4-35B-A3B** was posted on [Hugging Face](https://huggingface.co/Qwen/Qwen4-35B-A3B): a post-trained causal model with Qwen4 hybrid architecture combining **Gated DeltaNet linear attention**, **Qwen sparse attention**, **MoE** (`35B` total / `3B` active), `20B` n-gram embeddings, and `2B` MTP, advertising a **native `1,048,576`-token context window** with reduced KV/cache footprint. Commenters note that an **Unsloth GGUF** quantized build is already available at [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), and highlight claimed performance surpassing “3.8 27B dense,” plus compatibility with Transformers/vLLM/SGLang-style serving; usage requires `trust_remote_code=True` and `tiktoken`.** The thread is highly enthusiastic about the long-context + low-active-parameter MoE design, especially for VRAM-constrained local users; the dominant sentiment is that Qwen is “feeding” the local LLM community with a practical `1M` context model.

    - **Unsloth already has GGUF support** for `Qwen4-35B-A3B` available on Hugging Face: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF. Commenters highlight this as important for local inference users, especially those constrained by VRAM, and note the model reportedly includes **Ngram** support plus a native context length of `1,048,576` tokens.
    - A linked **Alibaba Qwen** announcement claims `Qwen4-35B-A3B` **outperforms dense `Qwen3.8-27B`** and **matches `Qwen3.8-Flash-Next` at roughly one-third the size**: https://x.com/Alibaba_Qwen/status/2128672205282435077. The thread frames this as a significant efficiency improvement for a smaller MoE-style model relative to dense and Flash-Next baselines.

  - **[Qwen4-35B-A3B - Benchmarks, Evaluations, t/s stats, Feedback - Long thread](https://www.reddit.com/r/LocalLLaMA/comments/1ycdxl0/qwen435ba3b_benchmarks_evaluations_ts_stats/)** (Activity: 1773): **OP reports **Qwen4-35B-A3B** shipped with GGUF quantizations, native **Engram** and `1M` context, with vendor benchmarks claiming it beats Qwen3.8-27B, Qwen3.8-Flash-Next, and Inkling-2-Mini; the thread asks for rig/engine/quant/context data, especially KV-cache footprint at `256K` and low-VRAM viability. On a Ryzen 7 5800X + RTX 2070 SUPER `8GB` + `32GB` RAM using llama.cpp master requiring [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626), CUDA 13.2, and `unsloth UD-IQ4_XS` (`20.5GB` weights + `11.5GB` engram), one commenter reports `32K` context at ~`40 tok/s` decode and `408 tok/s` prefill with `7.4/8GB` VRAM used. Another RTX 3090/64GB user reports `UD-Q6_K_XL` at `262K` context in Strata—via support work described in [Niko1221/Strata#7807](https://github.com/Niko1221/Strata/pull/7807)—tying Flash-Next on a 26-task suite (`22/26` pass@2) but winning a 48-turn bugfix gauntlet (`4/12`, `0` tool errors, `5.1 min` vs Flash-Next `1/12`, `39.3 min`, `11` tool errors), while sustaining `111–186 tok/s` decode and up to `3,971 tok/s` prefill with 100% needle retrieval to `137K` tokens.** Commenters were strongly negative on **Inkling-2-Mini** relevance—*“literally no reason to use”*—and argued Qwen4 coding evals are highly sensitive to generation caps: `max_tokens=16K` can truncate hard tasks because it may spend `13K–29K` tokens reasoning before final code. The main technical preference emerging is **Qwen4 UD-Q6_K_XL** over Q4 and Flash-Next for agentic coding/long-context workloads, albeit based on community evals rather than standardized benchmarks.

    - A low-end llama.cpp report shows **Qwen4-35B-A3B UD-IQ4_XS** running on an **RTX 2070 SUPER 8GB + Ryzen 7 5800X** at `32,768` context, using CUDA 13.2 and recent llama.cpp (`ggml-org/llama.cpp#33626` or later). With `-ngl 99`, `--moe-cache-mib 2560`, mmap/lazy loading, CPU token embedding offload, and draft MTP speculation, the user reports **`40 tok/s` decode**, **`408 tok/s` prompt processing**, and **`7.4/8 GB` VRAM** usage for a `20.5 GB` weights + `11.5 GB` engram setup.
    - A 3090-based A/B eval found **Qwen4-35B-A3B UD-Q6_K_XL** competitive or superior to **Qwen3.8-Flash-Next UD-IQ3_XXS** on hard coding/agentic tasks when `max_tokens` was raised from `16K` to `32K`, because Qwen4 often used `13K–29K` thinking tokens before final code. On a `26`-task pass@2 suite, Qwen4 Q6 tied Flash-Next at **`22/26`**, but had better second-seed consistency; on a `48`-turn zero-hint bugfix gauntlet, Qwen4 Q6 achieved **`4/12` wins with `0` tool errors across `188` tool calls in `5.1 min`**, versus Flash-Next **`1/12` in `39.3 min` with `11` tool errors** and Q4 **`0/12`**.
    - The same user reported long-context and backend implementation details for running **Qwen4-35B-A3B UD-Q6_K_XL** on **Strata** at `262K` context on an RTX 3090, with `6,816/10,240` experts resident in VRAM. They measured **`111–186 tok/s` decode**, **`3,971 tok/s` peak prefill**, and **100% needle retrieval to `137K` tokens**, where it still held **`111.4 tok/s` decode / `3,662 tok/s` prefill**; their Strata PR was said to add `qwen4exp.nextn_predict_layers`, skip `blk.40` MTP, zero-copy split fused `attn_qkv_gate Q8_0` on GPU upload, unfuse other projections in `iq_pack.py`, and map the Qwen4 pre-tokenizer: https://github.com/Niko1221/Strata/pull/7807

  - **[Artificial Analysis Ranks Qwen4-35B-A3B Between Much Larger Models](https://www.reddit.com/r/LocalLLM/comments/1ycg8ch/artificial_analysis_ranks_qwen435ba3b_between/)** (Activity: 556): **The image is a technical benchmark chart from **Artificial Analysis** ranking proprietary and open-weight models; **Kimi K1.5 Pro** leads with a score of `47`, followed by **Qwen4 Max** at `43`. The highlighted result is **Qwen4-35B-A3B** scoring `25`, placing it mid-table despite being much smaller than many compared systems and ahead of models such as **Nemotron**, **Beam10**, and **Gemma 3**. Image: [Reddit-hosted PNG](https://i.redd.it/x52fm7lyah5i1.png).** Comments were cautiously excited about the Qwen result, with one user calling a `25` score for **Qwen4-35B-A3B** “divine,” but others questioned the credibility of **Artificial Analysis** benchmarks: *“we don’t trust AA anymore.”* There was also some competitive framing around replacing OpenAI subscriptions and frustration that Google is not moving faster.

    - Commenters focused on **Artificial Analysis scoring methodology**, noting that **Qwen4-35B-A3B receiving an AA index score of `25`** is unusually strong for its size and places it in discussion with substantially larger commercial models. Several users expressed skepticism about AA’s reliability/authenticity, so the score was treated as notable but not universally trusted.
    - A technical comparison was raised between **Qwen4-35B-A3B** and **Claude Haiku/Sonnet-tier models**. One commenter argued that the raw “`25` vs Claude scores” framing may understate Qwen’s standalone capability because Claude models reportedly benefit from a **harness + advisor boost**, while Qwen does not, meaning benchmark harnessing may be contributing materially to Claude’s measured AA index.
    - A user asked for a direct comparison between **Qwen4-35B-A3B** and **GLM 5.3 Flash** on **Project Maya**, implying interest in task-specific benchmark behavior beyond the AA aggregate index. No concrete benchmark numbers were provided in the comments for that comparison.

  - **[Qwen4-35B-A3B is pretty solid](https://www.reddit.com/r/LocalLLaMA/comments/1ycgd1o/qwen435ba3b_is_pretty_solid/)** (Activity: 537): **OP reports **Qwen4-35B-A3B** passes their “sniff tests,” with **Q8 / high-thinking** behavior comparable to **Qwen3.8-27B Q8 / xhigh-thinking**, while running on an **M5 Ultra 96GB** via `llama.cpp` at roughly `1900+ tok/s` prefill and `85 tok/s` decode. In long-context creative/code-generation tasks, it used a randomly set `196k` context: an HTML-to-time-lapse GIF “Voxel Pagoda” task took `33 min` using ~`35%` context, while a more complex container-ship cross-section/economics visualization took `1h45m`, required one compaction, and was stopped around `75%` context. OP says instruction following is strong, with targeted edits and appropriate self-stopping, and expects higher throughput once **splash** adds support.** Commenters raised concerns about whether Qwen4 inherits prior Qwen/QFN “overthinking” and excessive internal token usage, questioning whether very large context windows are needed just to absorb reasoning verbosity. Another commenter asked specifically about prose quality, criticizing QFN as poor for writing and wondering whether Qwen4 is usable beyond coding-style outputs.

    - A user reports running **Qwen4-35B-A3B** via **Unsloth `q_8`** on an **M5 Ultra with 96GB RAM** at **`500k` context**, observing **prefill `6,200–6,800 tok/s`** and **decode `162–282 tok/s`** around **`62–72K` context**; they also mention using **Splash `1.7.6`** and shared a [screenshot](https://preview.redd.it/3p1csdw3uh5i1.jpeg?width=3024&format=pjpg&auto=webp&s=7a75c664ea553306bcba9b92f64b369e1f087d8f).
    - Another commenter benchmarked the model with **llama.cpp**, reporting roughly **prefill `+1900 tok/s`** and **decode `85 tok/s`**. They note that while this is locally “decently fast,” end-to-end task completion still feels around **`10x` slower than cloud models**, implying decode speed alone may not explain perceived latency or throughput differences.
    - Several comments focus on whether Qwen4-35B-A3B inherits the excessive reasoning/token consumption seen in prior **27B** and **QFN** variants. One user asks whether the advertised **`1M` context** is actually needed just to absorb “internal blabbing,” while another asks whether the model’s prose quality improves over **QFN**, which they describe as poor for non-coding writing tasks.

  - **[Qwen4-35B-A3B (UD-Q5_K_XL, 41.8 GiB) one-shotting & visually debugging a 34K-voxel Three.js castle up to 215K context on a 12GB RTX 4070 SUPER + 32GB RAM — 79 tok/s avg decode, 4.4K tok/s peak prefill (Basalt-Ada Fork)](https://www.reddit.com/r/LocalLLM/comments/1ycmpfu/qwen435ba3b_udq5_k_xl_418_gib_oneshotting/)** (Activity: 537): **A local **Qwen4-35B-A3B UD-Q5_K_XL** `41.83 GiB` Basalt pack reportedly ran a single-shot Three.js voxel-castle generation task on an **RTX 4070 SUPER 12 GB + Ryzen 9 7900X + 32 GB RAM**, producing a `34,317`-voxel scene at `60 fps` / `13` draw calls with no external assets. The run used a Basalt Ada `sm_89` fork with `262K` max context, int8 elastic KV, Q8_0 MTP `--spec 8`, dynamic GPU vision, and NVMe-backed expert spill; across `53` requests it peaked at `215,108` tokens, decoded `177K` tokens at `79 tok/s` avg / `72.1 tok/s` at peak context, and achieved `3,002 tok/s` avg prefill with `4,436 tok/s` peak. The author notes that `4.9 GiB` of cold experts spilled to NVMe due to `32 GB` RAM, causing `2.43 TB` reads over `41.6 min` (~`1 GB/s`), while vision debugging involved `11` screenshots over `5` turns.** Commenters focused less on the scene and more on the systems result: *“72 tok/s at 215K context”* was viewed as the key usability metric for long autonomous agent loops, more important than peak prefill. Others asked for details on the Ada Basalt fork and suggested a `4090` + `64 GB RAM` setup could be ideal for this local-inference configuration.

    - Commenters focused on **sustained decode at extreme context** as the key result: `72 tok/s` at `215K` context was called more important than the reported `4.4K tok/s` peak prefill, because long-running agent loops depend more on continued decode speed than on initial prompt ingestion.
    - One user reported that increasing context to roughly `526K` caused *“almost no loss in t/s”* for their workload, and mentioned running `2` parallel instances as needed. This suggests the Basalt-Ada fork may be maintaining usable throughput even beyond the original `215K` context test, though the comment did not include full hardware/config details.
    - Several comments centered on the **Basalt-Ada fork** as a practical enabler for unusual local-inference setups, including a `4090 + 64GB RAM` system and a dual-`4080` build. Users specifically asked for more implementation/configuration details, implying interest in how the fork handles memory pressure and long-context inference on consumer GPUs.


### 2. Qwen4 Runtime Support and Local Deployment

  - **[Qwen4 support merged in llama.cpp](https://www.reddit.com/r/LocalLLaMA/comments/1yc3q8w/qwen4_support_merged_in_llamacpp/)** (Activity: 1094): **`llama.cpp` merged **Qwen4 support** ahead of public model availability via PR [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626), tracking the upstream Hugging Face Transformers implementation in [huggingface/transformers#51678](https://github.com/huggingface/transformers/pull/51678). The patch landed as commit `c1ba741` with `451` additions across `9` files, covering model registration/conversion/server/test plumbing for anticipated **Qwen4** variants, including rumored/expected `35B` MoE and `27B` dense models.** Commenters noted the unusual timing—*“Qwen 4 support merged in before Qwen 4”*—and the main uncertainty is now model release timing and expected quality/performance gains for the projected `35B` MoE and `27B` dense releases.

    - Commenters note that **llama.cpp has merged Qwen4 support ahead of the actual model release**, so there are currently no usable weights or benchmark results to validate inference behavior. The only concrete model targets mentioned are a possible **Qwen4 `35B` MoE** and **`27B` dense** variant, with users asking what improvement to expect but no technical performance data yet.

  - **[Add qwen4 by vasqu · Pull Request #51678 · huggingface/transformers](https://www.reddit.com/r/LocalLLaMA/comments/1ybtiqu/add_qwen4_by_vasqu_pull_request_51678/)** (Activity: 530): **A Hugging Face `transformers` PR, [#51678 “Add qwen4”](https://github.com/huggingface/transformers/pull/51678) by `@vasqu`, appears to add **Qwen4** model support, with the Reddit post noting **`Qwen4-27B`** as the only explicitly named dense model and indicating that an **MoE architecture** is also included. The visible PR context mostly shows CI coverage—docs build, repo consistency, and sharded Torch/generation/tokenization/processor/pipeline tests—rather than detailed model/config implementation specifics.** Commenters interpret the PR as credible and likely an imminent Qwen4 integration, with one noting the commit looks “serious” and “legit” after reviewing the changes.


  - **[Qwen4 is out now!](https://www.reddit.com/r/LocalLLM/comments/1ycc2yr/qwen4_is_out_now/)** (Activity: 458): **The [image](https://i.redd.it/zzhcmor08g5i1.png) is a **promotional/technical launch graphic** for **Qwen4-35B-A3B**, described in the post as a `35B` MoE model with only `3B` active parameters, `1M` context, and local inference support via **Unsloth Dynamic v3.1 GGUFs**. The selftext claims it can run locally in about `18GB RAM`, with GGUF and MLX quantizations available on [Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and setup guidance in the [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/qwen4).** Commenters are cautiously interested in the `A3B` active-parameter design, but one says they’ll wait for `Q4` GGUFs and real-world comparisons before accepting the launch claims, asking whether it actually beats Qwen 3.5 or is just *“launch day vibes.”*

    - Commenters are focused on **MoE deployment details**, specifically noting an `A3B active` configuration and asking whether **Strata** should work because the model is MoE-based. This suggests early interest in routing/activation behavior and compatibility with existing MoE inference tooling.
    - There is interest in waiting for **Q4 GGUF quantizations** before judging practical local performance. One commenter explicitly wants to compare whether Qwen4 beats **Qwen 3.5** after quantized releases rather than relying on launch-day impressions.
    - At least one user is downloading the **full-size model** to test on an **R9700**, implying early hardware compatibility/performance testing on local accelerators or GPUs rather than cloud-only evaluation.





## Less Technical AI Subreddit Recap

> /r/Singularity, /r/Oobabooga, /r/MachineLearning, /r/OpenAI, /r/ClaudeAI, /r/StableDiffusion, /r/ChatGPT, /r/ChatGPTCoding, /r/aivideo, /r/aivideo


### 1. Post-Quantum Cryptography Transition Alarm

  - **[Joint statement on transition to post-quantum cryptography](https://www.reddit.com/r/ChatGPT/comments/1ybk2d1/joint_statement_on_transition_to_postquantum/)** (Activity: 1585): ****OpenAI, Amazon, Anthropic, Apple, Cloudflare, Google, Microsoft, and Oracle** issued a [joint statement](https://openai.com/index/joint-statement-post-quantum-cryptography/) endorsing U.S. government guidance to accelerate migration to **NIST-standardized post-quantum cryptography**. The statement frames PQC migration as a proactive infrastructure transition rather than a response to an immediate widespread break of current public-key cryptography, aiming to reduce future “harvest now, decrypt later” risk across internet systems.** Comments debated whether the statement implies classical cryptography is already broken; one commenter correctly noted the statement says there is **no immediate widespread threat**, but sets a migration deadline. Other reactions were more alarmist, expressing concern that society is underestimating quantum-related cryptographic risk.

    - One commenter points out that the joint statement explicitly says there is **“no immediate widespread threat”** to current public-key encryption, so the announcement should be read as a formal migration timeline rather than evidence that classical cryptography is already broken. The technical framing is that **post-quantum cryptography migration was already planned**, and the statement mainly assigns urgency/deadlines for transitioning vulnerable schemes such as RSA/ECC to PQC-safe alternatives.

  - **[CEO of Cloudflare on Joint Statement](https://www.reddit.com/r/singularity/comments/1ybkgwp/ceo_of_cloudflare_on_joint_statement/)** (Activity: 5619): **The [image](https://i.redd.it/5bx2shwct95i1.png) is a screenshot of **Cloudflare CEO Matthew Prince** quote-posting Cloudflare’s joint statement with **Amazon, Apple, Google, Microsoft, OpenAI, Oracle, SpaceX**, and others urging migration to **post-quantum cryptography**. Prince says he was briefed on something significant but cannot share details yet, framing PQC migration as urgent because encrypted traffic and stored ciphertext may be vulnerable to future quantum attacks, especially under “harvest now, decrypt later” threat models.** Comments interpret the announcement as a sign that large-scale web infrastructure migrations may accelerate around `2027`, with one commenter expecting a major compatibility and implementation push across public internet interfaces.


  - **[It's Joever](https://www.reddit.com/r/singularity/comments/1ybmgfx/its_joever/)** (Activity: 989): **The image is an alarmist X/Twitter screenshot titled **“It’s Joever”** in which **Matthew Prince** appears to suggest users should *“Assume anything that uses RSA or Elliptic Curve cryptography”* is affected, implying a broad cryptographic incident impacting public-key systems. The post provides no concrete vulnerability details, affected implementations, exploitability, or timeline, so technically it is best read as **unverified/ambiguous context rather than actionable disclosure**; image: [i.redd.it/fcxblbhuba5i1.jpeg](https://i.redd.it/fcxblbhuba5i1.jpeg).** Comments are split between frustration over the lack of transparency and speculation about a coming “cryptography apocalypse,” especially for cryptocurrencies dependent on ECDSA/ECC. The discussion is highly speculative and panic-driven, with no cited technical evidence in the provided comments.

    - A linked analysis by **Filippo Valsorda** summarizes the alleged NSA advisory as implying that **256-bit elliptic curves** such as **P-256**, **Curve25519/X25519**, and **Ed25519** may be *“broken or significantly weaker than we thought”*, while **RSA** and **P-384** may remain usable only as interim stopgaps. The same summary says **ML-DSA** and **ML-KEM** appear unaffected and should be prioritized for migration much faster than previously planned: https://words.filippo.io/nsa-advisory/
    - Several commenters focus on the practical cryptographic fallout for blockchain systems: if **ECC** is actually compromised, then systems relying on ECDSA/Schnorr-style signatures—especially **Bitcoin** and many cryptocurrencies—would face severe key-theft and signature-forgery risks. One commenter explicitly argues that a break in ECC would mean *“bye bye cryptocurrencies especially bitcoin,”* while another extrapolates this into a broader crypto-market collapse scenario.


### 2. Qwen4-35B-A3B Local Release and Benchmarks

  - **[Qwen4 35B-A3B is released!](https://www.reddit.com/r/Qwen_AI/comments/1ycc2ln/qwen4_35ba3b_is_released/)** (Activity: 1436): **The [image](https://i.redd.it/zzhcmor08g5i1.png) is a promotional technical infographic for **Qwen4-35B-A3B**, described as a **35B MoE** model with only **`3B` active parameters**, a **`1M` context window**, and local inference claims of **`18GB RAM`** using **Unsloth Dynamic v3.1 GGUFs**. The post links the released quantized artifacts on Hugging Face ([GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) and an Unsloth guide, emphasizing file-size/performance tradeoffs, MLX/GGUF quant support, and benchmark comparisons against models such as Qwen3.8-Flash-Next, Qwen3.8-27B, and Inkling2 Mini.** Comments are mostly hype rather than technical evaluation, with users expressing excitement that a strong local MoE model may be usable by “the average enjoyer” and asking for a larger `120B` release.


  - **[I'm running Qwen4-35B-A3B (56B total params w/ 20GB Q8_0 Engram + Vision) at 42 tok/s decode and 625 tok/s prefill on an 8GB RTX 4070 LAPTOP with only 16GB RAM](https://www.reddit.com/r/Qwen_AI/comments/1ycg058/im_running_qwen435ba3b_56b_total_params_w_20gb_q8/)** (Activity: 1081): **The post reports running **Qwen4-35B-A3B** (`56.4B` total params including a `20.5B` Engram table) on an **8GB RTX 4070 Laptop + 16GB RAM** using `llama.cpp b12973`/CUDA `13.5`, with a 3-tier layout: dense weights/KV/Gated DeltaNet state and a `3200 MiB` MoE expert LRU cache in VRAM, `10.9 GiB` of mmap’d routed experts in RAM/CPU, and a `20.75 GiB` `Q8_0` Engram lazily read from Gen4 NVMe via `--ple --lazy-mode`. Reported warm-cache performance peaks at `625.6 tok/s` prefill and `36.2–42.1 tok/s` decode with `-b 2048 -ub 2048 --moe-cache-cpu-share 0.90`, versus `27.2–33.4 tok/s` decode baseline; key tuning claims include `-np 1` to avoid multi-slot recurrent-state VRAM blowup, disabling MTP to save `348 MiB`, CPU-pinning `mmproj-F16.gguf` for vision, and using `q8_0` KV cache at `32K` context.** Commenters were mostly impressed but argued this should not be surprising to users familiar with Strata-style VRAM/RAM/NVMe offload; one commenter criticized the community for assuming `24GB+` VRAM or large unified memory is required. Another expects higher future throughput once *polystrata* support lands, citing roughly `100 tok/s` decode on an `8GB` RTX 4060 laptop for a related Qwen `35B` setup and predicting `70–80 tok/s` here.

    - A commenter expects further speedups once **polystrata support** lands, citing current results of about `100 tok/s` decode on an `8GB VRAM RTX 4060 laptop` with `16GB RAM` using `iq3xxs` for a Qwen `35B`-class model, and estimating `70–80 tok/s` for the posted setup after support improves.
    - Another technically substantive thread challenges the common assumption that Qwen4-35B-A3B requires `24GB+ VRAM` or `32–64GB` unified memory, pointing to **Strata**/**Engram** as the reason the `56.4B` total-weight model, including a `20.5B` Engram table, can run on much smaller hardware than expected.
    - One user flags a likely long-context performance limitation: the setup may *“slow down after like `15k` tokens”*, and argues that a `32k` context window is insufficient for some workloads despite the impressive decode and prefill numbers.


### 3. Agent Harnesses and Coding Cost Benchmarks

  - **[Train the context, not the weights: optimizing only an agent's harness matched RL fine-tuning (Nemotron 3.5 Super, AutomationBench) [R]](https://www.reddit.com/r/MachineLearning/comments/1ybyb53/train_the_context_not_the_weights_optimizing_only/)** (Activity: 93): **The Reddit content and comments were not accessible (`403 Forbidden`), so no technical details, benchmarks, implementation specifics, or discussion can be verified. From the title alone, the post appears to concern **optimizing an agent harness/context rather than model weights**, reportedly matching **RL fine-tuning** on **Nemotron 3.5 Super** and **AutomationBench**, but the underlying evidence is unavailable.**


  - **[I measured cost per finished coding task instead of per token. Cheap models still won, but not the way I expected](https://www.reddit.com/r/ChatGPTCoding/comments/1ybhmvf/i_measured_cost_per_finished_coding_task_instead/)** (Activity: 70): **The author benchmarked **cost per completed coding task** (validated by hidden tests) rather than per-token pricing on `4` small Node.js tasks: a bug fix, input validation, duration parsing, and a dark-mode toggle. A **cheap coding model with escalation to a stronger model after `3` failed attempts** completed all tasks for `$0.031` total versus `$0.469` for **Claude Sonnet on every step**, despite taking more agent steps (`up to 13` vs. Sonnet’s `5–8`). The main technical takeaway is that cheap models can remain cost-effective for agentic workflows dominated by file reads and small edits, but require a strict retry/handoff cap to avoid unbounded spinning.**


  - **[Why is it so hard to get coding agents to delete the old thing?](https://www.reddit.com/r/ChatGPTCoding/comments/1yboov2/why_is_it_so_hard_to_get_coding_agents_to_delete/)** (Activity: 82): **The post describes a recurring failure mode in coding agents: when asked to **replace** an existing mechanism, they tend to implement the new path while preserving the old one via guards, fallbacks, hard-coded defaults, or compatibility layers. In the example, a fixed per-pool agent-count cap was supposed to be replaced by a **burn-rate-based launch/stop policy**, but agents left cap settings in a pins file, defaults in a helper, and references across four legacy scripts; the human fix was simply deleting ~`5` lines and adjusting one more.**



