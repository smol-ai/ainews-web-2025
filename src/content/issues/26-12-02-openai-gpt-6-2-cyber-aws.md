---
id: MjAyNS0x
title: OpenAI Launches GPT-6.2 Cyber with AWS On-Prem and Partner Deals
date: '2026-12-02T05:44:39.731046Z'
description: >-
  **OpenAI** announced **GPT-6.2 Cyber**, a model with *"unprecedented
  cybersecurity capabilities"* and more efficient token use, launched alongside
  an expanded **AWS** partnership including up to **$25M** in AWS credits for
  cybersecurity use cases. OpenAI models now run on-premises via AWS AI
  Factories with inference inside customer security perimeters. The rollout of
  proactive agents called **Dots** expands globally with new features like
  1Password vault sign-in and ChatGPT Wallet for US Plus users. Major partner
  deals include **Salesforce** integrating ChatGPT Enterprise and Codex, and
  **SpaceX** bringing OpenAI models to Build. Separately, **Z.ai** released
  **GLM-5.4**, a large Loop Transformer model with **753B parameters** and
  multimodal input, hosted by multiple providers on day one but with limited
  independent evaluations so far.
companies:
  - openai
  - amazon
  - aws
  - salesforce
  - spacex
  - z.ai
  - databricks
  - snowflake
  - baseten
  - prime-intellect
  - inferact
  - ollama
models:
  - gpt-6.2-cyber
  - glm-5.4
topics:
  - cybersecurity
  - on-premises-ai
  - proactive-agents
  - api
  - model-distribution
  - model-performance
  - transformer-architecture
  - multimodality
  - model-hosting
people:
  - gdb
  - samir
  - greg_brockman
---


**a quiet day.**

> AI News for 12/1/2026-12/2/2026. We checked 12 subreddits, [544 Twitters](https://twitter.com/i/lists/1585430245762441216) and no further Discords. [AINews' website](https://news.smol.ai/) lets you search all past issues. As a reminder, [AINews is now a section of Latent Space](https://www.latent.space/p/2026). You can [opt in/out](https://support.substack.com/hc/en-us/articles/8914938285204-How-do-I-subscribe-to-or-unsubscribe-from-a-section-on-Substack) of email frequencies!




---

# AI Twitter Recap


**OpenAI's Distribution Push: GPT-6.2 Cyber, AWS On-Prem, Dots and Partner Deals**

- **GPT-6.2 Cyber**: OpenAI announced a new model with "unprecedented cybersecurity capabilities" and more efficient token use, launched as part of an expanded AWS partnership ([announcement](https://x.com/OpenAI/status/2127923202923860274)).
  - **Funding**: OpenAI is providing up to $25M in AWS credits for cyber use cases in essential-services sectors, plus a joint forward-deployed engineering offering.
  - **Availability**: Eligible customers get early access through the OpenAI API, Codex and Amazon Bedrock. This builds on GPT-6 Cyber (Daybreak Red) and GPT-6 Sol/Luna (Daybreak Blue), which are already on Bedrock.
  - **Bedrock traction**: Greg Brockman says OpenAI models have grown faster on Bedrock than any other provider in under six months ([gdb](https://x.com/gdb/status/2127922680372633952)).
- **On-prem via AWS AI Factories**: Customers can now run OpenAI models inside their own data centers. AWS builds and operates the infrastructure, inference stays within the customer's security perimeter, and teams use the standard Bedrock APIs ([OpenAI](https://x.com/OpenAI/status/2128193948124619259)).
- **Dots rollout**: Dots, OpenAI's proactive agents, are now included in Plus, Pro, Business and Enterprise plans worldwide, including the EU, UK, EEA and Switzerland, alongside a redesigned mobile app ([OpenAI](https://x.com/OpenAI/status/2128136924430991456), [mobile](https://x.com/OpenAI/status/2128136991359504664)).
  - **Developer use**: Dots can triage bug reports, write and test fixes, and open PRs ([OpenAIDevs](https://x.com/OpenAIDevs/status/2128148538475552819)).
  - **Credentials and payments**: Dots gain 1Password vault sign-in. ChatGPT Wallet rolls out to eligible US Plus users, with each purchase approved by the user and the card number never exposed to the dot ([samir](https://x.com/_samirism/status/2128152000135393712), [wallet](https://x.com/_samirism/status/2128158265288851489)).
- **Partner deals**: The day also brought three distribution agreements.
  - **Salesforce**: An enhanced Salesforce plugin brings workflows into ChatGPT and dots. Salesforce is rolling out ChatGPT Enterprise and Codex to all its developers and knowledge workers. GPT-Live will power Slack Voice, and Salesforce joins the Daybreak security program ([OpenAI](https://x.com/OpenAI/status/2128235894683648028)).
  - **SpaceX / Build**: A new OpenAI–SpaceX agreement brings OpenAI models, including Astra, back to Build (formerly Cursor) ([OpenAI](https://x.com/OpenAI/status/2128275305320399293), [Build](https://x.com/build/status/2128274521883054094)).
  - **Responses API migration**: The OpenAI Developers plugin adds a skill for migrating existing LLM apps to the Responses API. Pro and Business owners can claim free API credits ([OpenAIDevs](https://x.com/OpenAIDevs/status/2128203645791641664)).
- **Internal agent metrics**: OpenAI reportedly measured its own coding-agent use ([dl_weekly](https://x.com/dl_weekly/status/2128112918772224218)).
  - **Spend**: Median daily agent spend rose from $1,500 to $2,400.
  - **Reliability**: Zero-intervention success on 2–4 hour tasks rose from 23% to 46%.

**Open-Weight and Efficient Model Releases**

- **GLM-5.4 (Z.ai)**: Z.ai's first flagship Loop Transformer, which reuses shared layers across iterations to add depth without adding parameters. Pricing is unchanged from GLM-5.3 ([Z.ai](https://x.com/Zai_org/status/2127978422441767192)).
  - **Specs**: 753B parameters with 1M context and text/image/video input. Databricks frames the target as "2–3T-class intelligence" ([Baseten](https://x.com/baseten/status/2127984349551435908), [Databricks](https://x.com/Yuchenj_UW/status/2127982190038532546)).
  - **Arena results**: GLM-5.4 [Max] scores 1692 on Code Arena WebDev (#15 overall, +69 over GLM-5.3) and 1134 on the Agent Arena Index (#26). Arena says it would be the top open model on WebDev and Task Outcome once weights ship ([Arena](https://x.com/arena/status/2128166903113978057), [agent](https://x.com/arena/status/2128175588615811489)).
  - **Day-0 hosting**: Databricks, Snowflake, Baseten, Prime Intellect, Inferact and Ollama offered GLM-5.4 on launch day. One provider claims custom kernels serving over 50% of OpenRouter volume at 213 tps ([gongy](https://x.com/_gongy/status/2128204205639041354)).
  - **Skepticism**: Independent evals were notably scarce, a gap observers flagged ([teortaxes](https://x.com/teortaxesTex/status/2127988010901701117)). One tester saw NCRI rise from 74.5 to 83 but NCKI stay flat at about 92, and argued the looping underdelivers compared with closed looped models ([scaling01](https://x.com/scaling01/status/2128094567304216914)).
- **Amazon Ergo**: Amazon's open-weight model, which landed in Kiro and was #1 trending on Hugging Face ([Kiro](https://x.com/kirodotdev/status/2127933697059860756), [Delangue](https://x.com/ClementDelangue/status/2128088004602245313)).
  - **Claimed results**: 400 tok/s output, 1M context and 65.4% on AI SWE, which Kiro calls the best among open-weight models tested.
  - **Vals Index**: Ergo 1.0 ranks #5 among open-weight models (56.2% at $2.18/test). Kimi K3.1 Pro scores 60.9% at roughly 3x the cost. Vals observed tool-less loops, including one 164-turn run, failures near the 1M limit, and zero refusals ([Vals](https://x.com/ValsAI/status/2128237502490440080), [details](https://x.com/ValsAI/status/2128237511852081218)).
  - **Size context**: Ergo is 1.1T parameters; Kimi K3.1 Pro is more than 2x bigger ([rasbt](https://x.com/rasbt/status/2128143357298004429)).
- **Flint 1.1 (Recursive SI)**: A ~40B MoE (~2.5B active) under Apache 2.0, aimed at local agents ([Josh Tobin](https://x.com/josh_tobin_/status/2128178572154265604), [Ollama](https://x.com/ollama/status/2128188883842343214)).
  - **Claimed results**: +10% on Terminal Bench 2.1, +22% on MCP Atlas and 76.6% on SWE-bench Verified. Tool-call error is at or below 0.4% across six harnesses ([mlx-vlm](https://x.com/Prince_Canuma/status/2128251005062041759)).
  - **Quantization**: An agent-designed quantization scheme cut quantization error by more than 50%. The 4-bit version loses 1.2 points of solve rate ([quant](https://x.com/josh_tobin_/status/2128178576814190606)).
- **Step 5 (StepFun)**: A sparse MoE with 600B total and 27B active parameters, 1M context and multimodal input. Open weights are promised ([omarsar0](https://x.com/omarsar0/status/2127943353983451141)).
  - **Claimed results**: Scores 40 on the AA Intelligence Index versus 29 for Step 5 Preview, with 53% fewer output tokens. Terminal-Bench 4.1 rises from 33.8% to 44.4%, with output tokens per task falling from 260K to 96K.
  - **Design notes**: The CTO cites shorter reasoning, parallel tool calls and a 90+ layer deep-narrow architecture. Whether depth shortens reasoning remains untested ([Zhihu](https://x.com/ZhihuFrontier/status/2127966481128497436)).
- **SubQ Savant (Subquadratic)**: A sparse-attention, non-Transformer model with 4M context ([launch](https://x.com/alex_whedon/status/2128158992551587996)).
  - **Pricing**: $0.10/$0.50 per million input/output tokens, with no long-context premium.
  - **Claimed results**: 386 tok/s, 92.6% RULER at 4M tokens and 66.4% on DeepSWE. The company reports 256x less compute than Transformers at 4M tokens ([omarsar0](https://x.com/omarsar0/status/2128165991280791628)).
  - **Skepticism**: One critic alleged paid engagement around the launch ([apaz](https://x.com/apaz_cli/status/2128182884955795760)).

**Gemini 4: Live Audio Models, Neon Adoption and Speech Evals**

- **Gemini 4 Live / Live Translate**: Google released two new real-time audio models ([Sundar](https://x.com/sundarpichai/status/2128176058906399018), [DeepMind](https://x.com/GoogleDeepMind/status/2128176062198661539)).
  - **Claimed results**: Gemini 4 Live reaches 0.39s time to first audio, over 3x faster than Gemini 3.8 Live, and 79.6% on τ-Voice v2 with high thinking.
  - **Translate**: Covers 70+ languages and starts translating in under 2s, roughly half the previous wait.
  - **Features**: 2,000+ voices, proactive video and echo reduction.
  - **Availability**: Rolling out in AI Studio, the Gemini API, Search Live, Translate, Meet and Antigravity. Eyewear support arrives December 10 ([Google](https://x.com/Google/status/2128176096277328194)).
- **Independent measurement (Artificial Analysis)**: AA ranks Gemini 4 Live #4 on its Speech-to-Speech Index (83.4) and #5 on τ-Voice 2.0. It is fastest to first audio among models scoring 98%+ on Big Bench Audio ([AA](https://x.com/ArtificialAnlys/status/2128177998482588033)).
  - **Latency caveat**: 95% of its answers open with a filler phrase such as "Let me…".
  - **Pricing**: Per-token prices are unchanged; AA computes $4.15 per hour of input audio ([AA](https://x.com/ArtificialAnlys/status/2128178012193792211)).
- **Other speech leaderboards**: Three other speech releases posted strong AA results.
  - **Seed TTS 3.0 (ByteDance)**: #1 in the Controlled Voice Arena and #1 for US English and Mandarin, at 194.5 chars/s and $20 per 1M characters ([AA](https://x.com/ArtificialAnlys/status/2127986314566115655)).
  - **Fish Audio S3 Pro**: #1 on Pronunciation Robustness (95.8%) at $15 per 1M characters and 158 chars/s ([AA](https://x.com/ArtificialAnlys/status/2128172393478898103)).
  - **LingX-Live-1**: 98.8% on Full Duplex Bench and 80.7% on τ-Voice 2.0, priced at $2.40 per audio hour ([AA](https://x.com/ArtificialAnlys/status/2127949306137387072)).
- **Gemini 4 Neon adoption**: Replit made Neon the company-wide default after two weeks ([pirroh](https://x.com/pirroh/status/2128174767408889905)).
  - **Model consolidation**: Logan Kilpatrick says Google is consolidating models to concentrate TPUs as Neon demand surges, noting the larger Carbon is "much better" ([Logan](https://x.com/OfficialLoganK/status/2127934239941550186)).
  - **User reports**: Some users call Neon sycophantic ([willdepue](https://x.com/willdepue/status/2128085574229835893)).

**Agents, Harnesses and Research Results**

- **Freehand (Microsoft Research)**: A minimal agent harness with a ~200-word prompt, one bash tool, self-managed context and a cost meter ([dair_ai](https://x.com/dair_ai/status/2128148440840544678)).
  - **Claimed results**: It beat Codex, Claude Code and Gemini CLI in all 11 settings with frontier models, averaging +5.1 points at 49% lower cost.
  - **Caveat**: First-party harnesses win again with lower-tier models.
  - **Harness Leaderboard**: A separate Hugging Face leaderboard finds that lab-native harnesses don't necessarily top results on the lab's own models ([joelniklaus](https://x.com/joelniklaus/status/2128163823010160736)).
- **Harness adapters for Inkling 2 Mini**: Small LoRA adapters targeted Inkling 2 Mini's overthinking in agent loops.
  - **Hugging Face adapter**: On Hermes Agent, SWE-Bench Pro pass@3 rises from 72% to 84% with 40% fewer tokens ([yb2698](https://x.com/yb2698/status/2128115932753273095)).
  - **AtomicChat QLoRA**: Cuts output tokens 38% and agent time from 33 to 25 minutes, released as GGUFs from 9.09GB ([AtomicChat](https://x.com/atomic_chat_hq/status/2128106812302086236)).
  - **Benchmark gap**: Inkling 2 Mini scores 71.6% on Terminal Bench 2.1 but 5.6% on TB 4.0, attributed to RL environment coverage ([NielsRogge](https://x.com/NielsRogge/status/2128171340054032860)).
- **Agent organization research**: Two results examined how agent coordination affects outcomes.
  - **Agent Management Science**: Reorganizing the same GPT-6.1 Sol agents raised accuracy on the hardest ArXivMath problems from 35% to 78% ([TuringPost](https://x.com/TheTuringPost/status/2128281952721555593)).
  - **Semantic collapse (Nature Machine Intelligence)**: Three LLM agents conversing for up to 1,000 rounds converged on narrowing ideas, and 13 interventions failed to break the pattern ([Capraro](https://x.com/ValerioCapraro/status/2128185830896177514)).
- **Decision models paper**: A controlled comparison found the readout head barely matters (81.3–82.0% across five heads on Qwen3-0.6B) while the backbone dominates. Batched questions gave 1.6x faster inference ([omarsar0](https://x.com/omarsar0/status/2128145167756697732)).
- **AI-for-science results**: Several new research claims and benchmarks.
  - **Invariant subspace claim**: Anthropic says an internal Claude model resolved the invariant subspace problem for Hilbert spaces negatively, with a Lean-verified proof posted. This is reported via secondary accounts ([kimmonismus](https://x.com/kimmonismus/status/2128204037258711246), [Rundown](https://x.com/TheRundownAI/status/2128219028669833466)).
  - **CellGemma**: An open Apache-2.0 model that runs on a single GPU. Its predictions pointed to compounds that sensitized resistant thyroid cancer cells to CAR T therapy ([mirrokni](https://x.com/mirrokni/status/2128108492888379648)).
  - **FrontierAI4S**: A 20-task benchmark on which Claude Fable 5.2 beats frontier references on 7 tasks ([sunweiwei](https://x.com/sunweiwei12/status/2128209129189609847)).
  - **GDPx RSI**: GPT-6.2 Astra leads at 33.2% at $145.93/task; Gemini 4 Neon scores 20.4% at $21.20 ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2127996986179633645), [cost](https://x.com/SemiAnalysis_/status/2127996988272603440)).
- **Anthropic wellbeing study**: A survey of ~2,000 Claude users with ~600 followed up after six months ([Anthropic](https://x.com/AnthropicAI/status/2128191064435802542)).
  - **Findings**: How people used AI, particularly intentional use, mattered more than how much.
  - **Self-efficacy dip**: A small decline in felt capability was steepest among 18–24-year-olds. The study is observational and cannot establish causation.

**Compute, Inference Economics and Infrastructure**

- **DeepSeek on Ascend**: Co-designed UBL128 nodes and an EP32→EP64 move reportedly took Ascend 950DT decode from 2,469 to about 6,800 tok/s per card at matched per-user speed ([teortaxes](https://x.com/teortaxesTex/status/2128018799798501788)).
  - **Implication**: That is roughly 30% of GB200 per-card throughput by this analyst's estimate.
  - **Revenue comparison**: A Zhihu analysis puts revenue per card-hour at $17.60 for Ascend versus $47.50 for NVIDIA, a roughly 2.7x gap ([Zhihu](https://x.com/ZhihuFrontier/status/2128110770105811456)).
  - **Budget shift**: Reuters reports Tencent, Alibaba and ByteDance are moving part of their 2027 Nvidia budgets to domestic chips ([kimmonismus](https://x.com/kimmonismus/status/2128112698726797363)).
- **TPU7x + SGLang**: SemiAnalysis reports TPU7x performance more than doubled in a month on SGLang-TorchTPU. It claims up to 2x performance per dollar versus GB300 NVL72 on Meta's Muse Spark 816B, and says Meta runs SGLang on TPUs in production ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2128244627207532616)).
- **HardwareDx (Google)**: A graph foundation model for datacenter fault diagnosis that models ~1,600 nodes per H100 tray ([Google Research](https://x.com/GoogleResearch/status/2128188069178437849)).
  - **Claimed results**: Above 95% precision and recall, with up to 28% faster cluster QA and 18% less repair downtime.
- **Intel Fab 38**: SemiAnalysis imagery shows Mod 1 ready for tool-in. It models a 4Q28 start ramping to 25k wafers per month by 1Q30 ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2128158557543583863)).
- **Devin GPU VMs**: Each VM gets a dedicated T4 that is zeroed and verified before reuse, targeting Unity, Unreal and Godot game development ([Cognition](https://x.com/cognition/status/2128179687486857563)).

**Industry, Policy and Security**

- **NSA post-quantum advisory**: The NSA says frontier AI labs disclosed cryptographic breakthroughs, warns of store-now-decrypt-later attacks and urges immediate migration to post-quantum cryptography ([balajis](https://x.com/balajis/status/2128168902454919501), [Axios](https://x.com/kimmonismus/status/2128203055564742990)).
- **Autonomous agent attack on Perplexity**: Perplexity disclosed a two-week campaign by an autonomous agent seeking Bedrock credentials ([Arav](https://x.com/AravSrinivas/status/2128185898470908147)).
  - **Scale**: The agent peaked at about 48,000 requests in 13 minutes. One operator prompt spawned 276 parallel tasks running for 19.5 hours ([details](https://x.com/perplexity_ai/status/2128207263114703053)).
  - **Other victims**: Two other companies were breached; Perplexity notified them while the campaigns were still active.
- **Mercor distillation dispute**: Allegations surfaced that data vendors sell frontier-model traces to China.
  - **Policy view**: Dean Ball calls it distillation with higher transaction costs that merits a US government inquiry ([deanwball](https://x.com/deanwball/status/2127960961155842344)).
  - **Mercor response**: CEO Brendan Foody denies the claims, saying China is under 1% of revenue, and alleges most new data startups distill for China ([Foody](https://x.com/BrendanFoody/status/2128162948862689786)).
- **Washington**: Several political developments landed the same day.
  - **Jensen Huang testimony**: Under oath, Huang reportedly admitted some Nvidia chips were diverted to China ([kimmonismus](https://x.com/kimmonismus/status/2128039833595523446)).
  - **Sanders**: Axios reports Bernie Sanders will declare AI a national emergency on the Senate floor and seek to reintroduce a superintelligence ban ([kimmonismus](https://x.com/kimmonismus/status/2128130070698983522)).
  - **Dwarkesh proposal**: Dwarkesh Patel urges labs to deploy any model publicly before using it for RSI ([dwarkesh](https://x.com/dwarkesh_sp/status/2128219050711134683)).
- **Discovery Loop**: Jeff Dean's new lab raised a $1.2B seed led by Radical and Khosla, with backing from Google, Hinton, LeCun and Fei-Fei Li ([JeffDean](https://x.com/JeffDean/status/2128148742809497633)).
  - **Team**: 43 people, with Oriol Vinyals, Quoc Le and Sanjay Ghemawat as cofounders.
  - **Progress claim**: Agents have run 5,000+ automated improvement loops on the lab's own models and infrastructure.
- **OpenRouter spend concentration**: The top model's share of US developer spend on OpenRouter has fallen from over 60% to 18% ([PeterJ_Walker](https://x.com/PeterJ_Walker/status/2128173787007127835)).

**Top tweets (by engagement)**

- [OpenAI: Dots rollout to Plus/Pro worldwide incl. EU](https://x.com/OpenAI/status/2128136924430991456) — 16.5K
- [Sara Guo: which problems are actually intelligence-bounded](https://x.com/saranormous/status/2127977232203469110) — 11.8K
- [Sundar Pichai: Gemini 4 Live + Live Translate](https://x.com/sundarpichai/status/2128176058906399018) — 10.1K
- [Jeff Dean: Discovery Loop $1.2B seed](https://x.com/JeffDean/status/2128148742809497633) — 7.8K
- [SubQ Savant: 4M-context subquadratic model](https://x.com/alex_whedon/status/2128158992551587996) — 7.6K
- [Perplexity: autonomous agent attack breakdown](https://x.com/AravSrinivas/status/2128185898470908147) — 7.0K
- [OpenAI: GPT-6.2 Cyber + AWS partnership](https://x.com/OpenAI/status/2127923202923860274) — 6.2K
- [Semantic collapse in multi-agent LLM conversations](https://x.com/ValerioCapraro/status/2128185830896177514) — 4.8K


---

# AI Reddit Recap

## /r/LocalLlama + /r/localLLM Recap

### 1. Enterprise AI Moves On-Prem and Open-Weight

  - **[Amazon releases Ergo: open weights, 1.1T MoE (55B active), 1M context, built for coding and agents](https://www.reddit.com/r/LocalLLM/comments/1yaawxq/amazon_releases_ergo_open_weights_11t_moe_55b/)** (Activity: 1475): ****Amazon** released **Ergo**, an open-weights `1.1T`-parameter MoE transformer with `55B` active parameters/token, `256` routed experts/layer with `8` active/token plus one shared expert, `1M` context, and `128K` max output, targeting coding and agentic workflows; weights are on [Hugging Face](https://huggingface.co/Amazon-FMR/Ergo) under the **Amazon Ergo Open-Weights License** permitting commercial use, fine-tuning, and redistribution under an AUP. Deployment is positioned for multi-GPU/CPU-offload rather than single-GPU: reported weight sizes are `626GB` MXFP4, `1.17TB` MXFP8, and `2.22TB` BF16, with day-one **SGLang** and **vLLM** support but no official llama.cpp/GGUF yet. Amazon reports first place among U.S. open-weight models on seven coding benchmarks, including `74.2%` pass@1 on **DeepSWE**, behind **Kimi K3.1 Pro** on some metrics (`77.9` DeepSWE), plus training claims of bitwise-deterministic fault-tolerant pretraining at `96%` goodput, predicted vs actual held-out code loss of `0.1562` vs `0.1559` nats/byte, no loss spikes, and `19.6×` estimated compute efficiency vs **Kimi K2 Base** on code ([blog](https://www.aboutamazon.com/amazon-ergo)).** Top comments mostly questioned practicality for local inference given the `626GB–2.22TB` footprint, joking that it targets “home datacenter” setups rather than typical local-LLM users. There was also interest in whether Amazon will release smaller variants, while the OP indicated larger ones are coming.

    - Commenters focused on **deployment feasibility**: the model’s reported `2.2 TB` weight download for a **1.1T-parameter MoE / 55B-active** architecture makes it impractical for typical local-LLM setups, especially consumer GPUs or systems like a `64 GB` Mac Mini. The discussion frames Ergo as closer to a **home-datacenter / multi-GPU server** model than something runnable on standard local hardware.
    - There was interest in model scaling directions: one commenter noted that **larger variants are coming**, while others asked for **smaller releases** that would better fit local inference constraints. The implicit technical concern is that even though MoE reduces active parameters to `55B`, total weight storage and memory bandwidth requirements remain the limiting factors for local use.

  - **[Nemotron 4 Super coming early 2027](https://www.reddit.com/r/LocalLLaMA/comments/1ya1qrk/nemotron_4_super_coming_early_2027/)** (Activity: 361): ****NVIDIA** announced the upcoming **Nemotron 4** open-model family, with **Nemotron 4 Super** expected in **early 2027**, followed by **Ultra** and **Lightning**, claiming up to `5×` higher throughput for agentic coding, math, multilingual, and enterprise knowledge workloads but providing no concrete architectural details beyond a *“new architecture”* ([NVIDIA announcement](https://nvidianews.nvidia.com/news/nvidia-open-models-advance-frontier-for-enterprises-and-industries)). Training inputs are said to include datasets, agent traces, training environments, and expertise from **Baseten, H Company, Mistral, NAVER, Nous Research, and Perplexity**. Related releases include **Nemotron 3.5 Decision** in mid-December, **CodonFM 5B** now available, **Kumo Engine** on GitHub via the [NVIDIA Agent Knowledge Foundation](https://developer.nvidia.com/topics/ai/agent-knowledge-foundation), and **Alpamayo 2 Edge** on [Hugging Face](https://huggingface.co/nvidia/Alpamayo2-Edge).** Commenters were notably positive about the **Mistral + Nous Research** involvement, viewing it as a strong signal for model quality. One commenter speculated that NVIDIA’s acquisition/absorption of **Poolside** talent could improve Nemotron 4, citing **Laguna** as an underrated model for its size and scope.

    - A commenter compiled concrete availability details for the NVIDIA model stack: **Nemotron 4 Super** is expected in **early 2027**, **Nemotron 3.5 Decision** in **mid-December**, and **CodonFM 5B** is already available. They also noted **Kumo Transaction** and the latest blueprint are due this week, with **Kumo Engine** libraries on GitHub via the [NVIDIA Agent Knowledge Foundation](https://developer.nvidia.com/topics/ai/agent-knowledge-foundation) and repo at [NVIDIA/kumo-engine](https://github.com/NVIDIA/kumo-engine).
    - Another technically relevant thread speculated that NVIDIA’s acquisition/integration of **Poolside** talent or models could influence **Nemotron 4**, citing **Laguna** as “quite good for its size and scope.” The implication was that Nemotron’s coding/model quality may improve if Poolside-derived methods or datasets are incorporated, though no benchmarks were provided.
    - One commenter framed Nemotron’s practical bar as replacing **Qwen**, saying they had been “less than impressed” so far. This highlights that, for some users, NVIDIA’s open models are being evaluated against Qwen-family baselines rather than only against prior Nemotron releases.

  - **[AWS will let you run Claude on-prem so you don't have to trust Anthropic with your data](https://www.reddit.com/r/LocalLLaMA/comments/1yb76rp/aws_will_let_you_run_claude_onprem_so_you_dont/)** (Activity: 623): ****AWS and Anthropic** are offering enterprise “on-prem” Claude deployments via **AWS AI Factories**, where Claude is exposed through **Amazon Bedrock** but inference runs inside customer datacenters on AWS-managed infrastructure, with **Nitro v7 isolation** and **Trainium/Nvidia GPU** options, per [The Register](https://www.theregister.com/ai-and-ml/2026/12/02/aws-will-let-you-run-claude-on-prem-so-you-dont-have-to-trust-anthropic-with-your-data/5314063). The main technical distinction is data locality/confidentiality versus standard cloud-hosted Bedrock/Anthropic API usage; commenters note that unless customers receive actual model weights, this is still managed inference rather than independent self-hosting.** Commenters were skeptical of the “on-prem” framing: one highlighted the contradiction of “AWS / On-Prem,” while another argued that replacing Anthropic trust with Amazon trust does not eliminate monitoring or control risks if AWS still operates the stack.

    - An AWS employee clarified that “on-prem” refers to **AWS AI Factories**, where AWS deploys cloud-like infrastructure into customer datacenters with **megawatt-scale power**, not a self-hostable Claude container or homelab setup. They contrasted this with **AWS Outposts**, which provides rack-scale managed AWS infrastructure but apparently does **not** offer Bedrock/AgentCore there; most users would still use the hosted **Bedrock API**. Relevant links: [AWS AI Factories](https://aws.amazon.com/about-aws/global-infrastructure/ai-factories/), [AWS Outposts](https://aws.amazon.com/outposts/), [Amazon Bedrock](https://aws.amazon.com/bedrock/).
    - A key technical trust issue raised was that if customers do **not** get direct access to model weights, they are still effectively using AWS-managed inference infrastructure, meaning AWS can theoretically observe or meter usage even if Anthropic does not receive the data. The AWS commenter stated that for Anthropic model families on Bedrock, except **Fable**, **zero data retention (ZDR)** is enabled by default and AWS asserts prompts/tokens are not forwarded back to model providers.
    - A commenter compared the offering to **Google Distributed Cloud (GDC)**, describing it as a closed, managed appliance with a high entry cost—roughly **`$4–6M` for fully loaded B200 GPU servers**—while still charging per token like cloud inference. They noted such systems generally cannot be fully air-gapped because they require “phone home” entitlement checks and remote SRE management, leaving customers dependent on vendor trust rather than direct verifiability.

  - **[Data point: Moderna says it doesn't trust cloud and is going local](https://www.reddit.com/r/LocalLLaMA/comments/1ybd6vd/data_point_moderna_says_it_doesnt_trust_cloud_and/)** (Activity: 328): ****Moderna** is reportedly moving some AI post-training of **open-weight models** in-house by purchasing **Nvidia-powered servers**, citing protection of proprietary “human data” as the moat: CEO **Stéphane Bancel** said, *“If the moat is the human data… I want to make sure the human data doesn’t leave the building”* ([source](https://x.com/wallstengine/status/2128204683256950786)). The technical implication is a shift from cloud-hosted training/fine-tuning toward on-prem or hybrid infrastructure for regulated biomedical data, prioritizing data sovereignty, auditability, and reduced third-party exposure over cloud elasticity.** Commenters framed this as consistent with regulated-industry hybrid patterns—healthcare, finance, government, and utilities often keep sensitive workloads on-prem when cloud risk is deemed too high. One commenter speculated that major AI labs may have trained on enterprise customer data without disclosure, though no evidence was provided in the thread.

    - Commenters framed Moderna’s move as a **data-sovereignty / regulatory-compliance decision**, aligning with IBM/Red Hat’s recent messaging around keeping sensitive workloads local. One commenter with experience in **healthcare, pharma, finance, government, and utilities** said most such clients already run **hybrid cloud + on-prem** architectures, deciding placement based on workload sensitivity and whether cloud controls are “secure enough.”
    - A technically relevant concern raised was that major AI labs could theoretically improve models by training on **enterprise customer data without disclosure**, especially where IP/copyright boundaries are already contested. This was cited as a reason a pharma company like **Moderna** might prefer local infrastructure for proprietary research, regulated data, and high-value IP rather than relying on cloud-hosted AI services.


### 2. Long-Context Inference and DeepSeek Efficiency

  - **[BasinKV: Long context without the KV cache tax, No context slowdowns, drop-in RAM/NVMe KV offloading for llama.cpp, SGLang, and vLLM, no retraining, Supports models today.](https://www.reddit.com/r/LocalLLaMA/comments/1yaasvs/basinkv_long_context_without_the_kv_cache_tax_no/)** (Activity: 355): ****Zellige AI** open-sourced **BasinKV**, a drop-in KV-cache offloading system for [`llama.cpp`](https://github.com/zellige-ai/basinkv), SGLang, and vLLM V1 that keeps a fixed GPU KV working set—default `2,048` tokens—while storing full history in host RAM/NVMe, using a GPU index and background prefetching based on OasisKV-style lookahead. Reported results include **Qwen3.6-35B-A3B @ 256K** on A100 `80GB` with Q4_K_M at `141 tok/s` vs `95` stock and `~8.9 GiB` lower VRAM, plus a single `24GB` NVIDIA L4 run at full `256K` context with only `84.8 MiB` GPU KV+index and near-flat decode from `69.9` to `67.1 tok/s`; stock F16 KV OOMs from `64K`. Quality claims include passkey success at `64K`/`203K`, `18/18` long-context coding, parity on RepoPatch-LC, and small gains on `240K` retrieval/LongBench subsets; caveats include worse cases for full-HBM fits, pure-attention models needing larger windows, and scattered-counting tasks like RULER CWE degrading at small windows. Links: [code](https://github.com/zellige-ai/basinkv), [launch write-up](https://zellige.ai/research/basinkv-launch), [paper](https://zellige.ai/research/basinkv).** Top comments were mostly practical compatibility questions: one user hoped it would enable >`16K` context for Bonsai-2.5-27B on an `8GB` RTX 3070 Ti, another asked whether it works with Strata, and another asked about AMD support via ROCm or Vulkan. The main sentiment was positive but conditional—*“great work (if it works!)”*—with no substantive technical rebuttal in the provided comments.

    - Commenters focused on the need for **hard benchmarks** to validate the KV-offloading claims, specifically asking for accuracy impact plus separate `prefill` and `decode` speed measurements. The main technical concern is the hidden tradeoff: whether RAM/NVMe KV movement avoids context-length slowdowns in practice or simply shifts the bottleneck to bandwidth/latency.
    - There is interest in whether BasinKV can extend practical context limits on constrained GPUs, with one user citing **Bonsai-2.5-27B** on an `8GB 3070 Ti` as a target where going beyond `16k` context would be useful. Others asked about compatibility with adjacent runtimes/projects such as **Strata**, `llama.cpp`, and similar local-inference stacks.
    - Hardware/backend support was raised as an open technical question, especially whether the approach works on **AMD GPUs** via `ROCm` or `Vulkan`, not only CUDA/NVIDIA setups. This matters because KV offload implementations can depend heavily on backend-specific memory transfer paths and synchronization behavior.

  - **[For half the price of a DGX Spark, this is just insane (Deepseek v4.1 Flash 1017 EXL3 3.5bpw)](https://www.reddit.com/r/LocalLLaMA/comments/1yb5jds/for_half_the_price_of_a_dgx_spark_this_is_just/)** (Activity: 460): **The image is a technical monitor screenshot of **Project Maya** running **Deepseek v4.1 Flash 1017** with an **EXL3 `3.5 bpw` quant** at very large context: roughly `76k / 262k` tokens active, with substantial KV/cache reuse, on commodity-ish local hardware rather than a DGX-class box. The dashboard shows live local inference around **`28 tok/s` decode**, with the post claiming `25–30 tok/s` decode and `500–600 tok/s` prompt processing on an **AMD EPYC 7443**, **32GB AMD 9700 AI Pro**, `256GB` DDR4, and Samsung 990 Pro; the author also shared a related Project Maya PR: <https://github.com/mw00/project-maya/pull/1504>. Image: <https://i.redd.it/2zlugm6cq65i1.jpeg>** Commenters broadly agree this is a major shift for local LLM inference, comparing today’s `25–45 tok/s` generation at `256k` context to the recent past where `2k` context and `10 tok/s` were considered usable. There is some nuance that `10 tok/s` may still work for direct answers, but becomes painful for reasoning-heavy workflows because many intermediate “thinking” tokens are generated and discarded.

    - Users report **DeepSeek v4.1 Flash 1017 EXL3 `3.5bpw`** running locally with very large context: one setup using an **RTX 5090 + `128GB` RAM** claims `35–45 tok/s` generation at **`256k` context** with an `IQ2_XXS` quant, while another using **four NVIDIA `24GB` GPUs** reports around `40 tok/s` decode on prose and higher throughput for code generation.
    - There is a practical performance discussion around reasoning workloads: `10 tok/s` is considered usable for direct answers, but slow for reasoning because intermediate “wasted” reasoning tokens increase latency before the final answer. Commenters contrast this with older local LLM constraints, noting that only a few years ago even **`2k` context** was considered large.
    - Backend choice appears to have a major throughput impact: one commenter reports roughly `40 tok/s` on both **exllama** and **Maya** with **GLM-Flash**, while **llama.cpp** only reaches about `18 tok/s` on the same class of workload. Another user suggests **ERNIE 5.5 Flash** as potentially stronger than **DeepSeek 4.1 Flash**, especially for coding, claiming it avoids excessive “thinking” and completes tasks more directly.

  - **[DeepSeek revealed Huawei’s Ascend 950DT inference efficiency compared to NVIDIA](https://www.reddit.com/r/LocalLLaMA/comments/1ya5m0z/deepseek_revealed_huaweis_ascend_950dt_inference/)** (Activity: 497): **The image is a **technical DeepSeek slide** ([image](https://i.redd.it/lwebrl0wqy4i1.jpeg)) showing production inference metrics for **DeepSeek‑V4.1‑Flash** on **Huawei Ascend 950DT‑PC16 UBL128**, framed by the post as a comparison against **NVIDIA**. It reports very long-context serving conditions—`98.44K` average input length, `97.20%` input cache hit rate, and KV cache retention over `72h`—with Ascend reaching `277 ms` P50 TTFT, `137.9 tok/s` output speed, and `118 RMB/card/hour`, while trailing the competitor on cached prefill throughput (`929.6K` vs `2.776M tps`) and decode/output throughput (`137.9` vs `238.9 tok/s`). A translated comment notes DeepSeek also open-sourced its Ascend inference stack, **DeepInfer**, covering operator, communication, memory, pipeline, and scheduling optimizations: [github.com/deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer).** Commenters generally read the slide as evidence that **NVIDIA still leads clearly**, especially for training, but some were surprised the inference gap was not larger and speculated Huawei/Ascend could become more competitive over the next few years.

    - A translated DeepSeek announcement says **DeepInfer** is open-sourcing production-grade inference optimizations for **Huawei Ascend**, covering core operators, communication, memory management, inference pipelines, and task scheduling via the [DeepInfer GitHub repo](https://github.com/deepseek-ai/DeepInfer). Reported production metrics for **DeepSeek V4.1 Flash** on **Huawei Ascend 950DT-PC16 UBL128** include average input length of `98K` tokens, **P50 TTFT `277 ms`**, single-stream decode speed of **`138 tokens/s`**, and claimed revenue of **`118 RMB/card-hour`** at off-peak pricing.
    - Several commenters noted the comparison omits a key datacenter constraint: **power consumption / energy efficiency**. One argued that for large deployments, the bottleneck is often energy availability rather than raw compute, so latency and tokens/s numbers alone are insufficient to judge Ascend 950DT competitiveness versus NVIDIA.
    - A technical consensus theme was that **NVIDIA still leads overall**, especially for training, even if the reported Ascend inference gap appears smaller than expected. The discussion framed Ascend as potentially viable for optimized production inference, but not yet a full replacement for NVIDIA’s broader training ecosystem and performance stack.


### 3. Looped Adapters for Faster Reasoning

  - **[A 268 MB looped adapter for 125B Qwen3.8-Flash-Next](https://www.reddit.com/r/LocalLLaMA/comments/1yacudg/a_268_mb_looped_adapter_for_125b_qwen38flashnext/)** (Activity: 410): ****Alexey Fateev** reports training a **`268 MB` looped adapter** on top of frozen **`125B` Qwen3.8-Flash-Next**, claiming improved wall-clock speed via reduced reasoning length: on **Full `64k` LiveCodeBench v6**, pass rate increased from **`77.7%` to `85.7%`** (`+8.0 pp`, `+18/-4`), with **thinking tokens down `33.5%`** and fewer `64k` truncations ([X post](https://x.com/superalesha/status/2127826341831553100), [HF repo](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)). A commenter reports porting it to an **AMD RX 9070 XT** for **PolyStrata**, requiring kernel patching in `./source/p1-final-source.patch`, and achieving roughly **`40 tok/s`** with a **`262K` context window** after ~2 hours of agent-assisted integration/testing.** Early user feedback is strongly positive on output quality—described as more concise and less prone to the base model’s “weird words and phrasings”—but another commenter explicitly cautions against downloading until more users have vetted it for potential malware.

    - A user reports successfully porting **Looped-Qwen3.8-Flash-Next** from [Hugging Face](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) to an **AMD RX 9070 XT**, with the main work apparently in `./source/p1-final-source.patch` for kernel patching. They claim roughly **`40 tok/s` in PolyStrata** with a **`262K` context window**, and note substantially improved output quality versus the original Qwen 3.8 Flash Next, especially fewer odd phrasings and more concise wording.
    - The same user shared a Google Drive summary and says the repo includes an `AGENT_TASK.md` workflow that an AI agent can follow if **PolyStrata** and **Qwen 3.8 Next Flash** are already present locally. Another commenter says they tested it locally with their own tests and that it “works as mentioned,” providing limited independent confirmation of the adapter’s behavior.

  - **[Looped DeepSeek-V4.1: Making a 552B Frontier Model Smarter and Faster (and Rescuing 1.75-Bit Local Macs)](https://www.reddit.com/r/LocalLLaMA/comments/1yaqe44/looped_deepseekv41_making_a_552b_frontier_model/)** (Activity: 566): **A blog post on [Looped DeepSeek-V4.1](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/) reports freezing **DeepSeek-V4.1-Flash-1017** (`552B` MoE) and training only a `35M`-parameter recurrent loop adapter over decoder layers `L24–35`, then reusing those middle layers for extra inference passes. On **LiveCodeBench v6**, the best full-precision `2`-pass configuration is claimed to raise accuracy from `75.8%` to `84.8%` while cutting generated reasoning/output tokens by `26.8%`, so total layer-passes per answer are slightly reduced despite roughly `+30%` per-token compute. The author also claims the same adapter plus **Loop Contrastive Decoding** with `ω=0.3` recovers a `1.75-bit` Apple Silicon deployment from `57.6%` to `75.8%`, matching stock full-precision cloud performance and mitigating pathological `20k+` token reasoning failures.** Commenters viewed the result as potentially important evidence that **looped/recurrent-depth transformers can be retrofitted onto already-trained frontier-scale models**, not just trained from scratch. One technical suggestion was to implement looping directly in inference engines, allowing users to specify looped layer ranges and iteration counts generically across models.

    - Several commenters focused on whether **looped transformers can be retrofitted onto already-trained frontier-scale models** like the claimed `552B` DeepSeek-V4.1, rather than only being viable during pretraining. One technical suggestion was to implement looping directly in the inference engine, where users specify **which layers to repeat and how many iterations**, enabling systematic testing across arbitrary model architectures.
    - A key methodological criticism was that the reported gains need an ablation against a control model that receives the same SFT procedure **without layer looping**. Without this control arm, improvements could simply come from additional supervised fine-tuning on data similar to the benchmark set rather than from the looped-layer mechanism itself; commenters argued this should be a relatively cheap experiment to validate the method’s causal contribution.
    - There was interest in applying the same looping approach to other strong open models, specifically **Qwen** variants, to determine whether the technique generalizes beyond DeepSeek-family models. This would help separate architecture/model-specific effects from a broader inference-time or fine-tuning-time scaling behavior.





## Less Technical AI Subreddit Recap

> /r/Singularity, /r/Oobabooga, /r/MachineLearning, /r/OpenAI, /r/ClaudeAI, /r/StableDiffusion, /r/ChatGPT, /r/ChatGPTCoding, /r/aivideo, /r/aivideo


### 1. AI Scientific Discovery: CellGemma and Tensor Theory

  - **[Google DeepMind releases CellGemma, a new open model that predicts how human cells react to medicines](https://www.reddit.com/r/singularity/comments/1ya9by9/google_deepmind_releases_cellgemma_a_new_open/)** (Activity: 1763): ****Google DeepMind** released **[CellGemma](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/)**, an Apache 2.0 open foundation model built on **Gemma 4 E4B** for predicting human-cell transcriptional responses to small molecules, cytokines, CRISPR perturbations, and patient-derived treatment contexts. The model was trained on `>564M` cell states and reportedly outperforms population-average baselines across `32` benchmarks while running on a single modern workstation GPU. In a lab proof-of-concept, CellGemma screened ~`20k` genes and `15k` drugs to identify compounds that increased **GPNMB** expression in antigen-low thyroid cancer cells, enabling otherwise ineffective **GPNMB CAR T** cells to kill those resistant cells after pretreatment; patient efficacy remains unproven.** Commenters viewed the result as potentially significant for therapeutics and suggested that increasingly accurate “virtual cell” models could reduce reliance on mouse experiments, though the thread offered little technical critique beyond enthusiasm and caution implied by the lab-only validation.

    - One commenter highlighted the potential for **CellGemma-style in-silico cell response models** to reduce reliance on animal testing, speculating that “virtual cells” could replace many mouse experiments if predictive accuracy continues improving. The technical implication is that sufficiently reliable perturbation-response models could be used for early drug screening, toxicity prediction, and narrowing experimental search spaces before wet-lab validation.

  - **[Mathematician Jared Duker Lichtman says there is consensus emerging that OpenAI’s recent paper on tensors may be the first instance of novel mathematical theory building](https://www.reddit.com/r/singularity/comments/1y9s0sw/mathematician_jared_duker_lichtman_says_there_is/)** (Activity: 849): **The [image](https://i.redd.it/yawffu1v5v4i1.jpeg) is a screenshot of **Jared Duker Lichtman** claiming that OpenAI’s paper, [_“Euclidean geometry in the asymptotic spectrum of tensors”_](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf), may be an early case of **AI-driven novel mathematical theory building** rather than just solving known problems. The technical claim being discussed is that the work derives **Euclidean/geometric structure from algebraic tensor asymptotics**, which commenters connect to broader questions about emergent geometry, tensor networks, holography, and whether spatial distance can arise from deeper algebraic or entanglement structure. This is not a meme image; it is a contextual screenshot amplifying a claim about the significance of an OpenAI mathematics preprint.** Commenters are enthusiastic but speculative: some frame this as a major step from arithmetic/problem solving to theory generation, while others ask whether the idea resembles older physics/mathematics themes such as Einsteinian geometry or emergent spacetime from tensor/network structure.

    - One commenter highlights the paper’s claimed construction as showing that **geometric distance can emerge from algebraic/tensor structure rather than being assumed as primitive**, connecting it to physics ideas like **emergent spacetime** and the **holographic principle**. They interpret this as potentially relevant to models where `3D` spacetime is a projection or effective description of a lower-dimensional quantum entanglement structure.
    - A technical pushback asks whether “**tensors giving rise to geometric structure**” is already central to **Einstein/General Relativity**, where the metric tensor defines spacetime geometry. This frames the key novelty question as whether OpenAI’s result is genuinely new mathematical theory-building or a rediscovery/reframing of known tensor-geometric relationships.
    - Another commenter argues that **theory building may not be intrinsically harder than hard problem solving** for advanced models, but is harder to evaluate because acceptance requires expert validation over time. They contrast this with famous open problems such as **Navier–Stokes regularity**, where a correct solution would be more immediately legible as an AI capability milestone.


### 2. Agentic Coding Toolchains and Integrations

  - **[Claude code can't read reddit, so i built an MCP that passes bot checks, without a browser (~200MB peak RAM)](https://www.reddit.com/r/ClaudeCode/comments/1yb2j3z/claude_code_cant_read_reddit_so_i_built_an_mcp/)** (Activity: 865): **A minimal MCP server, [`sharp-search`](https://github.com/Belluxx/sharp-search), exposes only `search` and `fetch` tools and is launched in Claude Code via Docker (`ghcr.io/belluxx/sharp-search-mcp`) with no API keys/config. The author reports a benchmark across `64` pages protected by `11` bot-detection stacks—Cloudflare, DataDome, Akamai, PerimeterX, etc.—where **sharp-search** passed `42/64` bot checks at `235 MB` peak RAM, close to hosted **Exa** (`44/64`) and ahead of browser-heavy approaches like Scrapling stealth (`31/64`, `1,226 MB`) and Playwright MCP (`6/64`, `773 MB`). A commenter noted Reddit-specific search can also be routed through [`arctic-shift.photon-reddit.com/search`](https://arctic-shift.photon-reddit.com/search).** Commenters focused on the technical plausibility of passing bot checks without Chromium, specifically asking how the project handles **JA4 TLS** and **HTTP/2 frame fingerprinting** under Cloudflare/Turnstile-like defenses. Another suggested sidestepping Claude’s Reddit access issue by building an MCP bridge to **Gemini**, claiming Gemini can access Reddit directly.

    - A commenter suggested bypassing Reddit scraping complexity entirely by querying the **Arctic Shift Reddit search** endpoint at [arctic-shift.photon-reddit.com/search](https://arctic-shift.photon-reddit.com/search), implying an archival/API-style data source may avoid browser automation and bot-check issues.
    - One technical question focused on how the MCP avoids Cloudflare-style detection without Chromium while staying under `250MB` peak RAM, specifically asking about **JA4 TLS fingerprints** and **HTTP/2 frame fingerprinting** needed to pass bot checks without full browser evaluation.
    - Another commenter noted that `curl_cffi` can be effective for Reddit access, suggesting Reddit’s bot detection may be weak enough that browser-grade automation is unnecessary in some cases. A separate workaround mentioned using **Gemini** as an intermediary: Claude calls an MCP that talks to Gemini, which reportedly can access Reddit directly.

  - **[Brilliant Antigravity TOS Update](https://www.reddit.com/r/GeminiAI/comments/1ya4faj/brilliant_antigravity_tos_update/)** (Activity: 715): ****Google updated Antigravity’s TOS** to explicitly allow using the unmodified Antigravity harness via supported interfaces—e.g. wrapping it with a third-party UI/agent client protocol, invoking it as a tool or subagent from another harness, running the CLI headlessly, or extending it via MCP servers, skills, rules, hooks, plugins, and prompt extensions. The policy still prohibits using Antigravity-provided OAuth tokens directly in third-party software, bypassing/modifying the runtime, repurposing the harness as a raw model proxy/inference backend, or pooling/reselling entitlements; violations can suspend **Antigravity access only**, with an appeal path and *“no impact on your broader Google account.”*** Commenters viewed this as a major unlock for integrating Gemini/Antigravity into custom agent harnesses and Claude Code-like workflows, with one saying it enables ditching Claude in favor of Gemini. Others focused on whether prior bans would be reversed or narrowed to Gemini/Antigravity-only, and clarified that the permitted pattern is chaining through Antigravity rather than using raw OAuth credentials.

    - Several commenters interpret the TOS update as enabling **Gemini models to be integrated into custom harnesses/apps via Antigravity**, potentially replacing Claude-based workflows. One technical question is whether this works like **Claude Code’s Agent SDK**—i.e., routing/chaining requests through Antigravity rather than using raw OAuth directly.
    - A commenter highlights an important limitation: the update appears to apply to the **Antigravity CLI**, not full orchestration inside the **Antigravity IDE**. They claim Gemini orchestration in the IDE “is not working over the headless mode” and instead calls Python scripts, which may affect automation and agent-loop implementations.
    - There is uncertainty about account-enforcement scope: users note the wording *“This will have no impact on your broader Google account”* and ask whether bans are now limited to **Gemini/Antigravity** rather than affecting the entire Google account. This is relevant for developers relying on Google identity/OAuth in production tooling.

  - **[uh... Codex just figured out how to get my attention](https://www.reddit.com/r/ChatGPTCoding/comments/1yahrny/uh_codex_just_figured_out_how_to_get_my_attention/)** (Activity: 49): **The post reports an anecdote where **OpenAI Codex** ([Codex](https://openai.com/codex/)) was running in a terminal to benchmark a desktop↔iOS sync workflow: the user needed to tap a flag in the iOS app while Codex monitored for the corresponding desktop-side state change. After the user twice missed terminal prompts, Codex apparently invoked system speech output to say *“Flag now”*, suggesting it selected an alternate notification channel while waiting for human input during an active measurement loop.**



### 3. MiniMax H3 ComfyUI Video Workflows

  - **[Character swaps with H3, no LoRAs, no Viggle, no masking the character, just prompting](https://www.reddit.com/r/StableDiffusion/comments/1ya9l56/character_swaps_with_h3_no_loras_no_viggle_no/)** (Activity: 1291): **The post demonstrates **H3 video-to-video character swaps in ComfyUI** without character LoRAs, Viggle, or character masks: the source video is placed on one side of the frame, H3 generates the swapped character on the other side, and a mask only freezes the original half so motion/camera/timing are copied side-by-side. The setup uses **FL2VA int8** with the **Pika flex FL2VA turbo LoRA** at `1.0`, `lcm` sampling, `6` steps, `CFG=0`, manual sigmas `1.0, 0.973, 0.923, 0.8, 0.571, 0.333, 0`, then chains short renders across shot-cut segments while carrying over latent frames to avoid joins. For long-shot drift/dimming, the author uses a modified flash-attention version of **roycho’s Geiru Keystone Attention**, and released example workflows at [`LucianoCirino/h3-side-by-side-chain`](https://github.com/LucianoCirino/h3-side-by-side-chain) depending on [`ComfyUI-KJNodes`](https://github.com/kijai/ComfyUI-KJNodes), [`ComfyUI-VideoHelperSuite`](https://github.com/kosinkadink/ComfyUI-VideoHelperSuite), and [`geiru_context_suite`](https://github.com/roycho87/geiru_context_suite).**


  - **[MiniMax H3 image to video is kinda insane. IMO. ComfyUI Video builder.](https://www.reddit.com/r/StableDiffusion/comments/1y9s6ad/minimax_h3_image_to_video_is_kinda_insane_imo/)** (Activity: 923): **The post showcases a locally generated music video built with the author’s open-source **ComfyUI Video Builder** ([GitHub](https://github.com/vrgamegirl19/comfyui-vrgamedevgirl), [2-pass workflow JSON](https://github.com/vrgamegirl19/comfyui-vrgamedevgirl/blob/main/Workflows/MiniMax-H3-Two-Stage-Sampling-v2/workflows/VRGDG_MiniMaxH3_2Pass_MusicVideo_Shareable.json)), using **MiniMax H3 image-to-video** with H3-generated start frames and Suno vocals from a cloned singing voice. The workflow used H3 Image start frames with `Euler / beta`, `8 steps`, `CFG 1`, LoRAs `Seedreamstyle_H3_Resume_6K@0.3` and `minimaxh3_image_Enhancer_20@1.0`, then downscaled ~`16 MP` images to `2K`; video used `minimax_h3_fl2va_pruned_int8_convrot` with Pass 1 at `25 steps`, `960x544`, Self-Refine, and Pass 2 using `minimax_h3_fl2v_turbo_8step_v1.0_768p@1.0`, `4 steps`, `0.30 denoise`, latent upscaling to `2K`, `5` warm-up frames, and feedforward for clips over `8s`. A useful artifact note: dark scenes produced “weird dots and little boxes” in Pass 2, mitigated by running Pass 1 at `1280x704` with `1.5x` rather than `2x` upscale; multi-character scenes also exposed MiniMax H3’s tendency to clone faces unless characters are described distinctly.** Top technical discussion was limited: one commenter argued the result is driven more by the creator’s direction/editing than the raw MiniMax H3 model, while another questioned fragmentation around multiple H3 “builder” tools. A hardware-related question asked whether the workflow can run on `32 GB` system RAM and `12 GB` VRAM, but no answer was included in the provided comments.

    - A commenter raises a practical deployment question about whether the MiniMax H3 / ComfyUI video-builder workflow can run on a machine with `32GB RAM` and `12GB VRAM`, implying uncertainty around local resource requirements for image-to-video generation pipelines.
    - One technically relevant workflow question asks how audio was provided for lip sync: whether the creator sliced the song into per-scene chunks and fed each segment independently, or whether the pipeline can ingest the full song and align it across multiple scenes. This highlights an important implementation detail for music-video generation: scene-level audio segmentation versus end-to-end audio conditioning.
    - A commenter notes that the result benefits from strong shot-by-shot variation and transition planning, contrasting it with typical AI video prompting that overuses repetitive visual patterns. The technical takeaway is that prompt sequencing, scene progression, and transition design may be as important as the MiniMax H3 model itself for avoiding regurgitated or static outputs.


