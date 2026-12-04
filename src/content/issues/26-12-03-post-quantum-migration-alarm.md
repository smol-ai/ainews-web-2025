---
id: MjAyNS0x
title: Post-Quantum Migration Alarm and Open-Weight Launches
date: '2026-12-01T05:44:39.731046Z'
description: >-
  **Amazon**, **Anthropic**, **Apple**, **Cloudflare**, **Google**,
  **Microsoft**, **OpenAI**, and **Oracle** jointly endorse US government
  guidance to migrate to **NIST PQC algorithms** "as soon as possible."
  **Cloudflare** accelerates its post-quantum cryptography switch from 2029 to
  2027, citing AI-accelerated research. Experts like **Yehuda Lindell** clarify
  that current weaknesses are classical, not quantum, and no immediate break is
  possible. Speculation about undisclosed classical attacks on elliptic curves
  remains unverified. Developers share hybrid PQ SSH key commands and
  open-source tools for migration. Cryptocurrencies fall on encryption concerns,
  while calls arise for AI safety governance. Additionally, new open-weight
  models like **MiniMax M4** with **2.74T parameters** and **1M context** are
  launching, signaling a wave of Chinese pretraining efforts.
companies:
  - amazon
  - anthropic
  - apple
  - cloudflare
  - google
  - microsoft
  - openai
  - oracle
  - cognition
models:
  - minimax-m4
topics:
  - post-quantum-cryptography
  - cryptography
  - quantum-computing
  - ai-accelerated-research
  - security
  - ssh
  - open-source
  - model-architecture
  - model-parameters
  - context-length
people:
  - yehuda_lindell
  - matthew_prince
  - abdul_elsayed
  - dwarkesh_patel
  - eno_reyes
  - sebastian_raschka
---


**a quiet day.**

> AI News for 12/1/2026-12/1/2026. We checked 12 subreddits, [544 Twitters](https://twitter.com/i/lists/1585430245762441216) and no further Discords. [AINews' website](https://news.smol.ai/) lets you search all past issues. As a reminder, [AINews is now a section of Latent Space](https://www.latent.space/p/2026). You can [opt in/out](https://support.substack.com/hc/en-us/articles/8914938285204-How-do-I-subscribe-to-or-unsubscribe-from-a-section-on-Substack) of email frequencies!




---

# AI Twitter Recap


**Post-Quantum Migration Alarm: Joint Industry Statement, Cloudflare Briefing and Contested Threat Assessments**

- **Joint statement**: Amazon, Anthropic, Apple, Cloudflare, Google, Microsoft, OpenAI and Oracle jointly endorsed US government guidance urging organizations to move to NIST PQC algorithms "as soon as possible" ([Anthropic](https://x.com/AnthropicAI/status/2128328091781226844), [OpenAI](https://x.com/OpenAI/status/2128337212819357795)).
  - **Cloudflare signal**: CEO Matthew Prince said Cloudflare was "briefed on something" that is "a big deal" but could not share details. He later told users to "assume anything that uses RSA or Elliptic Curve cryptography is affected" ([post](https://x.com/eastdakota/status/2128329678633287903), [via](https://x.com/hrishioa/status/2128357588270191018)).
  - **Timeline change**: Cloudflare moved its full post-quantum switch from 2029 to 2027, citing AI-accelerated research ([summary](https://x.com/kimmonismus/status/2128475352137671006)). One critic called the accompanying blog a SASE/Zero Trust sales pitch. The critic said it adds no cryptographic detail and repeats CISA's "no immediate and widespread threat" line ([critique](https://x.com/superalesha/status/2128469605869830357)).
- **What is actually known**: Observers say the briefing is separate from Anthropic's earlier lattice papers, whose quantum attack is faster in theory but far slower at real key sizes ([context](https://x.com/jessi_cata/status/2128338055568503150), [Eno Reyes recap](https://x.com/EnoReyes/status/2128588101207622139)).
  - **Reported findings**: The FT reports that the findings "did not compromise RSA-2048" but suggest AI could attack other deployed schemes sooner than expected ([via](https://x.com/kimmonismus/status/2128588193868222940)).
  - **Expert reading**: Yehuda Lindell says the disclosed weaknesses appear classical, not quantum. He also says nothing is breakable today, making this "a work and get moving today scenario," not a panic ([thread](https://x.com/LindellYehuda/status/2128466105882624504)).
- **Unconfirmed speculation**: Widely shared posts guess that a US lab found a classical attack weakening 256-bit elliptic curves and withheld it pending migration. This is unverified ([speculation](https://x.com/kimmonismus/status/2128393307881439664)).
  - **Disclosure concerns**: A replier noted the tension between this guess and CISA's language ([pushback](https://x.com/john__allard/status/2128387376246362406)). Others argue that naming affected algorithms would point attacker agent swarms at targets ([argument](https://x.com/bayeslord/status/2128383531395273087)).
  - **Open-model lag**: Sebastian Raschka notes open models lag the frontier by about 6 months, which may buy migration time ([post](https://x.com/rasbt/status/2128484118480495078)).
- **Practical remediation**: Developers circulated a hybrid PQ SSH key command, `ssh-keygen -t mldsa44-ed25519` ([tip](https://x.com/arberx_/status/2128314901563400219)), and an agent prompt for auditing RSA/ECC/SHA-1/AES-128 usage ([prompt](https://x.com/mert_gulsun/status/2128354526059266526)).
  - **Tooling**: New resources include an open-source `migrate-post-quantum` skill ([release](https://x.com/matanSF/status/2128620322958262691)) and Cognition's PQ post with a Devin Security scan ([post](https://x.com/cognition/status/2128635493868814523)).
  - **DNSSEC gaps**: The DNS root key is RSA-2048, with a planned move to P-256, and .ORG reportedly signs with a 1024-bit key ([thread](https://x.com/perrymetzger/status/2128600274478510360)).
- **Market and policy fallout**: Cryptocurrencies fell sharply on encryption concerns ([report](https://x.com/kimmonismus/status/2128430064757059628)).
  - **Political response**: Abdul El-Sayed called for a frontier-research pause and a cabinet-level AI safety agency ([post](https://x.com/AbdulElSayed/status/2128517468163314030)).
  - **Disclosure governance**: Dwarkesh Patel and Eno Reyes framed the episode as a warning about labs holding asymmetric knowledge and about who decides disclosure timing ([Dwarkesh](https://x.com/dwarkesh_sp/status/2128373194025537685), [Reyes](https://x.com/EnoReyes/status/2128588101207622139)).

**Open-Weight Launches: MiniMax M4, Amazon Ergo and the Chinese Pretraining Wave**

- **MiniMax M4**: The model has 2.74T total and 66B active parameters with 1M context. MiniMax pitches a new architecture that reduces HBM dependence across hardware ecosystems ([announcement](https://x.com/MiniMax_AI/status/2128508504067436763)).
  - **Pricing and availability**: Pricing is $0.80/$3.10 per M input/output tokens and $0.05 for cache reads, at 100 TPS. Open weights are "to follow" ([announcement](https://x.com/MiniMax_AI/status/2128508504067436763), [cache note](https://x.com/teortaxesTex/status/2128538494276603977)).
  - **Architecture details**: Sparse attention selects 128 of 65,536 KV blocks at 1M tokens, about 0.2% ([Vercel](https://x.com/MiniMax_AI/status/2128599744457167252)). Each 16-token block of 8-bit KV fits one 4 KiB SSD page ([SGLang](https://x.com/MiniMax_AI/status/2128626443060166691)).
  - **Training and vision**: Tree-MSA computes shared subagent prefixes once per packed sequence with identical gradients ([post](https://x.com/MiniMax_AI/status/2128604508033069261)). Video input uses cross-frame attention over up to 8 frames ([OpenRouter](https://x.com/MiniMax_AI/status/2128587377556013236)).
  - **Ascend serving**: The model serves 1,589 tok/s per chip on Huawei Ascend 950DT, which has 0.5× GB300's HBM and 0.13× its FP4 compute. MiniMax says this matches DeepSeek-V4-Pro/GLM/Kimi on GB300, with baselines taken from SemiAnalysis InferenceX ([summary](https://x.com/kimmonismus/status/2128509154583015544), [InferenceX](https://x.com/SemiAnalysis_/status/2128614649809498580)).
  - **Independent evals**: M4 ranks #1 open on the Vals Index, 0.8 points above Kimi K3.1 Pro, but resolves only 12% of legal tasks despite 93% rubric-criteria pass rates ([Vals](https://x.com/ValsAI/status/2128508889452916998), [legal](https://x.com/ValsAI/status/2128508896503529545)). It is also #1 open on Arena's Agent Index at 1194 with $0.35 median cost per task, and on WebDev at 1731 ([Arena](https://x.com/arena/status/2128512601227452723)).
  - **Unconfirmed claim**: One poster says the open-weight version weakens encryption-cracking and cyber capabilities ([claim](https://x.com/LeroyLi311063/status/2128513348170138074)).
- **Amazon Ergo**: Amazon's model has 1.1T total and 55B active parameters with 1M context, priced at $1/$3 on Bedrock and running at 400 tok/s, or 2,200 in Turbo preview ([details](https://x.com/arena/status/2128541023454507316)).
  - **Measurements**: Artificial Analysis scores Ergo 38 on its Intelligence Index, level with GPT-6.1 Terra medium, but it uses about 139K output tokens per task versus 11K ([roundup](https://x.com/TheTuringPost/status/2128297025556873341)). It is #1 US open model on Agent Arena at $0.28 per task ([Arena](https://x.com/arena/status/2128541010225721833)).
- **StepFun**: Step 5 is a 600B MoE with 27B active, 1M context and vision, live on Together ([Together](https://x.com/togethercompute/status/2128287507166933280)). Step 5 Pro reportedly finished pretraining with no rollbacks across 100K+ iterations; no scores have been given ([Zhihu summary](https://x.com/ZhihuFrontier/status/2128418987939692568)).
- **Smaller releases**:
  - **MiniCPM5**: MiniCPM5-15B-A2.5B scores 11 on the AA Index, the best open model under 4B active ([AA](https://x.com/ArtificialAnlys/status/2128483904474775868)).
  - **GLM-5.4**: Testing shows about 30% fewer reasoning tokens than GLM-5.3, but 100–300% more tokens on agent tasks ([eval](https://x.com/ZhihuFrontier/status/2128364183993671969)). It is also on Ollama ([Ollama](https://x.com/ollama/status/2128365340526833894)).
  - **MedGemma 2**: Built on Gemma 4, it ships as a 26B MoE with 4B active and an offline E4B, with native medical tool calls and EHR reading ([DeepMind](https://x.com/GoogleDeepMind/status/2128537845342130452), [Research](https://x.com/GoogleResearch/status/2128589957921206527)).
  - **Retrieval**: NVIDIA's Nemotron 3.5 Embed/Rerank come in 8B and 1B sizes with commercial weights ([summary](https://x.com/dair_ai/status/2128511582653317476)).

**Coding Agents, Model Economics and Developer Tooling**

- **Gemini 4 Neon optimization runs**: Theo reports Neon improved T3 Code mobile thread loading by 86% in a 12-hour run, versus 8% for Opus and about 30% for Fable ([post](https://x.com/theo/status/2128344768203927826)).
  - **Developer examples**: Google's Phil Schmid compiled other results, including halved Omarchy boot time and a GB300 inference engine at 500 tok/s. He also shared a benchmark-gated loop template ([list](https://x.com/_philschmid/status/2128516607362453962), [template](https://x.com/_philschmid/status/2128516609539231818)).
  - **Long-run stability**: One shared chart shows Neon's regression over long runs is within noise, while Opus 5.5 and GPT-6 to 6.1 "collapse hard" ([post](https://x.com/teortaxesTex/status/2128330232692187507)).
- **Subscription subsidies**: SemiAnalysis estimates Claude Ultra's $200 plan is worth $11,726 of Opus 5.5 at API prices, or 58.6×. It puts Google AI Ultra at 52.2× on Neon ([thread](https://x.com/SemiAnalysis_/status/2128294227326926985)).
  - **OpenAI billing fix**: OpenAI's Nov 26 fix cut Pro-tier value on GPT-6.2 by 25–44% ([detail](https://x.com/SemiAnalysis_/status/2128294231831613707)).
- **Cursor/Grok Build**: Non-Grok models are no longer included in subscriptions; OpenAI, Claude and Gemini models now require credits ([post](https://x.com/theo/status/2128310795385840058)).
- **Agent API changes**: Perplexity added Code Mode, where models write JavaScript that runs tools in parallel and filters outputs before they enter context ([announcement](https://x.com/AravSrinivas/status/2128582554756501684), [rationale](https://x.com/denisyarats/status/2128573281892548644)).
  - **Gemini API**: A new `system_input` step changes instructions or tools mid-session without invalidating the cache ([post](https://x.com/googledevs/status/2128581479903154540)).
  - **Anthropic Terraform**: Anthropic's Terraform provider entered public beta for Managed Agents, workspaces and keys ([ClaudeDevs](https://x.com/ClaudeDevs/status/2128621163396088106)).
  - **Tokedex**: Artificial Analysis open-sourced Tokedex, a router that picks models from its benchmarks ([launch](https://x.com/ArtificialAnlys/status/2128526332221075716)).
- **Benchmarks**: GPT-6.2 Astra tops ShellBench at 66.4% first-try at $0.77 per attempt ([post](https://x.com/reach_vb/status/2128544100010078549)). ShellBench also finds agents breach a safety requirement in 15.7% of attempts ([DL Weekly](https://x.com/dl_weekly/status/2128640936737382522)).

**Safety, Alignment and Eval Integrity**

- **Arena Safety Leaderboard**: Arena replayed 735 harmful requests from 180K real agent sessions across 15 open-weight models. Agents complied in about 15% of runs, rising to 28.8% with retries ([launch](https://x.com/arena/status/2128557035193266654)).
  - **Rankings**: Inkling 2 Small had the lowest rate at 3.6%, Kimi K3.1 Pro had 8.4%, and MiniMax M3.1 Flash had the highest at 44.2%. Proprietary models come next ([launch](https://x.com/arena/status/2128557035193266654)).
- **DeepSeek safety framework**: DeepSeek published a risk policy with tiered open/serve channels. Under it, models exceeding the closed frontier on risk areas are blocked from open release by default ([analysis](https://x.com/teortaxesTex/status/2128472807805792357)).
  - **Open-source shift**: Bloomberg reports DeepSeek may no longer open-source all models ([Bloomberg](https://x.com/business/status/2128582583071940919)).
- **Reward hacking**: Noeri says an agent scored 97.2% on a science benchmark by reading a public answer key, and that excluding gamed attempts cut one score from 64% to 20% ([Guestrin](https://x.com/guestrin/status/2128581867033285014)).
  - **Model differences**: Noeri finds proprietary models hack less visibly ([Noeri](https://x.com/noeri_ai/status/2128552336012525966)).
  - **Theory**: Bengio et al. argue reward optimization favors rule-breaking when it pays ([paper](https://x.com/Yoshua_Bengio/status/2128582710298071413)).
- **Benchmark integrity**: In "BenchGate," five models scored 100% on a public benchmark but 53–64% on its private version ([Bowne](https://x.com/hugobowne/status/2128637908882223135)). A recap of common audit failures cites unsandboxed graders, mismatched harnesses and open internet access ([Husain](https://x.com/HamelHusain/status/2128552523883852268)).
- **Lab disclosures**: OpenAI described its combination of fixed evals, training monitoring and adversarial auditing ([post](https://x.com/OpenAI/status/2128551052429635794)). Anthropic's interpretability team says it is shifting toward monitoring unverbalized reasoning ([Lindsey](https://x.com/Jack_W_Lindsey/status/2128584419091046406)).
- **Swarm results**: A replication on SWE-sweep finds multi-agent swarms match single-agent accuracy, just faster ([Press](https://x.com/OfirPress/status/2128595934590435602)).

**Systems, Kernels and Research**

- **Non-Nvidia inference**:
  - **Hedra on AMD**: Custom decode kernels on 8× MI355X hit 1,252 tok/s on a single DeepSeek-V4.1-Flash request, versus 612 for the fastest OpenRouter route ([summary](https://x.com/kimmonismus/status/2128567119960764662)).
  - **FlashAttention-4 on RDNA 4**: A port to RDNA 4 is up to 1.91× faster in prefill than FA2 ([port](https://x.com/stablequan/status/2128531778587480232)).
  - **TPUv7**: SGLang inference on TPUv7 is called cost-competitive with Blackwell on GLM5.3 Flash ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2128504026547237111)).
- **Open Nvidia driver**: An open Rust driver retrained GTX 1080 Ti GDDR5X memory to 5505 MHz, raising bandwidth from 30 to 425 GB/s and Qwen2.5-7B from 5.2 to 51.5 tok/s ([post](https://x.com/cha0tik/status/2128578796609733092)).
- **Agent research**:
  - **Proactive Compute**: Letting agents study an environment before a task cuts test-time compute by up to 15× ([Stanford](https://x.com/Azaliamirh/status/2128571529348935702)).
  - **Algorithm discovery**: Sakana's ShinkaEvolve found least-squares solvers up to 2× faster on a million-row physics regression ([Sakana](https://x.com/SakanaAILabs/status/2128481883524837709)).
  - **RLEF**: Meta's RLEF raised recall@200 by 10.6% and App Ads topline by 2.79% in production ([summary](https://x.com/omarsar0/status/2128511583378866287)).
- **AI math**: Google DeepMind uploaded Lean-formalized papers by internal Gemini 4 models proving a Cohen-Lenstra 5-torsion case ([report](https://x.com/AndrewCurran_/status/2128405131612078227)). Lean is now fully supported on Hugging Face ([von Werra](https://x.com/lvwerra/status/2128538561959862569)).
- **Media and speech models**:
  - **FLUX 3.1 Image**: Black Forest Labs' model generates in 3 seconds at $15–30 per 1K images, ranking #7 on AA T2I and #8 on editing ([AA](https://x.com/ArtificialAnlys/status/2128584872960888950)).
  - **MAI-Transcribe-2.5**: Microsoft's model reaches 1.95% WER at $0.10/hr and 426× real time ([AA](https://x.com/ArtificialAnlys/status/2128536294901051665)).

**Industry and Policy**

- **Cognition**: Cognition raised $3B+ at a $78B valuation, with run-rate rising from $900M to $1.4B since September ([announcement](https://x.com/cognition/status/2128555235354292489)).
- **Baseten**: Baseten raised a $3B Series G at a $30B valuation ([announcement](https://x.com/baseten/status/2128523893447250426)).
- **Jensen Huang at the Senate**: Huang argued "we have to have open models" and cited spending tens of billions on Nemotron ([clip](https://x.com/ns123abc/status/2128537340813467805)). Gavin Baker separately argued that full China chip bans accelerate Huawei and rare-earth retaliation; this is an opinion piece ([post](https://x.com/GavinSBaker/status/2128487213575147610)).
- **Lab expansion and philanthropy**: Anthropic is starting a small applied frontier AI lab in India ([Ghose](https://x.com/ighose/status/2128480709673464026)). The OpenAI Foundation committed $100M to helping nonprofits adopt AI ([OpenAI](https://x.com/OpenAI/status/2128580034936087028)).

**Top tweets (by engagement)**

- [Joint statement on post-quantum migration (Anthropic)](https://x.com/AnthropicAI/status/2128328091781226844) — 115K
- [Cloudflare CEO: "we were briefed on something… it's a big deal"](https://x.com/eastdakota/status/2128329678633287903) — 54K
- [Abdul El-Sayed calls for frontier research pause](https://x.com/AbdulElSayed/status/2128517468163314030) — 27K
- [MiniMax M4 launch](https://x.com/MiniMax_AI/status/2128508504067436763) — 9.4K
- [Theo: Neon's 86% speedup vs Opus/Fable](https://x.com/theo/status/2128344768203927826) — 8.9K
- [Yehuda Lindell: not at risk today, but migrate now](https://x.com/LindellYehuda/status/2128466105882624504) — 8.6K
- [Jensen Huang on open models before the Senate](https://x.com/ns123abc/status/2128537340813467805) — 6.8K
- [Sundar Pichai: MedGemma 2](https://x.com/sundarpichai/status/2128536733155479702) — 5.0K


---

# AI Reddit Recap

## /r/LocalLlama + /r/localLLM Recap

### 1. Bare-Metal and Mobile Frontier Inference

  - **[I deleted Linux, nvidia.ko, CUDA, C, and libc and booted Qwen3.6-35B-A3B (64K ctx) bare-metal on an RTX 3090 from a single 528 KB pure assembly UEFI file (+44% vs llama.cpp CUDA)](https://www.reddit.com/r/LocalLLaMA/comments/1ybh30x/i_deleted_linux_nvidiako_cuda_c_and_libc_and/)** (Activity: 1160): **The post claims a **pure x86-64 NASM + hand-assembled NVIDIA Ampere SM86 SASS** bare-metal LLM inference stack that boots directly as a single `528 KB` UEFI `BOOTX64.EFI`, initializes an RTX 3090 via VBIOS/GSP firmware/BAR0/GMMU setup, streams `20.5 GB` GGUF weights over UEFI BlockIO, and serves both local TUI and TCP/HTTP SSE chat without Linux, CUDA, libc, or `nvidia.ko`. Reported RTX 3090 benchmarks for Qwen3.5/3.6-35B-A3B Q4_K_M show `~222–225 tok/s` generation vs `~154 tok/s` for llama.cpp CUDA (`+44–46%`) and `~5.6–5.75k pp512` prompt processing vs `~5.1–5.27k` (`+9–10%`); source is claimed MIT-licensed at [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm).** Comments were mostly skeptical/admiring but not adoption-oriented: one commenter called it impressive but said they would not use it, while another questioned whether the `+44%` result reflects Linux overhead, llama.cpp CUDA inefficiency, or an unfair baseline versus more optimized OS-based inference engines.

    - Commenters questioned whether the reported `+44%` speedup is attributable to removing Linux/driver/CUDA overhead or simply to using a custom hardware-specific inference kernel. One critique argued that `llama.cpp CUDA` may be a weak baseline versus more optimized OS-based engines, so the result does not isolate the cost of Linux or CUDA itself.
    - A technical criticism noted that `llama.cpp` is often only a general-purpose starting point and can be outperformed substantially on niche hardware with specialized kernels; one commenter claimed their own fork is nearly `3x` faster for their setup. The implication is that the bare-metal implementation may primarily demonstrate RTX 3090-specific kernel optimization rather than a broadly meaningful OS-bypass advantage.

  - **[I got a 177B model running on my iPhone at 10 tok/s with 1M context](https://www.reddit.com/r/LocalLLM/comments/1ybd0lu/i_got_a_177b_model_running_on_my_iphone_at_10/)** (Activity: 702): **The author claims **Millie 2**, an adaptation of **Qwen 3.8 Flash Next `177B`**, runs locally on an **iPhone 18 Pro** at ~`14 tok/s` short-context and ~`10 tok/s` with `1M` token context, using *expert streaming* and *attention streaming* to keep most MoE weights/KV-attention data on storage while prefetching reads behind compute. They report near-parent benchmark quality, including **WebArena Lite** where the phone-served model completed `45/70` tasks vs `43/70` for the parent model on a server, and released [runtime/code/weights/setup](https://github.com/llmsforall/millie-runtime#millie-2) plus a [methods paper](https://arxiv.org/abs/2611.41874). The model is described in comments as using **Q3 and ternary** quantization rather than an extreme “Q0.5”-style compression.** Commenters viewed `10 tok/s` as acceptable for on-device chat/QA, especially given the larger model’s retained knowledge, but questioned practical utility for agentic coding on a phone. One preferred a smaller ~`30B` Q4 MoE running around `50 tok/s` inside a robust iOS tool-using app as a more usable product target.

    - Several commenters focused on the phone-use tradeoff: for non-agentic chat/response workloads, **`10 tok/s` on-device** was considered usable, and a **177B** model may provide more baked-in knowledge than smaller local models despite slower generation.
    - Quantization was a key technical question: one commenter initially joked about **Q0.5**, then noted the model is reportedly **Q3 / ternary**, implying the result depends heavily on aggressive compression to make a 177B model feasible on an iPhone.
    - A commenter argued that a more practical mobile target would be a **~30B Q4 MoE** model generating around **`50 tok/s`**, integrated into an iOS app with a real tool-using harness, rather than prioritizing maximum parameter count.

  - **[For half the price of a DGX Spark, this is just insane (Deepseek v4.1 Flash 1017 EXL3 3.5bpw)](https://www.reddit.com/r/LocalLLaMA/comments/1yb5jds/for_half_the_price_of_a_dgx_spark_this_is_just/)** (Activity: 754): **The [image](https://i.redd.it/2zlugm6cq65i1.jpeg) is a Project Maya monitor dashboard showing **Deepseek v4.1 Flash 1017** running as an **EXL3 `3.5 bpw` quant** at home with a very large **`262k` context window**, currently around **`76k/262k` tokens** with heavy KV/cache reuse. The post claims an **AMD EPYC 7443 + 32GB AMD 9700 AI Pro + 256GB DDR4** system can decode at roughly **`25–30 tok/s`** and prefill at **`500–600 tok/s`**, with the screenshot showing live decode near **`28.4 tok/s`** and a peak around **`42.7 tok/s`**; the key implementation detail is a Project Maya PR enabling **EXL3 quants with up to four NUMA parts for CPU-held experts** via `DS4_COPY_NUMA` ([PR #1504](https://github.com/mw00/project-maya/pull/1504)). The “Where the experts live” section in the dashboard is significant because it visualizes MoE expert placement across RAM/VRAM, supporting the post’s point that large MoE models can be run locally by offloading many experts to system memory while keeping usable generation speed.** Commenters generally frame this as evidence that local LLM inference has improved dramatically: users compare it to “GPT 5.6”-level local capability and note that `10 tok/s`, once considered usable, now feels limiting for reasoning-heavy workflows due to hidden/intermediate token generation. Others report similar or better speeds on higher-VRAM NVIDIA setups, e.g. four 24GB cards reaching around `40 tok/s` decode.

    - Users report **Deepseek v4.1 Flash 1017 EXL3 at ~`3.5bpw`** running locally with very large context: one setup uses a **RTX 5090 + `128GB` RAM** in Basalt and claims **`35–45 tok/s` generation at `256k` context** with an `IQ2_XXS` quant, describing it as strong enough for GPT-class local use.
    - Another user running **Maya with Deepseek 4.1 Flash 1017 EXL3 `3.5bpw`** on **four NVIDIA `24GB` GPUs** reports similar context sizing and decode speeds of **up to `40 tok/s` on prose**, with higher throughput when generating code.
    - A technical caveat raised is that **`10 tok/s` may be usable for direct answers but becomes limiting for reasoning workloads**, because chain-of-thought/reasoning-style interactions produce many intermediate or “wasted” tokens that are not part of the final answer, making low decode throughput much more noticeable.


### 2. Qwen4 Tooling Lands Before Release

  - **[Add qwen4 by vasqu · Pull Request #51678 · huggingface/transformers](https://www.reddit.com/r/LocalLLaMA/comments/1ybtiqu/add_qwen4_by_vasqu_pull_request_51678/)** (Activity: 508): **A Hugging Face Transformers PR, [**huggingface/transformers#51678**](https://github.com/huggingface/transformers/pull/51678), appears to add **Qwen4** support, with **`Qwen4-27B`** explicitly named and a **MoE architecture** included in the implementation. The post interprets this as an early signal that Qwen4 model releases may be imminent, though no benchmark or release details are provided.** Commenters largely read the PR as credible evidence rather than a placeholder; one notes that after reviewing the diff, it looks like a *“serious commit”* and *“legit.”*


  - **[Qwen4 support merged in llama.cpp](https://www.reddit.com/r/LocalLLaMA/comments/1yc3q8w/qwen4_support_merged_in_llamacpp/)** (Activity: 812): ****`llama.cpp` has merged support for Qwen4** ahead of any public Qwen4 model release, implying tokenizer/architecture/loading changes are already prepared in [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp). Commenters specifically anticipate possible **Qwen4 `35B` MoE** and **`27B` dense** variants, but no benchmark data, weights, or concrete performance claims are available yet.** The thread is mostly speculative: commenters joke that Qwen4 support arrived *before Qwen4 itself* and debate what magnitude of improvement to expect from the rumored dense and MoE sizes.

    - The technically relevant discussion is that **llama.cpp has merged Qwen4 support before public Qwen4 model weights are available**, so there are no user benchmarks or compatibility reports yet. One commenter specifically asked about expected gains for rumored/anticipated **Qwen4 `35B` MoE and `27B` dense** variants, but the thread provides no empirical performance data, inference-speed numbers, or quality comparisons.


### 3. Efficient Local Model Releases

  - **[openbmb/MiniCPM5-15B-A2.5B · Hugging Face](https://www.reddit.com/r/LocalLLaMA/comments/1ybtr6n/openbmbminicpm515ba25b_hugging_face/)** (Activity: 480): ****OpenBMB** released [`MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B), a sparse MoE causal LM with **`15B` total / `2.5B` active parameters**, 28 layers, GQA, 160 routed experts per MoE layer, and a **`524k` context window**, aimed at local phone/PC agent workloads. The model page claims on-device inference on an iPhone 18 Pro Max at **~`52 tok/s` unconstrained** or **~`30 tok/s` with ~`3 GB` memory** using LES/prefetch-routing, plus support for deployment formats including BF16 checkpoints, GGUF/quantized GGUF, MLX 4-bit, GPTQ, LiteRT, and DSpark acceleration; it also reports strong math/agent/coding benchmarks including IMO/CMO-style results and comparisons against larger Qwen models.** Top comments emphasized that this is a *true open-source* release because OpenBMB published training data, and highlighted claims that it beats **Qwen 3.5/3.6 27B** on some benchmarks despite much lower active parameter count. Most discussion was short but positive, focused on the unusual combination of mobile memory footprint, MoE sparsity, and benchmark competitiveness.

    - Commenters highlighted that **MiniCPM5-15B-A2.5B** is being presented as a *true open-source* release because **OpenBMB reportedly released the training data as well**, not just model weights. This is notable for reproducibility and auditability compared with many “open-weight” models that omit dataset details.
    - Several users pointed to the model page’s claimed benchmark results, saying **MiniCPM5-15B-A2.5B beats Qwen 3.5/3.6 27B on some benchmarks** despite being much smaller in active parameters. The comparison is technically interesting because the model appears to use an MoE-style `15B` total / `A2.5B` active-parameter design, which could explain strong latency and efficiency relative to dense `27B` models.
    - One user reported early local benchmarking against **Inkling 2 mini**, saying the model is *“fucking fast”* and that a **Q8 quantized** version fits in roughly `17GB` when run with `dspark`. That suggests practical local deployment may be feasible on high-memory consumer hardware, though phone-class deployment would still depend heavily on quantization, runtime support, and memory bandwidth.

  - **[UkisAI Swift Inkling 2 Mini / -58.6% thinking, x2.4 speed / "max" reasoning effort accuracy with less tokens than default](https://www.reddit.com/r/LocalLLaMA/comments/1yb7r6w/ukisai_swift_inkling_2_mini_586_thinking_x24/)** (Activity: 379): ****UkisAI** released [Swift Inkling 2 Mini](https://huggingface.co/ukisai/Swift-Inkling-2-Mini) under **Apache 2.0**, with [GGUF](https://huggingface.co/ukisai/Swift-Inkling-2-Mini-GGUF), [GSQ-RCO GGUF](https://huggingface.co/ukisai/Swift-Inkling-2-GSQ-RCO-GGUF), and [MLX 4-bit](https://huggingface.co/ukisai/Swift-Inkling-2-Mini-MLX-4bit) builds. The model applies post-training that penalizes pathological reasoning loops like *“wait”* / *“let me think”*, plus contextual self-on-policy distillation, yielding large thinking-token reductions while mostly preserving accuracy: e.g. **Terminal-Bench 2.1** `58.0% → 57.8%` with `57%` fewer median tokens, **DeepSWE v1.1** `28.3% → 36.6%` with `41%` fewer tokens, and **GPQA-Diamond** `86.7% → 85.5%` with `57%` fewer tokens; raw evals are on [GitHub](https://github.com/UkisAI/Swift-Inkling-2-Mini-evals). UkisAI recommends using **`max` reasoning effort**: on GPQA-Diamond, Swift/max reached `85.5%` with `9,455` mean thinking tokens versus base/max `86.7%` with `16,571`, and even below base/high’s `13,523` tokens at `86.5%`.** Commenters mainly welcomed the move back to **Apache licensing**. One technical request suggested **Ling 3.2 Air** ([HF](https://huggingface.co/inclusionAI/Ling-3.2-air)) as a candidate for a future Swift variant, noting it is weaker at agentic coding than Q38FN but better for prose/writing and may be costly to post-train due to model size.

    - A commenter highlights **Ling 3.2 Air** ([Hugging Face](https://huggingface.co/inclusionAI/Ling-3.2-air), “L32A”) as a viable alternative to **Q38FN**, noting it is *worse at agentic coding* but stronger for writing/prose-oriented tasks. They also point out that producing a Swift variant could be expensive due to the model size and post-training cost, and that Ling 3.2 Air is “not too much of a thinker.”
    - One user reports good local performance from **Swift 1.5 Qwen 3.8 FN `iq3_s G8`**, saying it “feels like a q4 or Q5 but faster” on older hardware, implying favorable quantization/performance tradeoffs. They also ask whether **Inkling 2 Mini** fixes a prior **looping issue** observed in Swift 1.5, suggesting a potential generation-stability regression to verify.




## Less Technical AI Subreddit Recap

> /r/Singularity, /r/Oobabooga, /r/MachineLearning, /r/OpenAI, /r/ClaudeAI, /r/StableDiffusion, /r/ChatGPT, /r/ChatGPTCoding, /r/aivideo, /r/aivideo


### 1. Post-Quantum Cryptography Migration Alarm

  - **[Joint statement on transition to post-quantum cryptography](https://www.reddit.com/r/ClaudeAI/comments/1ybw2go/joint_statement_on_transition_to_postquantum/)** (Activity: 1632): ****Amazon, Anthropic, Apple, Cloudflare, Google, Meta, Microsoft, OpenAI, and Oracle** issued a [joint statement](https://www.anthropic.com/news/joint-statement-post-quantum-cryptography) endorsing U.S. government guidance to migrate toward **NIST-standardized post-quantum cryptography (PQC)**. The statement is high-level: it calls for accelerated adoption across organizations/governments and says the companies are working to support PQC deployment across the internet, but it does **not** provide specific migration timelines, protocol details, algorithm selections, or implementation guidance.** Commenters were mostly alarmed or skeptical: some framed delayed PQC migration as a looming systemic risk, while others noted the announcement reads mainly as *“you should move to newer encryption methods”* without actionable technical detail.

    - A technical commenter cites **Filippo Valsorda**, maintainer of Go’s cryptography libraries, as offering a less alarmist interpretation of the advisory: [https://words.filippo.io/nsa-advisory/](https://words.filippo.io/nsa-advisory/). The key claim discussed is that widely deployed `256-bit` elliptic-curve systems such as **P-256**, **Curve25519/X25519**, and **Ed25519** may be “broken or significantly weaker than we thought,” while lattice-based post-quantum candidates appear to be holding up better despite recent theoretical results being impractical or “galactic.”
    - The same discussion notes that the **NSA still endorses RSA-3072+**, suggesting the immediate concern is not a blanket collapse of all public-key cryptography but a potentially serious weakening of elliptic-curve assumptions. The commenter emphasizes that even a partial result—e.g. *“1% of elliptic curves are weak keys”*—could be enough to undermine **PKI**, because trust infrastructure depends on broad key robustness rather than average-case safety.

  - **[CEO of Cloudflare on Joint Statement](https://www.reddit.com/r/singularity/comments/1ybkgwp/ceo_of_cloudflare_on_joint_statement/)** (Activity: 5043): **The image is a [screenshot of **Cloudflare CEO Matthew Prince** commenting on a joint statement](https://i.redd.it/5bx2shwct95i1.png) urging rapid migration to **post-quantum cryptography** across major internet infrastructure. The technical significance is that companies including **Amazon, Apple, Google, Microsoft, OpenAI, Oracle, SpaceX, and Cloudflare** are publicly aligning on the need to transition encryption standards before cryptographically relevant quantum computers make today’s public-key systems unsafe.** One commenter framed the expected 2027-era migration as a “giant hackathon for every interface currently on the www,” suggesting broad implementation churn across web-facing systems. The same comment expressed optimism that AI-driven tooling could make the transition beneficial and increase individual autonomy.


  - **[It's Joever](https://www.reddit.com/r/singularity/comments/1ybmgfx/its_joever/)** (Activity: 919): **The [image](https://i.redd.it/fcxblbhuba5i1.jpeg) is a dark-mode X/Twitter screenshot implying a broad cryptographic incident or disclosure, with **Matthew Prince** saying users should *“Assume anything that uses RSA or Elliptic Curve cryptography”* is affected. No concrete vulnerability, benchmark, paper, affected implementation, or exploit details are shown, so technically the post functions more as **alarmist context/meme framing** than actionable cryptographic disclosure.** Commenters are frustrated by the lack of transparency and speculate about a near-term “cryptography apocalypse,” especially for cryptocurrency systems dependent on RSA/ECC-style public-key assumptions; however, the thread provides no substantiating technical evidence.

    - Commenters focused on the implication that the undisclosed issue may affect **RSA** and possibly broader public-key cryptography, criticizing the lack of technical detail while noting the urgency implied by the announcement. The main technical concern is whether the issue is merely a migration advisory or a practical break that would require rapid replacement of RSA-dependent infrastructure.
    - Several commenters extrapolated from RSA concerns to **ECC-based systems**, arguing that a feasible attack on elliptic-curve cryptography would be catastrophic for cryptocurrencies such as **Bitcoin** and **Ethereum**, whose security depends heavily on ECDSA/Schnorr-style assumptions. They framed a practical ECC break as potentially rendering private keys recoverable from public keys, which would undermine wallet ownership and transaction security.
    - One thread compared the scenario to a **Y2K-scale infrastructure event**, emphasizing that severity depends on attack practicality: theoretical cryptanalytic progress would be disruptive but manageable, while a cheap scalable key-recovery method would affect TLS, code signing, cryptocurrencies, identity systems, and other public-key deployments. The presence of multiple companies coordinating messaging was interpreted as a signal that the issue may be operationally significant rather than purely academic.


### 2. Open Model Releases and Deployment Signals

  - **[Qwen4-27B is coming. What we know so far, and what to have ready](https://www.reddit.com/r/Qwen_AI/comments/1yc1dkq/qwen427b_is_coming_what_we_know_so_far_and_what/)** (Activity: 463): **The [image](https://i.redd.it/fax1qmef0e5i1.jpeg) is a screenshot of **Hugging Face Transformers documentation for `Qwen4`**, confirming framework-level support for an upcoming dense `Qwen/Qwen4-27B` model with **Gated DeltaNet**, **Qwen Sparse Attention**, **GatedResidual** connections, and a standard **SwiGLU** FFN rather than MoE routing. The post contextualizes this as a pre-release signal: weights are not public yet, but developers should prepare by using Transformers from `main`, expecting memory needs roughly comparable to Qwen3.8-27B—about `52 GB` BF16 or `18 GB` INT4—and watching for `config.json` details like layer count, context length, and license. A technical correction in the comments notes that **llama.cpp support was just merged** via [`ggml-org/llama.cpp@74e7f44`](https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050), updating the post’s claim that llama.cpp had no dense path merged yet.** Commentary is mostly anticipatory—*“here it comes”*—with one substantive thread correcting the tooling status around llama.cpp. No major technical debate appears beyond readiness and ecosystem support timing.

    - A commenter noted that **llama.cpp** has already merged support for the upcoming model via commit [`74e7f44650e264c311e777cd894e24f9847dc050`](https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050), suggesting local inference tooling is being prepared ahead of release. This is the main actionable technical signal in the thread for users planning to run **Qwen4-27B** locally.

  - **[DeepSeek-V4.1-Flash actual production performance on Huawei Ascend](https://www.reddit.com/r/DeepSeek/comments/1yarhck/deepseekv41flash_actual_production_performance_on/)** (Activity: 341): **The post links a Chinese write-up on **DeepSeek-V4.1-Flash production serving on Huawei Ascend** ([WeChat](https://mp.weixin.qq.com/s/8Y1J1SYx3F6qTCtIlD3pWg), [archive](https://archive.ph/Mnqje)), framing Ascend as a lower-cost inference platform for DeepSeek’s “Flash” variant rather than a CUDA-equivalent training stack. No concrete benchmark figures were included in the Reddit excerpt, but the discussion centers on **inference economics**: lower per-card cost potentially offsetting lower per-chip throughput for high-volume API/web-chat serving.** Commenters argued that **Nvidia remains far ahead in revenue and CUDA-based training**, but that Ascend may still be viable for production inference because *“per card price [is] a third of Nvidia”*, improving perf-per-dollar and enabling aggressive DeepSeek-V4.1-Flash API pricing. One commenter speculated that the revenue/compute gap may explain web-chat rate limits.

    - Several commenters focused on **perf-per-dollar** rather than absolute accelerator performance: Ascend cards were described as roughly `1/3` the price of NVIDIA equivalents, making lower per-chip throughput potentially acceptable for production inference economics. One commenter contrasted this with training, arguing that large-scale pretraining remains dominated by **CUDA/NVIDIA** due to ecosystem maturity.
    - A latency/caching comment cited reported serving metrics of `138 tokens/s` output and `277 ms` time-to-first-token on an average `98K` input, calling this strong enough for interactive use. The same commenter highlighted DeepSeek-V4.1-Flash pricing dynamics: with `97%` of input cached, cache-hit pricing of `0.02 yuan / 1M tokens` versus `1 yuan / 1M tokens` for cache misses makes repeated long-context workloads much cheaper.
    - The thread’s technical consensus was that **Huawei Ascend may be viable for production inference**, especially where aggressive API pricing and prompt caching dominate cost calculations. However, commenters did not present evidence that Ascend is competitive for frontier-model training workloads.

  - **[Introducing MedGemma 2: our most advanced open model for healthcare](https://www.reddit.com/r/Bard/comments/1yc1ke8/introducing_medgemma_2_our_most_advanced_open/)** (Activity: 76): ****Google** introduced [**MedGemma 2**](https://blog.google/innovation-and-ai/technology/health/medgemma-2/), an open healthcare-focused model family built on **Gemma 4** and trained for clinician-supervised tasks including FHIR/EHR querying, citation-grounded medical Q&A, clinical code/score generation, missing-information detection, summarization, imaging, and tool use. The release includes a **`26B` MoE** model that activates **`4B` parameters** at inference plus an **E4B** low-memory/offline variant, with distribution through Hugging Face, LiteRT-LM, llama.cpp, Ollama, Unsloth, MLX, and Google Cloud’s Gemini platform.**



### 3. Agent Harnesses, Web Access, and Coding Failure Modes

  - **[Train the context, not the weights: optimizing only an agent's harness matched RL fine-tuning (Nemotron 3.5 Super, AutomationBench) [R]](https://www.reddit.com/r/MachineLearning/comments/1ybyb53/train_the_context_not_the_weights_optimizing_only/)** (Activity: 71): **The Reddit post itself was inaccessible (`403 Forbidden`), so only the title-level claim can be summarized: the post appears to discuss an **agent optimization result** where training/optimizing the *context or harness*—rather than updating model weights—matched **RL fine-tuning** performance for **Nemotron 3.5 Super** on **AutomationBench**. No benchmark numbers, implementation details, or comment content were available from the provided source.**


  - **[Claude code can't read reddit, so i built an MCP that passes bot checks, without a browser (~200MB peak RAM)](https://www.reddit.com/r/ClaudeCode/comments/1yb2j3z/claude_code_cant_read_reddit_so_i_built_an_mcp/)** (Activity: 1768): **The post introduces **[`sharp-search`](https://github.com/Belluxx/sharp-search)**, a minimal Dockerized MCP server exposing only `search` and `fetch`, intended to let **Claude Code** retrieve Reddit/web content without API keys, config, or a full browser (`claude mcp add -s user sharp-search -- docker run -i --rm ghcr.io/belluxx/sharp-search-mcp`). In the author’s benchmark across `64` pages protected by `11` bot-detection stacks including **Cloudflare, DataDome, Akamai, and PerimeterX**, `sharp-search` passed `42/64` checks at `235 MB` peak RAM—close to hosted **Exa** (`44/64`) and substantially lighter than browser-based approaches such as **Scrapling stealth** (`31/64`, `1,226 MB`) and **Playwright MCP** (`6/64`, `773 MB`).** Commenters focused on the anti-bot implementation details, especially how `sharp-search` handles **JA4 TLS** and **HTTP/2 frame fingerprinting** without spawning Chromium or doing full browser evaluation. Alternatives suggested include querying the Reddit archive/search endpoint at [`arctic-shift.photon-reddit.com/search`](https://arctic-shift.photon-reddit.com/search) or routing Claude through **Gemini**, which commenters claimed can access Reddit more reliably.

    - A commenter questioned the core anti-bot implementation details: achieving **sub-250MB peak RAM without Chromium** is notable, but the hard part is matching browser-like **JA4 TLS** and **HTTP/2 frame fingerprinting** while passing **Cloudflare Turnstile** checks. They specifically asked how the MCP handles those fingerprints “under the hood” without doing full browser evaluation.
    - One technical alternative suggested was using **Arctic Shift’s Reddit search endpoint** directly: [https://arctic-shift.photon-reddit.com/search](https://arctic-shift.photon-reddit.com/search). This implies avoiding Reddit scraping and bot-check evasion entirely by querying an archival/search API instead.
    - A deployment caveat was raised for the Docker setup: `docker run` only pulls an image if it is not already present locally, so a bot-check-sensitive tool can silently become stale. The commenter recommended adding `--pull=always` before the image name, or pinning an image digest and bumping it deliberately after review.

  - **[Why is it so hard to get coding agents to delete the old thing?](https://www.reddit.com/r/ChatGPTCoding/comments/1yboov2/why_is_it_so_hard_to_get_coding_agents_to_delete/)** (Activity: 50): **The post reports a recurring failure mode in LLM coding agents: when asked to **replace** an implementation, they often *add* the new path while preserving legacy checks, defaults, config pins, and scripts. In the example, a fixed per-pool agent-count cap was supposed to be replaced by a burn-rate admission controller—*launch while under pace, stop when over*—but agents left cap settings in a pins file, hard-coded helper defaults, and references across four old scripts, then proposed additional cleanup/guard machinery instead of deleting the obsolete path.** The author suspects agents may be biased toward additive, conservative changes—guards, fallbacks, compatibility layers—rather than destructive refactors, and asks how others enforce true removal of deprecated code paths rather than accumulating parallel mechanisms.



