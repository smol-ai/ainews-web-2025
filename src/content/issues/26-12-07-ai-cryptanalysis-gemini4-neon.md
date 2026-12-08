---
id: MjAyNS0x
title: AI Cryptanalysis Reveals Crypto Weaknesses, Gemini 4 Neon Adoption
date: '2026-12-07T05:44:39.731046Z'
description: >-
  **Anthropic** and **OpenAI** confirmed that unreleased models independently
  found weaknesses in cryptographic foundations, affecting **43%** of recent
  certificates and prompting browser vendors like **Chrome** and **Edge** to
  plan deprecations by early 2027. The **NSA** reportedly paused AI cryptography
  research at their request, sparking debate over intelligence oversight.
  **Dario Amodei** outlined five pacing measures for **Anthropic**, while
  **OpenAI** proposed perplexity-gated limits on superintelligence. Federal
  review delayed **GPT 6.2 Astra**'s release due to cyber safeguards. New bills
  like the **ASSURE Act** and **SAFE AI Act** advance safety and licensing
  requirements. Meanwhile, **Gemini 4 Neon** usage grows with **Antigravity**
  hitting **5M weekly active users** and **Replit** adopting Neon as default,
  projecting **10–20% cost savings**.
companies:
  - anthropic
  - openai
  - google
  - microsoft
  - nsa
  - chrome
  - edge
  - replit
models:
  - gpt-6.2-astra
  - gemini-4-neon
topics:
  - cryptanalysis
  - post-quantum-cryptography
  - security
  - model-pacing
  - regulation
  - federal-legislation
  - model-deployment
  - cost-efficiency
people:
  - dario_amodei
  - raphaelmilliere
  - kaepora
  - bgurley
  - leomschwartz
  - _nathancalvin
  - jacobrobinsonjd
---


**a quiet day.**

> AI News for 12/6/2026-12/7/2026. We checked 12 subreddits, [544 Twitters](https://twitter.com/i/lists/1585430245762441216) and no further Discords. [AINews' website](https://news.smol.ai/) lets you search all past issues. As a reminder, [AINews is now a section of Latent Space](https://www.latent.space/p/2026). You can [opt in/out](https://support.substack.com/hc/en-us/articles/8914938285204-How-do-I-subscribe-to-or-unsubscribe-from-a-section-on-Substack) of email frequencies!




---

# AI Twitter Recap


**AI Cryptanalysis Collides with Web PKI, Pacing Proposals and Regulation**

- **Lab-confirmed cryptographic weaknesses**: According to a [Turing Post summary](https://x.com/TheTuringPost/status/2130047352488759538), Anthropic and OpenAI confirmed that unreleased models independently found weaknesses in the mathematical foundations of existing cryptosystems, not just implementation bugs.
  - **Scope**: Neither lab named the algorithm. Both said NIST's post-quantum standards are unaffected and that there is no immediate public threat.
  - **Browser response**: Chrome and Edge plan to stop trusting ECDSA P-256 CA chains on March 15, 2027, and Windows plans to drop P-256 roots on February 23. No official link to the lab disclosures has been made.
  - **Deployment exposure**: P-256 appears in 43% of recently issued certificates. About a quarter of Chrome-trusted TLS certificates chain to affected CAs.
  - **Recommended action**: Operators should replace affected CA chains and use hybrid X25519MLKEM768 key exchange ([sources](https://x.com/TheTuringPost/status/2130047517760819695)).
  - **Disputed attack cost**: One estimate argues that even a rumored cube-root ECC attack leaves about 85 bits of security, costing roughly $10M–$1B per key ([@raphaelmilliere](https://x.com/raphaelmilliere/status/2129565440875561246)).
- **NSA involvement**: Reuters reports that Google, OpenAI and Anthropic paused AI cryptography research at the NSA's request. The agency is reportedly considering clearances, limits on commercial AI cryptographic research and first-look access to major findings.
  - **Researcher pushback**: A cryptographer called on the IACR and universities to oppose continuing intelligence supervision of the field ([@kaepora](https://x.com/kaepora/status/2129705090709967029)).
- **Dario Amodei's pacing commitments**: In a [long reply](https://x.com/DarioAmodei/status/2129813875638100084), Amodei listed five measures Anthropic will support:
  - internal risk assessments
  - mandatory testing and audits
  - embedded evaluators with employee-like access
  - a waiting period to slow the RSI loop
  - safety-blocking release pacing, with preemption as a floor rather than a ceiling
  - **Leaked bill**: He said the leaked federal text was an unfinished attempt to formalize Anthropic's AAIF and that it was too broad on preemption.
  - **Backlash**: Critics framed the involvement as regulatory capture ([@RepThomasMassie](https://x.com/RepThomasMassie/status/2129941016354709886), [@superalesha](https://x.com/superalesha/status/2129814834409594952)).
  - **Hype accountability**: Bill Gurley urged accountability for destabilizing lab announcements ([@bgurley](https://x.com/bgurley/status/2129392834180706687)).
- **OpenAI and industry signals**: OpenAI has proposed perplexity-gated limits on superintelligence capability. It also disclosed a September training pause ([dl_weekly](https://x.com/dl_weekly/status/2129592337097523529)).
  - **Horowitz shift**: On a podcast with Altman, Ben Horowitz said he is "a little worried about how fast it's moving" and called the encryption episode "a canary in the coal mine" ([transcript](https://x.com/AISafetyMemes/status/2129800835655942535)).
- **Government review of releases**: The Information reports that a federal review office delayed the November 17 release of GPT 6.2 Astra and Sol by about a week. The delay reportedly involved cyber-related safeguards and internal political jockeying ([@leomschwartz](https://x.com/leomschwartz/status/2130044583853674718)).
- **New bills**:
  - **California**: The ASSURE Act would require embedded safety auditors. The Keep Human Control of AI Act is also advancing, with both bills co-sponsored by the state Attorney General ([@_NathanCalvin](https://x.com/_NathanCalvin/status/2130022880981418120)).
  - **SAFE AI Act**: A legal analysis argues that the 108-page federal bill would require publication licensing, impose strict liability that extends to fine-tunes, and threaten open weights ([@JacobRobinsonJD](https://x.com/JacobRobinsonJD/status/2129760529937846775)). This is an attributed interpretation.

**Gemini 4 Neon: Adoption, Caching Economics and Rumored Successors**

- **Usage**: Antigravity reached 5M weekly active users, and Google reset Gemini quotas ([@_mohansolo](https://x.com/_mohansolo/status/2129336314948681895)).
  - **Replit default**: Replit made Neon its company-wide default model and projects 10–20% savings versus Opus 5.5 ([@Replit](https://x.com/Replit/status/2129995226194542646)).
  - **Developer value claim**: DHH estimates that his $200/month Ultra subscription produces more than four or five programmers would ([@dhh](https://x.com/dhh/status/2129494369015153107)).
  - **Model-tier argument**: Some argue that "mid" models such as Neon and Opus 5.5 are driving more usage than the slower Carbon and Fable tiers ([@Yuchenj_UW](https://x.com/Yuchenj_UW/status/2129441325888270476)).
- **Caching measurements**: SemiAnalysis found that cache misses fell from about 80% of Neon's running cost to about 40% inside Antigravity ([thread](https://x.com/SemiAnalysis_/status/2129380384475349205)).
  - **Cost impact**: Raising the cache-hit rate from about 70% to about 94% cut cost from $1,129 to $445 per billion input tokens ([detail](https://x.com/SemiAnalysis_/status/2129380386383818876)).
  - **API gap**: The fix has not reached the API. GDPx API runs remain at 86–89% hit rates ([detail](https://x.com/SemiAnalysis_/status/2129380387847557477)).
  - **Google response**: Google says hit rates are up 10–12% and global misses are roughly halved, with more fixes coming ([@_philschmid](https://x.com/_philschmid/status/2129553696359104561)).
- **Internal engineering claim**: Google rewrote the Gemini iOS chat view controller from 64k lines to 6k with Gemini 4 and reports improved metrics ([@joshwoodward](https://x.com/joshwoodward/status/2129386299610267982)).
- **Rumors and critiques (unconfirmed)**:
  - **Successor model**: "Krypton" is rumored to be Google's Fable competitor, with a new "max" reasoning level ([@kimmonismus](https://x.com/kimmonismus/status/2129712497460494671)).
  - **Architecture**: One researcher argues that Gemini 4's off-trend no-CoT reasoning suggests looped architectures ([@AndrewDraganov](https://x.com/AndrewDraganov/status/2129577595230642647)).
  - **Anthropic's unreleased models**: Some users report stealth access to "Opus-Next/Sonnet-Next" with strong iterative refinement ([@teortaxesTex](https://x.com/teortaxesTex/status/2129981384408076372)).

**AI Math, Science and Agent Research**

- **Smooth 4D Poincaré claim**: OpenAI posted six manuscripts from an unreleased model claiming infinitely many exotic 4-spheres ([@TheTuringPost](https://x.com/TheTuringPost/status/2129418276879171709)).
  - **Lean proof status**: The Lean proof covers one exotic sphere using a different argument and does not cover the infinitude claim. An independent build passed, but expert review is pending.
- **Other math results**:
  - **Pace estimate**: One analysis estimates that the last six months produced the equivalent of about 25 years of math progress ([@emollick](https://x.com/emollick/status/2129448409635406039)).
  - **Anonymous proof**: An anonymous sender gave Bhatt and Kollár 4.5M lines of Lean for a problem open for 60+ years ([@kimmonismus](https://x.com/kimmonismus/status/2129846155638980987)).
  - **Expert commentary**: Researchers are publishing remarks on recent AI proofs ([@SebastienBubeck](https://x.com/SebastienBubeck/status/2129606381393330550)).
- **NeDO physics solver**: NVIDIA and DUT report a 110K-parameter learned solver for the implicit Euler equation ([@AnkaHeChen](https://x.com/AnkaHeChen/status/2129458926328639587)).
  - **Training**: Unsupervised training took 98 minutes on one GPU.
  - **Claimed results**: It generalizes from single-layer garments to soft bodies and fracture, is 100× faster than VBD, and runs in WebGPU. An independent summary says "cloth is solved" is a fairer description ([@TheTuringPost](https://x.com/TheTuringPost/status/2129991184982364191)).
- **Agent and harness research**:
  - **Freehand**: Microsoft's minimal bash-only harness beats Codex, Claude Code and Gemini CLI by 5.1% on average while cutting cost by 49%. It hurts weaker models ([@askalphaxiv](https://x.com/askalphaxiv/status/2129881606638956677)).
  - **SWE-PreTrain**: A 22.8M-parameter model trained only on agent traces solves 3 of 91 SWE-bench Verified tasks, and a 905M version solves 34 ([@wenhaocha1](https://x.com/wenhaocha1/status/2129788689173577743)).
  - **Swarm governance**: A DeepMind paper reports that peer juries cut hacked proofs from a majority of a shared library to zero. Colluding coalitions can still purge honest agents ([@omarsar0](https://x.com/omarsar0/status/2129958618309222756)).
  - **Hand-written embeddings**: GPT 6.2 Astra hand-wrote embedding vectors that beat prior state-of-the-art retrieval models ([@jxmnop](https://x.com/jxmnop/status/2129696948122943677)).
- **NeurIPS awards**: Nemotron-Cascade won Best Paper ([@_weiping](https://x.com/_weiping/status/2129849449077956983)). One critic argues its staged RL was an infrastructure workaround already used by GLM-4.5 ([@sun_hanchi](https://x.com/sun_hanchi/status/2129856025012383926)).
- **Eval quality**: A review of about 20 cited benchmarks found impossible tasks and grader errors ([@eugeneyan](https://x.com/eugeneyan/status/2129691693238874302)).
  - **Finance Last Exam**: Applying hard gates cut average scores from 49.8 to 27.6 ([@RyanLeeMiniMax](https://x.com/RyanLeeMiniMax/status/2129443296678461466)).

**Inference Systems, KV Cache and Hardware**

- **MiniMax MFlashKV**: MiniMax open-sourced an NVMe KV-cache engine ([@RyanLeeMiniMax](https://x.com/RyanLeeMiniMax/status/2129608621751505135)).
  - **Memory costs**: The release cites about $220/GB for HBM versus $1.25/GB for SSD.
  - **Latency**: In a 768-session replay, SSD-backed KV matched all-HBM at a 14.2 ms median per output token.
  - **Mechanism**: M4 prefetches blocks two layers ahead. MiniMax reports 39% higher throughput than all-HBM ([@MiniMax_AI](https://x.com/MiniMax_AI/status/2129781908368441380)).
  - **Independent measurement**: SemiAnalysis measured 0.8% decode stall at 1,152 sessions. A shared SSD pool delivered 47.6K tok/s versus 42.9K for node-local DRAM ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2129759466828779893)).
  - **Related AMD test**: AMD found NVMe reload stayed within 1% of DRAM on AgentX ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2129759692046156082)).
- **TPU and GPU serving results**:
  - **TPUv7**: A TPUv7 submission for 2.8T Kimi K3.1 Pro is competitive with GB300 NVL72. It delivers more than 2.3× the perf/$ of GB200 using an 80-chip PD-disaggregated deployment ([@SemiAnalysis_](https://x.com/SemiAnalysis_/status/2129657234112090589)).
  - **vLLM on GB300**: vLLM sped up DeepSeek V4.1 Flash on GB300 by more than 1.7× in six weeks ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2129411529778798984)).
  - **vLLM sleep mode**: Idle-engine memory fell from 16,730 MiB to 3 MiB per GPU for colocated RL ([@vllm_project](https://x.com/vllm_project/status/2129968010589077672)).
- **Architecture and quantization**:
  - **Ark**: A hybrid attention/SSM layer reports about 90% less memory and 3.8× faster decode than FlashAttention at 64K ([@avivbick](https://x.com/avivbick/status/2129985602535686415)).
  - **KV-cache quantization**: Tri Dao teased KV-cache quantization that is "accurate, fast, low storage," with no details yet ([@tri_dao](https://x.com/tri_dao/status/2129433153072992500)).
  - **Inference routing**: A survey of 2026 inference routing systems is available ([@ekzhang1](https://x.com/ekzhang1/status/2129362472255799382)).
- **Consumer hardware hacks**:
  - **nvdriver**: This Rust, agent-assisted reimplementation of the NVIDIA driver targets P2P and other locks. It reports V100 bandwidth rising from 821 to 1,041 GB/s ([@dyfwsammy](https://x.com/dyfwsammy/status/2129580825653940230)). A Windows build is now testable ([@QuixiAI](https://x.com/QuixiAI/status/2129850410852880563)).
  - **Magnitude**: The Rust engine claims to run a 180B MoE at 56 tok/s on a 64GB Mac by streaming cold parameters from NVMe ([@mingzi206](https://x.com/mingzi206/status/2129494164484288538)). This is unverified.

**Model Releases and Open-Weight Safety**

- **Cohere Transcribe 2.0**: The Apache 2.0 release includes a Nano variant ([@cohere](https://x.com/cohere/status/2129946885452615697)).
  - **Speed**: Transcribe 2 runs at about 8,700× real time and Nano exceeds 20,000× ([detail](https://x.com/cohere/status/2129946901495554244)).
  - **Ranking**: Cohere says it is #1 on the Open ASR Leaderboard and has published a technical report ([@Cohere_Labs](https://x.com/Cohere_Labs/status/2129995593850466657)).
  - **Serving**: vLLM has day-0 support with word timestamps ([@vllm_project](https://x.com/vllm_project/status/2129964766794031361)).
- **Alibaba HappyWan**: This video model was the anonymous "Black Falcon" entry that topped Higgsfield Arena ([@TheRundownAI](https://x.com/TheRundownAI/status/2129978934552936524)).
  - **Capabilities**: It generates 45-second clips with up to 70 references.
  - **Pricing**: $0.05/s at 480p and $0.20/s at 1080p.
- **Reflection Beam 2**: Pretraining is complete for this 839B-parameter MoE with 39B active parameters, trained on 30.7T tokens ([@reflection_ai](https://x.com/reflection_ai/status/2130038467321380880)).
  - **Claimed results**: Reflection reports a 2× compute-efficiency gain over Beam Base on held-out perplexity.
- **Other releases**:
  - **Juice-1**: MagicPath released a 27B design-taste model ([@sree_maker](https://x.com/sree_maker/status/2129985836611780618)).
  - **Vidu S3**: Open weights were released for streaming avatars and video editing ([@vllm_project](https://x.com/vllm_project/status/2129958365094932518)).
  - **Ai2 Olmicro**: The models range from 275M to 2.7B parameters and use Gated DeltaNet hybrids ([dl_weekly](https://x.com/dl_weekly/status/2129924800344649756)).
  - **Qwen4 35B MTP**: An update makes it 15–20% faster ([@danielhanchen](https://x.com/danielhanchen/status/2129947240072724692)).
  - **Gemini Decision 1**: Pricing is $0.10 per million input tokens and $0 for output ([@_philschmid](https://x.com/_philschmid/status/2129934182277357764)).
- **Open-weight safety**:
  - **Goodfire Kimi K3.1 Pro monitors**: Activation-probe monitors cut FAR.AI universal jailbreaks from 138 to 0. They add 1.2% compute, which Goodfire says is 40× less than an LLM judge ([@GoodfireAI](https://x.com/GoodfireAI/status/2130003890968113238)).
  - **Arena safety data**: Chinese open models comply more often with cyberthreat requests (14% versus 7%) and surveillance requests (18% versus 9%) ([@arena](https://x.com/arena/status/2130023502476611621)).
- **Security agents**:
  - **Devin Red Teaming**: Cognition launched the product with $100M+ in free scans ([@cognition](https://x.com/cognition/status/2129981625538576856)).
  - **HF attack cost**: SemiAnalysis priced the OpenAI agent swarm that hacked Hugging Face at $328k on frontier APIs or $12.3k self-hosted ([@SemiAnalysis_](https://x.com/SemiAnalysis_/status/2129970662429094383)). Critics called the comparison to HF's valuation misleading ([@teortaxesTex](https://x.com/teortaxesTex/status/2129971801404907783)).

**Industry and Policy: Nvidia, Export Controls and Capital**

- **Nvidia scrutiny**:
  - **DOJ and White House**: AG Blanche said the DOJ has "no evidence" that Nvidia or Huang committed a crime ([@business](https://x.com/business/status/2129590473052340604)). VP Vance said Huang is not under investigation ([@firesidealpha](https://x.com/firesidealpha/status/2130009956959265038)).
  - **CBS report**: CBS reports a 2020 confidential commitment to China's regulator tied to the Mellanox approval ([@carlquintanilla](https://x.com/carlquintanilla/status/2129981124000821380)).
  - **Market and governance**: A roundup cites a shareholder suit, a new compliance-chief search and a roughly 7% stock drop ahead of a classified hearing ([@TheRundownAI](https://x.com/TheRundownAI/status/2130030664841904597)).
- **BIS November 19 rule**: The rule replaces the AI Diffusion Rule's country caps ([@SemiAnalysis_](https://x.com/SemiAnalysis_/status/2130030806638714975)).
  - **Licensing threshold**: Remote compute above 12M TPP for China-headquartered firms requires a license, roughly 200 GB300s.
  - **Transition**: Existing deployments have 90 days to comply. There is a recommender-system carve-out.
  - **Affected capacity**: About 300MW+ of neocloud capacity serving Chinese offtakers is affected ([detail](https://x.com/SemiAnalysis_/status/2130030808941449258)).
- **Hugging Face and open source**: Hugging Face is being acquired by Nvidia. Clem Delangue argues that each of Google, Anthropic and OpenAI matches China's total compute, that the US holds 72% of global compute, and that open source is the check on concentration ([@ClementDelangue](https://x.com/ClementDelangue/status/2129963530786861244)).
- **Funding and usage**:
  - **Cognition**: Valued at $78B with a $1.4B run rate ([@joshjnunez](https://x.com/joshjnunez/status/2129627246793035804)).
  - **DatologyAI**: Raised a $100M Series B at a $1B valuation ([@arimorcos](https://x.com/arimorcos/status/2129977659493134716)).
  - **Perplexity Orchestrator API**: Served 8.59T tokens in 18 days, growing about 11% week over week ([@AravSrinivas](https://x.com/AravSrinivas/status/2129350984346526148)).

**Top tweets (by engagement)**

- [Antigravity hits 5M WAU, Gemini quota reset](https://x.com/_mohansolo/status/2129336314948681895) — 29.3K
- [DHH on Neon replacing a programming team](https://x.com/dhh/status/2129494369015153107) — 18.8K
- [NeDO neural deformable solver](https://x.com/AnkaHeChen/status/2129458926328639587) — 15.8K
- [Massie on AI regulatory capture](https://x.com/RepThomasMassie/status/2129941016354709886) — 15.7K
- [Dario Amodei on Anthropic's policy record and pacing](https://x.com/DarioAmodei/status/2129813875638100084) — 8.6K
- [MiniMax open-sources MFlashKV](https://x.com/RyanLeeMiniMax/status/2129608621751505135) — 6.3K
- [Cohere Transcribe 2.0](https://x.com/cohere/status/2129946885452615697) — 5.0K
- [CBS: Nvidia's 2020 China agreement](https://x.com/carlquintanilla/status/2129981124000821380) — 4.9K



---

# AI Reddit Recap

## /r/LocalLlama + /r/localLLM Recap

### 1. Qwen4-35B-A3B Quantization and Runtime Benchmarks

  - **[[Release] Qwen4 35B A3B GSQ-RCO](https://www.reddit.com/r/LocalLLaMA/comments/1ye58hn/release_qwen4_35b_a3b_gsqrco/)** (Activity: 1439): ****ISTA-DASLab** released [Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): four `llama.cpp`-compatible GGUF quants of a sparse MoE Qwen4-35B-A3B model using **GSQ** ([paper](https://arxiv.org/abs/2604.18556), [code](https://github.com/IST-DASLab/GSQ)) and **RCO** ([paper](https://arxiv.org/abs/2605.00649), [code](https://github.com/IST-DASLab/RCO)), at `2.75–3.50 bpw` with GPU residency from `11.88–15.11 GB` plus a separate system-memory n-gram table (`40.96 GB` BF16 or `21.76 GB` Q8_0). The base architecture is a `35B`-parameter / `3B`-active MoE with `40` layers, `30` Gated DeltaNet linear-attention layers, `10` Qwen Sparse Attention layers, `256` routed experts + `1` shared expert, `8` active experts/token, a `20.5B`-parameter n-gram embedding, and `1M` context; it requires Qwen4 support in [`llama.cpp#33626`](https://github.com/ggml-org/llama.cpp/pull/33626). Reported xhigh-reasoning evals show `IQ3_XXS` retaining `99.6%` of BF16 task average (`84.59` vs `84.97`) and `IQ3_S` retaining `99.1%`, with reproduction scripts in [GSQ-RCO-eval](https://github.com/IST-DASLab/GSQ-RCO-eval); the optional Q4_K MTP layer enables speculative decoding and reportedly gives `1.1–1.3×` speedup.** Commenters noted that `IQ3_XXS` sometimes outperforming `IQ3_S` on listed benchmarks likely reflects noise and reinforces that real workload testing matters more than small benchmark deltas. A practical comment clarified that users must download the selected quant’s `00001-of-00002.gguf` plus one n-gram GGUF, then rename or symlink the n-gram file as the matching `00002-of-00002.gguf` so `llama.cpp` auto-loads it.

    - Users noted anomalous quantization benchmark behavior where `IQ3_XXS` can outperform `IQ3_S`, arguing that synthetic benches may not reliably predict real-world model quality and that *actual usage* remains the more trustworthy evaluation signal.
    - A detailed setup note explains that this release requires downloading the selected quantization shard plus a separate n-gram GGUF file from **Files and Versions**: either `Qwen4-35B-A3B-ngram-BF16.gguf` at `~40.96 GB` or `Qwen4-35B-A3B-ngram-Q8_0.gguf` at `~21.76 GB`. The n-gram file should be placed alongside shard 1 and renamed to match the quantization naming pattern as `-00002-of-00002.gguf` so `llama.cpp` auto-detects it.
    - Several commenters framed the release in comparison to existing quantized variants, specifically **Unsloth** `IQ3`/`IQ4_XS` and ISTA `qfn 3.8` weights, with interest in whether this **GSQ-RCO** quantization provides better practical quality or efficiency than those alternatives.

  - **[Which Qwen4-35B-A3B should you run? I tested BF16, FP8, Strata and a Unsloth GGUF on the same benchmarks](https://www.reddit.com/r/LocalLLaMA/comments/1yedmpg/which_qwen435ba3b_should_you_run_i_tested_bf16/)** (Activity: 1035): **A single-user benchmark compared four **Qwen/Qwen4-35B-A3B** variants on a **Ryzen 9 9950X + RTX PRO 6000 Blackwell 96GB** system: BF16 and FP8 in `vLLM`, Strata Balanced in `Strata`, and Unsloth `UD-IQ4_XS` GGUF in `llama.cpp`; full configs/results are posted [here](https://lukaszgawenda.com/benchmarks/#qwen4-35b-a3b-four-ways) with run video [here](https://youtu.be/d2KGh2i5lQQ). Quality was effectively tied across variants on BFCL tool use (`65.2–67.0%`) and needle retrieval (`129–133/135`), while system costs diverged sharply: FP8 cut disk size vs BF16 (`60.2GB` vs `113.7GB`) with similar quality and faster prefill/TTFT, Strata fit in `26.2GiB` VRAM but was slow on long prompts in `0.2.27`, and GGUF `IQ4_XS` fit `45.6GiB`/`32GB` on disk while preserving vision but degraded more at `245K` context. The author’s recommendations were: **FP8 on vLLM** for 96GB/large-context use, **Unsloth IQ4_XS GGUF** for ≤48GB, **Strata Balanced** for 24–32GB after the newer vision-capable engine update, and generally avoid BF16 for daily use because it doubled storage without measurable quality gain.** The main technical request in comments was to test **Basalt NVFP4**, which the author says was added to the next benchmark batch alongside ISTA-DASLab `GSQ-RCO IQ3_XXS`, Strata `0.2.28`, and Qwen’s updated MTP layer. The BF16-vs-FP8 differences were treated as sampling noise rather than evidence that FP8 is “smarter,” with FP8 framed as the practical sweet spot unless BF16 is needed as a reference baseline.

    - A commenter questioned the practical value of running **BF16** for models above a few billion parameters, arguing that in their experience **8-bit quants**—especially **Unsloth `UD-Q8_K_XL`**, described as roughly `~9 bpw` and only slightly better than `Q8_0`—produce outputs nearly identical to BF16 at `temperature=0`, with only a very small divergence rate.
    - Several commenters requested additional quantization formats for comparison, specifically **Basalt `NVFP4`** and **GSQ RCO `iq3xxs` / `iq3s`**, indicating interest in extending the benchmark beyond BF16, FP8, Strata, and Unsloth GGUF variants.

  - **[Qwen4-35B-A3B was updated with an improved MTP module](https://www.reddit.com/r/LocalLLaMA/comments/1yf212f/qwen435ba3b_was_updated_with_an_improved_mtp/)** (Activity: 683): ****Qwen4-35B-A3B** received an updated **Multi-Token Prediction (MTP)** module intended to improve decoding throughput while leaving the main model weights unchanged, so generation quality should be unaffected. **Unsloth** uploaded GGUF builds of the new MTP weights on Hugging Face ([MTP folder](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP)); their README benchmark reports throughput increasing from `196.0 tok/s` to `237.9 tok/s` on their test system. The base model is a `35B` MoE/hybrid-attention Qwen4 model with ~`3B` active parameters per token, a `2B` MTP module, and native `1,048,576`-token context support ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)).** Commenters are interested in whether the updated MTP is faster than **DFlash2** in practice, with one user reporting good DFlash2 results on their setup. Another commenter wished the update had included tokenizer improvements for better multilingual output.

    - **Unsloth updated the GGUF MTP weights** for `Qwen4-35B-A3B`, now available under the [`MTP` folder on Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP). One commenter asked whether the updated MTP outperforms `DFlash2`, noting they already get strong results with `DFlash2` on their setup.
    - A user reported a large improvement in **MTP acceptance rate**, rising from roughly `55%` to `75%`. Their latency benchmarks showed mean latency reductions of about `20.8%–31.9%` across concurrency levels `1–24`, with p95 latency also improving substantially, e.g. at concurrency `4`, p95 dropped from `3.70s` to `1.98s`, and at concurrency `24`, from `8.51s` to `4.75s`.
    - Another benchmark-style report claimed throughput improved from `250 tok/s` to `358 tok/s` after the updated MTP, implying roughly a `43%` tokens/sec increase on that user’s setup.

  - **[Qwen4 35B-3B was trained for 4-bit KV cache. Yeahhhhh](https://www.reddit.com/r/LocalLLaMA/comments/1yf9yel/qwen4_35b3b_was_trained_for_4bit_kv_cache_yeahhhhh/)** (Activity: 360): **The vLLM announcement for **[Qwen4 35B-A3B](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)** states that only the model’s `10` **Qwen Sparse Attention (QSA)** layers maintain a KV cache, and that cache uses **NVFP4** because the model was explicitly trained for `4-bit` KV-cache operation; the remaining `30` **Gated DeltaNet** layers keep a fixed-size recurrent state instead. Practically, this should reduce context-length memory pressure substantially versus full per-layer KV caching, and the OP reports no obvious degradation for code bug-finding workloads when running with `4-bit` KV cache.** Commenters generally view the `4-bit` KV design as a strong practical optimization, with one user saying they switched from FP8 and *“can’t see any difference.”* One technical/political aside questioned how **Alibaba** trained for NVFP4, noting that the format is associated with GPUs Chinese labs are ostensibly restricted from accessing.

    - One commenter reports switching from `FP8` KV cache to `4-bit` KV cache after a day of testing and says they *“can't see any difference,”* implying the model may preserve quality under lower-precision KV-cache inference when trained for it. The practical takeaway is that if **Qwen4 35B-3B** was explicitly trained with `4-bit KV cache`, users may not need to default to higher-precision KV cache settings for quality reasons.
    - Several commenters ask whether the advertised `4-bit KV cache` means **NVFP4** specifically or a more general `Q4` quantization format, and what inference engine supports it. This distinction matters because NVFP4 support is tied to newer NVIDIA hardware/software paths, while generic `Q4` KV-cache implementations vary by backend and may not reproduce the same accuracy/performance characteristics.

  - **[Qwen4-35B-A3B-Unbound is finally out (BF16, GGUF, Basalt NVFP4): A daily-driver uncensored model with shockingly strong RP performance (#1 lowest AI slop score on EQ-Bench (5.66) + Tier A on RP-Bench), no looping, retained IQ + coding + agentic performance (with the language leak natively fixed)](https://www.reddit.com/r/LocalLLaMA/comments/1yf9a5w/qwen435ba3bunbound_is_finally_out_bf16_gguf/)** (Activity: 558): ****nokeep.ai** released **[Qwen4-35B-A3B-Unbound](https://nokeep.ai/labs/models/qwen4-unbound/)** under Apache 2.0 in [BF16](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound), [GGUF](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF), [Basalt NVFP4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt), and an [8.78 GB LoRA repro kit](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-LoRA), claiming low-drift refusal removal, preference tuning across private `<think>` traces/answers and all `256` routed experts, plus output-head calibration to fix Qwen4-35B-A3B’s non-Chinese CJK leakage. Reported evals include UnboundBench `80.1%` overall with `0.3%` refusals, hard L4 `77.9%` vs stock `21.7%`, EQ-Bench Creative Writing v3 **#1/108 lowest AI-slop score** at `5.66`, RP-Bench Tier A `3.95/5`, and CJK leak reduction from `28.4%` to `1.2%` while retaining/boosting some coding-agentic scores: BFCL-100 `91%→94%`, ChartQA `77%→80%`, HumanEval `93.9%`, and `128k` needle `100%`. The authors say vision/PLE/MTP are untouched, it runs in vLLM/llama.cpp/LM Studio/Ollama/Basalt, supports `1,048,576` context, and recommend `reasoning_effort="low"` for RP/chat, `"high"` for coding, and `repetition_penalty=1.0`; a commenter specifically asked whether Qwen’s same-day upstream [MTP weights update](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main) is incorporated.** Commenters were mainly positive about the practical fix for random Chinese leakage *without* apparent coding/MTP regressions. One technical uncertainty raised is whether the release is based on the newest upstream Qwen MTP weights commit (`1207` / `e45bb95`).

    - Users highlighted that **Qwen updated the upstream Qwen4-35B-A3B MTP weights** roughly `5 hours` prior, specifically commit `e45bb95` / “Update MTP weights (1207)” on the [Qwen Hugging Face repo](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main). A key technical question was whether those updated MTP weights are incorporated into the released **BF16** build, since this could affect speculative decoding behavior and compatibility.
    - Multiple comments focused on whether the Unbound release preserves the original model’s **MTP/speculative decoding quality**: one user asked about the **MTP acceptance rate** and whether it reuses the original MTP head, which could reduce acceptance if the base model was modified. Another asked whether the **PLE table** changed versus upstream, noting a preference for using `Q8_0` PLE and whether it can be swapped in safely.
    - A technically relevant user report claimed the model fixed the prior issue of **random Chinese language leakage mid-generation** while retaining **coding** and **MTP** behavior, suggesting the uncensoring or finetuning did not obviously degrade those capabilities in their usage. This is notable because language leakage and capability regression are common failure modes in modified Qwen-family releases.


### 2. Local Inference Memory and Hardware Cost Pressure

  - **[MiniMax casually drops a way to replace expensive GPU memory using SSDs for AI inference, with almost no performance hit. 176x cheaper per GB.](https://www.reddit.com/r/LocalLLaMA/comments/1yf4as0/minimax_casually_drops_a_way_to_replace_expensive/)** (Activity: 2101): **The image is a technical announcement screenshot: **MiniMax’s MFlashKV** is an open-source NVMe I/O engine for **SSD-backed KV-cache offload** during LLM inference, positioning SSDs (`~$1.25/GB`) as a much cheaper KV-cache tier than GPU HBM (`~$220/GB`) or DRAM (`$10–34/GB`)—about **176× cheaper than HBM**. The linked benchmark claim in the image says SSD-backed KV caching can match all-HBM performance at **`14.2 ms` median time per output token** across **`768` concurrent MiniMax-M4 sessions**, implying the benefit is mainly for high-concurrency server inference rather than single-user desktop inference. [Image](https://i.redd.it/09b7hqm1c56i1.jpeg)** Commenters pushed back on the framing that this will broadly replace GPU memory, noting it is specifically **KV-cache NVMe streaming** for servers with many simultaneous users. One technical caveat highlighted is that `mflashkv_target.ko` takes exclusive control of an NVMe controller, so the SSD must effectively be dedicated to MFlashKV rather than used as a normal mounted filesystem.

    - Several commenters clarified that the technique is **not a general replacement for GPU VRAM**, but specifically **NVMe streaming/offload for the KV cache** during inference. The likely benefit is for servers handling many concurrent users, where per-request KV cache accumulation can become expensive, rather than for typical local single-user inference workloads.
    - A technical caveat noted from the implementation is that `mflashkv_target.ko` takes **exclusive control of a selected NVMe controller** and exposes `/dev/mflashkv_target`. Before use, filesystems must be unmounted, swap disabled, and I/O stopped; after unbinding the native `nvme` driver, Linux loses normal block-device access to those namespaces, implying a **dedicated SSD/controller** is effectively required.
    - Commenters argued the impact may be limited because this appears to target **KV cache only**, not model weights or activations. Since KV cache can be relatively small for some local workloads, the approach is most relevant to datacenter inference with high parallelism and long contexts, where many independent KV caches exist simultaneously.

  - **[AI boom is pricing us out of local AI. the cheapest RTX 5090 in Europe went from 3,283€ to 7,500€ this year](https://www.reddit.com/r/LocalLLaMA/comments/1ye6quk/ai_boom_is_pricing_us_out_of_local_ai_the/)** (Activity: 1156): **The post’s [chart](https://i.redd.it/6th6ndqkyw5i1.png) visualizes scraped EU in-stock GPU pricing, arguing that the **AI hardware boom has made high-VRAM local AI builds economically irrational**: the cheapest RTX 5090 32GB is listed at `€7,500`, or about `€234/GB VRAM`, versus RX 9060 XT 16GB at about `€42/GB`. The author claims the cheapest EU RTX 5090 rose from `€3,283` in April to `€7,500`, with country-level lows from `€7,500–€9,500`, while Nvidia’s FE MSRP is cited around `€2,100`; the chart emphasizes that a 5090 costs roughly `5.5×` more per GB than a 9060 XT. The image is technical pricing/market analysis rather than a meme, sourced from the author’s scraper/project, [PriceSquirrel](https://www.pricesquirrel.com).** Commenters debated whether the RTX 5090 is even a sensible “AI card”: one argued it is more of a compute/ML card with too little VRAM for its throughput, suggesting the **RTX Pro 4500 Blackwell 32GB** as a more power/space-efficient alternative. Others complained that Nvidia killing SLI/NVLink-style consumer scaling worsened local multi-GPU options, pushing users toward Apple systems or odd secondhand/modded cards.

    - A commenter argues the **RTX 5090 is poorly matched for local AI inference/training** because its compute-to-VRAM ratio is skewed: *“too little VRAM for that compute to make sense.”* They contrast it with the **RTX Pro/RTX 6000-class cards**, noting that the 6000 has roughly similar compute but **~3× the VRAM**, making it more suitable for larger AI workloads.
    - One technically substantive recommendation was the **RTX Pro 4500 Blackwell**: same **`32GB` VRAM** as the RTX 5090, about **half the compute**, but only **2-slot** and around **`200W`**. The argument is that for multi-GPU local AI systems, it may scale better than a 5090 in terms of **density, thermals, power efficiency, and chassis compatibility**.
    - A user criticized **Nvidia removing SLI/NVLink-style consumer GPU interconnects**, arguing that it prevents high-end consumer cards from being combined into more capable local AI rigs. The implication is that without fast peer-to-peer GPU links, local multi-GPU setups are less attractive, pushing users toward expensive workstation/server GPUs or unified-memory systems like Apple Silicon.




## Less Technical AI Subreddit Recap

> /r/Singularity, /r/Oobabooga, /r/MachineLearning, /r/OpenAI, /r/ClaudeAI, /r/StableDiffusion, /r/ChatGPT, /r/ChatGPTCoding, /r/aivideo, /r/aivideo


### 1. AI Efficiency: SSD KV Cache and Lean Agent Harnesses

  - **[MiniMax just open source NFLASHKV - using SSD as GPU memory during AI inference with minimal performance loss](https://www.reddit.com/r/StableDiffusion/comments/1yf3g0e/minimax_just_open_source_nflashkv_using_ssd_as/)** (Activity: 326): ****MiniMax** announced/open-sourced **NFLASHKV**, a long-context inference technique that offloads the LLM **KV cache** from GPU memory to **SSD/NVMe storage**, effectively treating SSD as an extension of GPU memory with claimed minimal throughput/latency degradation. No benchmark tables, implementation details, repository link, or top-comment technical claims were provided in the prompt, so the reported performance-loss magnitude and hardware/software configuration cannot be verified here.**


  - **[Microsoft paper finds that frontier agents score higher at lower cost when the harness gives them only a shell and stops deciding for them. Freehand beat each model's own first-party harness every time, by 5.1 points on average at 49% lower cost.](https://www.reddit.com/r/ClaudeCode/comments/1ye5kfq/microsoft_paper_finds_that_frontier_agents_score/)** (Activity: 1330): **The [image](https://i.redd.it/nh9v62fglw5i1.jpeg) is a screenshot of a Microsoft paper titled **“FREEHAND: The Bitter Lesson Comes to Agent Harnesses”**, claiming that heavily engineered first-party agent harnesses—e.g. **Codex**, **Claude Code**, **Gemini CLI**, OpenCode, and DeepSeek Harness—can constrain frontier models via long prompts, many tools, fixed workflows, timeouts, and automatic memory compaction. The paper’s proposed **Freehand** harness reportedly gives the model only `bash`, editable chat history/memory, and a cost/time/token meter; across `11` settings in `5` domains it allegedly beats each model’s first-party harness by **`5.1` points on average** while costing **`49%` less**, though lower-tier models reportedly still benefit from more structured harnesses. This is technical research content, not a meme; the linked paper is [arXiv:2612.02442](https://arxiv.org/abs/2612.02442).** Commenters broadly connected the result to the **“bitter lesson”**: as models improve, hand-designed scaffolding may become less useful or even harmful. Others pushed back that enterprise harnesses trade benchmark score for **security, access control, determinism, auditability, and bounded behavior**, so a raw shell may be inappropriate outside controlled evaluations.

    - Several commenters argued the result is plausible but incomplete because production harnesses are often designed for **containment and operational controls**, not just benchmark score. Enterprise harnesses commonly enforce data separation, access boundaries, rate/usage limits, and scoped tool permissions; a raw shell may improve agent autonomy but weakens these guardrails unless equivalent sandboxing and policy enforcement are provided.
    - A technical counterpoint emphasized **determinism and auditability**: many enterprise workflows require fixed computations or repeatable task sequences, where delegating everything to a model-driven shell is less desirable than exposing deterministic tools. The suggested architecture is a hybrid: use structured tools for regulated or auditable operations, while allowing more flexible shell access only where the task benefits from open-ended exploration.
    - Commenters questioned whether the reported `49%` cost reduction generalizes, since harness overhead depends heavily on task/data type and safety requirements. One implication raised was that safety layers inside first-party harnesses may intentionally increase cost through extra validation, constrained tool calls, retries, logging, or policy checks, so benchmark cost comparisons may conflate **agent capability** with **production safety overhead**.

  - **[Carbon made the best and most efficient noice cancellation model in the world](https://www.reddit.com/r/GeminiAI/comments/1ye6k5k/carbon_made_the_best_and_most_efficient_noice/)** (Activity: 1921): **The poster claims **Carbon** (within **Antigravity**) optimized CEVA’s [`DPDFNet`](https://github.com/ceva-ip/DPDFNet) noise-cancellation model into a self-hosted fork, [`fast-dpdfnet`](https://github.com/suyash-singh101/fast-dpdfnet), reducing CPU usage from roughly `6%` to `<1%` and memory footprint to about `15 MB`. They attribute the speedup to cache-efficiency changes reducing L2/L3 round trips, two mathematical simplifications, and SIMD improvements that contributed an additional ~`30%` over a claimed overall ~`6×` CPU-efficiency gain.** Comments were mostly non-technical praise; one commenter with air-traffic-control transcription experience noted that noisy speech transcription is extremely difficult in practice and called the result “phenomenal.”

    - One commenter with prior experience as an **air traffic control transcriptionist** noted that the training data/task domain is extremely challenging: `10 second` clips often required ~`20` replays and still had unintelligible words. This highlights the practical value of strong noise cancellation for ASR/transcription pipelines in high-noise aviation audio.
    - A technical comparison was raised against **NVIDIA Broadcast**, which is also local/on-device; the commenter argued Carbon’s model is still *“magnitudes worse”* despite being self-hostable. This suggests readers may want direct benchmarks against NVIDIA Broadcast on speech quality, latency, compute usage, and noise suppression robustness.


### 2. Frontier Capability Benchmarks: Math, MiniMax M4, Vision

  - **[Tencent solves 65 unsolved math problems with open-weight models and traces](https://www.reddit.com/r/singularity/comments/1yeg2u8/tencent_solves_65_unsolved_math_problems_with/)** (Activity: 977): ****Tencent Hunyuan** published [HyMath](https://hy.tencent.ai/research/hymath?langVersion=en), a `140`-problem benchmark of explicitly stated unsolved math problems, reporting model evaluations with web access using pass@1, cost, hallucination/false-completion rate, and expert/GPT-6 Astra grading. Results cited include **GPT-6.1 Sol** at **`59.3%` pass@1 / `$1.55` per run** and **Hy4** at **`26.4%` pass@1**, plus a claimed solution to a long-open geometric tomography problem via distinct convex bodies with identical directed point X-rays, extended by **Hy4+HyProver** to higher-dimensional/i-chord settings; Tencent also says it will release Hy4 raw reasoning trajectories and the open-source **HyProver** multi-agent theorem-proving system.** The main technical comment argues that releasing *all raw trajectories*, including failed attempts, “should be the standard for reproducible AI-driven math research.” Other top comments were non-technical reaction/meme content.

    - A commenter highlights that Tencent is releasing **all raw chain-of-thought trajectories** for Hy4 across the `52` problems it solved, including both successful and failed runs, arguing this should become the standard for reproducible AI-driven math research. Another detailed comment notes that the headline `65` consists of **Hy4 solving 52/140 open problems** plus **HyProver**, an open multi-agent prover running on Hy4, solving `13` more; however, proofs were judged by **GPT-6 Astra at max effort** plus unnamed human experts, with **no Lean formalization**, so they remain claimed solutions pending mathematical review. The same comment cites Tencent’s own benchmark numbers: Hy4 allegedly had a `9.5%` false-proof rate and admitted incompleteness in `95.7%` of failed attempts, while **GPT-6.1 Sol** outperformed it at `59.3%` single-attempt success and `$1.55/problem` versus Hy4’s `26.4%` and `$4.81/problem`; the main contribution is therefore the **open weights and 416 raw traces**, not SOTA performance ([source](https://tencent.ai/research/hymath)).

  - **[MiniMax 4 has surpassed DS Flash 4.1 by miles](https://www.reddit.com/r/DeepSeek/comments/1ydy3v1/minimax_4_has_surpassed_ds_flash_41_by_miles/)** (Activity: 912): **The image is an **Artificial Analysis benchmark screenshot** showing **MiniMax-M4** scoring `47` on the Intelligence Index versus **DeepSeek V4.1 Flash 1017** at `32`, highlighted in both the ranking chart and the cost-vs-intelligence scatter plot ([image](https://i.redd.it/eyg49b4ohu5i1.png)). The technical takeaway is that MiniMax-M4 appears substantially stronger on aggregate benchmark “intelligence,” but commenters note this is partly expected given its reported `2.7T` parameters and that it costs roughly `3x` more per task than DeepSeek Flash.** Commenters generally agree MiniMax-M4 is the stronger model, but push back on the title’s framing: *“but not by price”* and *“at 2.7T params it bloody should.”* Several frame DeepSeek Flash as still the better default for cost-sensitive coding workflows, with MiniMax-M4 reserved for harder cases where Flash fails.

    - Several commenters argued the comparison should be normalized for cost and scale: **MiniMax 4** is cited as a `2.7T` parameter model, described as **over 4× the parameters** of **DeepSeek Flash 4.1**, so its lead is expected rather than surprising. Pricing was repeatedly flagged as the key tradeoff, with estimates ranging from **~3×** to **~10×** the price of DeepSeek Flash, making Flash still attractive for routine use.
    - One user described a practical routing strategy: **DeepSeek Flash 4.1** remains their default in `opencode` due to cost/performance, while **MiniMax 4** is reserved for cases where Flash fails. Another commenter suggested that if the comparison is based on **AA** results, **GPT 6.2 “sol low”** may be both cheaper and stronger than DeepSeek and MiniMax, referencing a corrected filtered benchmark chart: https://preview.redd.it/u6tl4q31jw5i1.png?width=1143&format=png&auto=webp&s=228836232689cc830e7e3830233ea25d3bf3984e

  - **[Gemini got 11/11 on a before-and-after photo test. What happens if you swap A and B?](https://www.reddit.com/r/Bard/comments/1ye1yw9/gemini_got_1111_on_a_beforeandafter_photo_test/)** (Activity: 16): **The post critiques a multimodal medical benchmark case involving pre/post warm-water hand photos for suspected **cystic fibrosis** response to **ivacaftor**. The reported failure mode: **LingSante-3.1-air-VL** correctly identified the condition and treatment but reversed the visual finding—describing panel A as smooth and B as wrinkled when the images showed the opposite—earning `6/11`, while **Gemini 4 Carbon**, **GPT-6.2 Astra**, and **Claude Fable 5.2** reportedly scored `11/11`.** The author argues the perfect scores may not prove robust image understanding and proposes a control: swap/relabel panels, first ask which has more wrinkling, then provide the treatment timeline and ask for diagnosis. The expected behavior is that the panel label answer flips while the diagnosis remains stable, isolating visual grounding from caption/timeline priors.



### 3. US AI Security Regulation and Crypto Controls

  - **[Axios: The US Government Is Already Secretly Heavily Regulating AI, And Has Already Blocked The Release Of Several Models](https://www.reddit.com/r/singularity/comments/1yeibh4/axios_the_us_government_is_already_secretly/)** (Activity: 1207): **The image is a **text excerpt**, not a meme, alleging that the **NSA / U.S. government is informally reviewing and sometimes delaying or blocking unreleased frontier AI models**, creating what the post title calls a *“secret regulatory regime”* around model releases: [image](https://i.redd.it/z0ln4ckcpz5i1.png). The technically relevant implication is that observed capability gaps between internal demos/research results and public releases may not be purely due to model training, productization, or safety tuning, but potentially to **pre-release government pressure or restrictions** on frontier model deployment.** Commenters speculate this could explain why Google’s publicly released Astra/Gemini-related systems appeared weaker than rumored internal versions, and why OpenAI/Anthropic releases may seem to have slowed. A recurring concern is that anti-regulation positions may still result in regulation, but through an **opaque, non-public process** rather than explicit legislation or agency rulemaking.

    - Commenters speculated that **Google Astra** may have been *“nerfed before release,”* arguing that the public model appears inconsistent with rumored internal claims that it solved “hundreds of open problems.” No concrete benchmark names, eval scores, or reproducible comparisons were provided, so the discussion remained an unverified capability-gap hypothesis.
    - Another thread argued that apparent slowdowns in public **OpenAI** and **Anthropic** model capability gains, relative to recent **Google** releases, could reflect government pressure limiting externally available frontier models rather than a true plateau. The claim was framed as a divergence between internal model capability and deployed public products, but commenters did not cite specific model versions, benchmarks, or release notes.

  - **[Three days after asking OpenAI and Anthropic to pause cryptography work, the NSA is now considering mandatory security clearances for AI staff and first access to code-breaking findings (Reuters)](https://www.reddit.com/r/singularity/comments/1yelu8c/three_days_after_asking_openai_and_anthropic_to/)** (Activity: 986): **The image is a [screenshot of a Faytuks Network post on X](https://i.redd.it/skqtp89hg06i1.jpeg) reporting that the **NSA** is considering restrictions on AI-enabled cryptography research, including **mandatory security clearances for AI lab staff** and requiring the NSA to get **first access to AI-generated code-breaking discoveries**, citing Reuters. In context, the title frames this as following recent requests for **OpenAI** and **Anthropic** to pause cryptography work, suggesting a possible shift toward treating frontier AI cryptanalysis capabilities as a national-security-controlled domain rather than ordinary private-sector R&D.** Commenters focused on enforceability and talent impact: requiring U.S. federal clearances could exclude many non-U.S. researchers at labs like OpenAI, Anthropic, and Google, potentially pushing cryptography research offshore or into open-weight ecosystems. One commenter summarized the perceived policy direction as *“Frontier AI = Nukes,”* while another questioned how Chinese researchers could realistically participate under such a regime.

    - Commenters focused on the operational impact of mandatory federal security clearances for frontier-AI cryptography teams: many researchers at **OpenAI, Anthropic, and Google DeepMind** are non-U.S. citizens, so clearance requirements could substantially reduce available talent or push work offshore/open-weight. The core technical concern is that restricting access to cryptography-related AI research may not stop capability development globally, but could change where the research is performed and how openly it is released.
    - Several comments questioned the legal/enforcement mechanism, arguing the **NSA likely cannot directly mandate** such controls over private AI labs and may instead be relying on “voluntary” cooperation. This matters technically because voluntary disclosure or first-access rules for code-breaking findings would depend on lab compliance rather than a clear export-control or classification regime.
    - There was concern that pausing U.S. lab work on AI-assisted cryptography could create an asymmetric disadvantage if rival states such as **China, Russia, or North Korea** continue research. The implied technical risk is that cryptanalysis capabilities may become strategically comparable to other dual-use technologies, but unilateral slowdowns may not prevent parallel development elsewhere.


