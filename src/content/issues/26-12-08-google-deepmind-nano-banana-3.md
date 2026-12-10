---
id: MjAyNS0x
title: Google DeepMind Launches Nano Banana 3 Image Model
date: '2026-12-08T05:44:39.731046Z'
description: >-
  **Google DeepMind** released **Nano Banana 3**, its "most precise image model
  yet," featuring step-by-step editing with layered scene splits, transparent
  backgrounds, and advanced editing controls like HEX color and font naming. It
  integrates 2D instance segmentation, metric depth, and 3D surface normals,
  building on "Vision Banana" research. Pricing ranges from **$0.034 to $0.34**
  per image with native 1K/2K generation and upscaling to 8K. The model is
  available across multiple Google products and partners including Adobe and
  Figma. Independent evaluations show strong performance, topping several
  benchmarks. Additionally, **Meta** updated its **Muse Ember 1.1** model,
  improving multimodal and coding tasks at lower costs.
companies:
  - google-deepmind
  - meta-ai-fair
  - adobe
  - figma
  - fal
  - higgsfield
  - seedream
  - google
  - gemini
  - antigravity
  - google-pics
  - google-docs
  - google-slides
  - google-drive
  - google-workspace
models:
  - nano-banana-3
  - nano-banana-2.1
  - muse-ember-1.1
  - muse-wonder
topics:
  - image-generation
  - multimodality
  - model-pricing
  - model-evaluation
  - instance-segmentation
  - 3d-vision
  - model-integration
  - api
  - benchmarking
  - model-performance
people:
  - sundarpichai
  - philschmid
  - koraykavukcuoglu
---


**a quiet day.**

> AI News for 12/7/2026-12/8/2026. We checked 12 subreddits, [544 Twitters](https://twitter.com/i/lists/1585430245762441216) and no further Discords. [AINews' website](https://news.smol.ai/) lets you search all past issues. As a reminder, [AINews is now a section of Latent Space](https://www.latent.space/p/2026). You can [opt in/out](https://support.substack.com/hc/en-us/articles/8914938285204-How-do-I-subscribe-to-or-unsubscribe-from-a-section-on-Substack) of email frequencies!




---

# AI Twitter Recap

## Focus Story: Nano Banana 3


**Google DeepMind shipped Nano Banana 3 (NB3), positioned as an editing and precision model rather than a raw generation upgrade, and rolled it out across Google's consumer, developer and enterprise products on the same day.**

- **Launch:** DeepMind called it "our most precise image model yet," built for step-by-step editing: isolating objects, splitting scenes into layers and creating transparent backgrounds ([@GoogleDeepMind](https://x.com/GoogleDeepMind/status/2130347348953845824)). Listed features include consistent characters, reliable multi-turn edits, HEX color control, real-world knowledge and up to 8K exports ([@GoogleDeepMind](https://x.com/GoogleDeepMind/status/2130347351772684374)). The release was teased hours earlier ([@GeminiApp](https://x.com/GeminiApp/status/2130264389769183472), [@kimmonismus](https://x.com/kimmonismus/status/2130228136981975237)).
- **Executive messaging:** [@sundarpichai](https://x.com/sundarpichai/status/2130354457565421885) framed the problem as "changing one small thing without losing the things you liked." [@demishassabis](https://x.com/demishassabis/status/2130371548532167164) said the team worked with artists and developers on consistency and precision. [@OfficialLoganK](https://x.com/OfficialLoganK/status/2130348107565293715) added "adaptive scene effects." [@joshwoodward](https://x.com/joshwoodward/status/2130353145029267853) stressed that the model and the new interface were "built together."
- **Developer surface:** NB3 is in the Gemini API (paid tier) and AI Studio at the same price as Nano Banana 2.1, starting at $0.034 per 1K image. It adds an SVG API parameter ([@GoogleAIStudio](https://x.com/GoogleAIStudio/status/2130348356534739312), [@GoogleAIStudio](https://x.com/GoogleAIStudio/status/2130362582783647762)).
- **Gemini app redesign:** NB3 is free for all users globally ([@GeminiApp](https://x.com/GeminiApp/status/2130354931924148633)). The redesigned app adds:
  - a template and style gallery;
  - up to 4 images per generation (10 on Pro/Ultra);
  - custom shareable styles built from reference images, colors and fonts;
  - an object-level editor to select, restyle, resize or erase ([@Google](https://x.com/Google/status/2130381893275148697), [@GeminiApp](https://x.com/GeminiApp/status/2130358851186958754), [@GeminiApp](https://x.com/GeminiApp/status/2130359363357573338)).
  
  Resolution in the app is capped at 2K for Pro/Ultra subscribers, and access is 18+ ([@GeminiApp](https://x.com/GeminiApp/status/2130359372874432595), [@GeminiApp](https://x.com/GeminiApp/status/2130359374430535764)).
- **Artist-created styles:** Gemini launched styles made with printmakers, typographers and 3D sculptors. Users can also save their own colors, fonts and references as a shareable style link ([@GeminiApp](https://x.com/GeminiApp/status/2130408817766944946), [@GeminiApp](https://x.com/GeminiApp/status/2130411475739287796), [@GeminiApp](https://x.com/GeminiApp/status/2130411477417054215)).
- **Google-wide rollout:**
  - Gemini app, Search, Antigravity, NotebookLM, Google Pics, Docs, Slides and Drive.
  - Creative tools: Flow, Adobe, Figma and ComfyUI.
  - Builders: Gemini API and AI Studio.
  - Enterprise: Gemini for business, Google Ads and Workspace ([@Google](https://x.com/Google/status/2130348018750881926)).
  - Search image creation and editing in AI Mode ([@Google](https://x.com/Google/status/2130442593360130445), [@Google](https://x.com/Google/status/2130442594937082073)).
  - Google Pics gets layer splitting and one-click object removal or replacement ([@Google](https://x.com/Google/status/2130408856610054484), [@ChanduThota](https://x.com/ChanduThota/status/2130352171971686676)).
- **Third-party day-0 availability:** fal, Krea and Higgsfield. fal exposes separate endpoints for text-to-image, edit, upsample, SVG layering, video-to-image, layer decomposition, segmentation and dense perception ([@fal](https://x.com/fal/status/2130367462692512030), [@fal](https://x.com/fal/status/2130367469193662901), [@krea_ai](https://x.com/krea_ai/status/2130429729446797552), [@higgsfield](https://x.com/higgsfield/status/2130476090015858828)).

## Technical details (official)


- **Output formats:**
  - Native transparent PNGs (RGBA).
  - Hard masks and 3–6 layer splits.
  - Layered SVG output.
  - Native 1K/2K generation, with upscaling to 4K/8K depending on product; 8K upscaling is on v1beta ([@_philschmid](https://x.com/_philschmid/status/2130347558979682377), [@Google](https://x.com/Google/status/2130348016280224204)).
- **Pricing:** $0.034 at 1K up to $0.34 at 8K ([@_philschmid](https://x.com/_philschmid/status/2130347558979682377)).
- **Perception built into the generator:**
  - Promptable 2D instance segmentation, metric depth and 3D surface normals, all from a single steerable image model ([@_philschmid](https://x.com/_philschmid/status/2130347561672401168), [@koraykv](https://x.com/koraykv/status/2130359161833861234)).
  - This builds on Google's "Vision Banana" research: dense CV tasks steered zero-shot through natural language ([@vgabeur](https://x.com/vgabeur/status/2130358820664918338)).
- **Control:** Exact HEX color and named-font control, plus up to 14 reference images per request.
- **API notes before shipping** ([@_philschmid](https://x.com/_philschmid/status/2130347561672401168)):
  - `thinking_level` accepts minimal, medium (default) or high. There is no "low" option.
  - Set a 300s client timeout for 8K, layer splits and SVG.
  - For alpha PNGs, keep "checkerboard" and background colors out of the prompt.
- **Depth demo:** NB3 split Washington Square Park into five depth layers, so the arch can be isolated, relit from day to night and reordered in front of the tree canopy ([@koraykv](https://x.com/koraykv/status/2130359160021934543)).

## Independent evals and leaderboards


- **LMArena** ([@arena](https://x.com/arena/status/2130431738749055058), [@arena](https://x.com/arena/status/2130431741747995108), [@arena](https://x.com/arena/status/2130431744709181890)). Results are strongest on editing and weaker on pure text-to-image:

  | Leaderboard | Rank | Score | Change vs NB 2.1 |
  |---|---|---|---|
  | Multi-Image Edit | #2 | 1498 | +82 (from #10, 1416) |
  | Multi-Image Edit, 3D Imaging & Modeling | #1 | 1564 | ahead of GPT Image 2.5 Sunburst (1545) |
  | Single-Image Edit | #4 | 1480 | +64 |
  | Text-to-Image | #7 | 1356 (also reported as 1365) | +51 |

  - Single-Image Edit categories: #2 in 3D (1525), #3 in Text Rendering (1546), #3 in Product/Branding (1517).
  - Arena's two text-to-image posts report slightly different scores (1365 vs 1356).
- **Higgsfield Arena:** #1, tied with Seedream 5.5, at 1067 (±16) with a 57.4% win rate, +47 over NB 2.1. It leads in Prompt Following, Reference Match and Physics. Higgsfield notes the rankings may shift as voting continues ([@higgsfield](https://x.com/higgsfield/status/2130399455560253758)).
- **Roboflow segmentation test** ([@skalskip92](https://x.com/skalskip92/status/2130449930921844847)):

  | Model | Mask F1@50 | Time/image | Cost/image |
  |---|---|---|---|
  | Astra Low | 73.6% | 73 s | $0.21 |
  | Argon High | 72.4% | 99 s | $0.30 |
  | Nano Banana 3 | 71.3% | 61 s | $0.12 |

  NB3 ranked third on accuracy but was the fastest and cheapest. These are early results on a few images from Roboflow's VLM benchmark; more experiments are promised.

## Hands-on reviews


- **[@kimmonismus](https://x.com/kimmonismus/status/2130349067033301424)** had pre-launch early access (disclosed as #GooglePartner) and ran 11 tests:
  - **Transparency stress test:** a backlit puppy in tall grass was cut out with no green halo and individual fur hairs intact. NB3 even reconstructed the hidden paws; three grass blades remained on the tail tip ([@kimmonismus](https://x.com/kimmonismus/status/2130349355316166970)).
  - **Layered SVG:** text curves around cans, and editing it updates shadows and reflections with zero extra model calls ([@kimmonismus](https://x.com/kimmonismus/status/2130349394662994333)).
  - **Caveat:** built-in presets worked cleanly, but custom reusable styles had rough edges when importing references. He advises checking the actual export before handoff ([@kimmonismus](https://x.com/kimmonismus/status/2130349416678883742)).
- **[@nicdunz](https://x.com/nicdunz/status/2130368058820899105)** ran a series of physical-consistency probes:
  - A bar chart (12/8/16/4) had correct heights on the first try.
  - Emptying a glass correctly changed how stripes refract through it ([@nicdunz](https://x.com/nicdunz/status/2130488854851514629)).
  - A camera cutaway lined up well against the original in a slider comparison ([@nicdunz](https://x.com/nicdunz/status/2130481305204740559)).
  - A transparent mesh veil was cut out and composited over different colors ([@nicdunz](https://x.com/nicdunz/status/2130506471041605948)).
  - Cost and latency per image ([@nicdunz](https://x.com/nicdunz/status/2130481812568776867)).
  - A "vacation roll" photo series ([@nicdunz](https://x.com/nicdunz/status/2130399516712903018)).
  - **3D reconstruction:** one NB3 image encoded slices that reconstructed into a watertight 2,044,606-triangle dragon mesh. Neighboring slices overlapped 78.4% versus 20.6% when shuffled. The profile view held up, but head-on the muzzle and wings degraded ([@nicdunz](https://x.com/nicdunz/status/2130535975751155716)).
  - **Failure case:** asked to change only a chair's color, NB3 "got the green right and lost every flower" ([@nicdunz](https://x.com/nicdunz/status/2130429716049842324)).
  - General enthusiasm: [@nicdunz](https://x.com/nicdunz/status/2130478439790460957), [@nicdunz](https://x.com/nicdunz/status/2130544650486464833).
- **Other demos:**
  - A photography-book page with a printed caption ([@fofrAI](https://x.com/fofrAI/status/2130381776535347616)).
  - A concept sketch taken to a 3D-printed lamp ([@tulseedoshi](https://x.com/tulseedoshi/status/2130374148719514062)).
  - A "nano-banana-parallax" agent skill that one-shots scroll-effect websites using transparent assets ([@genevieve__h](https://x.com/genevieve__h/status/2130348417347948565)).
  - An NB3 + HappyWan image-to-video pipeline ([@adilinthewild](https://x.com/adilinthewild/status/2130373059668578543)).

## Opinions and interpretation


- **Supportive:**
  - [@m__dehghani](https://x.com/m__dehghani/status/2130397208696775071) calls "edits that hold up over many turns" the underrated line. Stable multi-turn editing lets a complex edit become a plan of small, checkable steps, effectively "test-time compute for image editing."
  - [@BorisMPower](https://x.com/BorisMPower/status/2130430993916108826) (OpenAI): "looks like a better version of Photoshop."
  - [@rowancheung](https://x.com/rowancheung/status/2130461301575192670): generation quality is saturated and the big jumps are now on the editing side, which makes it "hard to see a way back for legacy design apps."
  - Hype-level reactions: [@chetaslua](https://x.com/chetaslua/status/2130374084613829082) ("generational run"), [@scaling01](https://x.com/scaling01/status/2130355427359519204) ("Google bros actually cooked"), [@sedielem](https://x.com/sedielem/status/2130350118507520000).
- **Critical or neutral:**
  - The editing advantage does not carry over to pure text-to-image, where NB3 is #7 on LMArena.
  - Selective edits still leak, as in the chair/flowers case.
  - Custom style import is rough.
  - The Roboflow segmentation result is still a small sample.
  - [@TheRundownAI](https://x.com/TheRundownAI/status/2130350873620418873) offered a straight news summary.

## Context


- NB3 lands in a crowded week:
  - A Seedream 5.5 tie on Higgsfield's leaderboard.
  - GPT Image 2.5 Sunburst as the main editing competitor.
  - Gemini 4 Neon already pulling coding users away from Claude (see below).
- Folding segmentation, depth and normals into the generator moves image models into territory held by dedicated CV models and design tools. That explains the same-day integrations with Adobe, Figma and ComfyUI.
- Talent context: Concept, which emerged from stealth the same day, is co-founded by Phil Chen, who led inference for Gemini 1.5 Flash and the original Nano Banana at GDM ([@kimmonismus](https://x.com/kimmonismus/status/2130356688431804514)).


## Other Models

**Efficient-Tier and Open Model Releases**

- **Meta Muse Ember 1.1**: Meta updated its smallest Muse model a month after 1.0. It claims better agent, coding and multimodal results at roughly half the cost per task, and positions it as a subagent under Muse Wonder ([AI at Meta](https://x.com/AIatMeta/status/2130332900449001661), [Alexandr Wang](https://x.com/alexandr_wang/status/2130332213539639763)).
  - **Pricing**: Free through Dec 15, then $0.07 input and $0.35 output per M tokens. That is 30% below 1.0, with no long-context premium and a 50% cut on cached reads ([pricing quote](https://x.com/kimmonismus/status/2130333716291752158)).
  - **Artificial Analysis**: Scores 41 on the Intelligence Index (+5) at about $0.08/task, the cheapest model scoring above 30. It scores 46 on the Coding Agent Index vs 44 for Muse Wonder. Hallucination rose from 17.4% to 24.2% as it attempts more questions ([AA](https://x.com/ArtificialAnlys/status/2130340799162560698)).
  - **Vals and Arena**: Vals ranks it #1 on the HLAB-Vals legal benchmark and #14 on the Vals Index ([Vals](https://x.com/ValsAI/status/2130334309362118804)). In Arena it scores 1125 on the Agent Index at $0.03/task. That beats Claude Haiku 5.5 High ($0.19) and GPT-6 Luna Max ($0.11) ([Arena](https://x.com/arena/status/2130345800010232171), [cost tails](https://x.com/arena/status/2130404825510899725)).
  - **Weak spot**: Meta's own table shows it trailing Haiku 5.5 only on FrontierCode 2.0.1 (29.7 vs 34.9) ([summary](https://x.com/TheRundownAI/status/2130341887579955655)).
  - **Distribution**: The Muse app launched in the EU, including France, Germany and Italy ([Wang](https://x.com/alexandr_wang/status/2130326898362425455)).
- **Qwen4 35B-A3B ecosystem**: Unsloth reports 18M+ GGUF downloads in 4 days, which it calls 9x the previous record held by gpt-oss ([Daniel Han](https://x.com/danielhanchen/status/2130421485529653452)).
  - **Training data**: Hugging Face's harness-adapter effort released UltraTerminal Hard, 2.4k validated hard terminal RL tasks with prebuilt Docker images. RL-trained adapters used 35–59% fewer output tokens ([Ben Burtenshaw](https://x.com/ben_burtenshaw/status/2130324022617374942)).
  - **Agent tuning**: Atomic Chat RL-tuned the model inside the Pi agent. Agent time fell from 42 to 28 minutes, solves rose from 79/96 to 85/96, and GGUFs start at 21.2 GB ([Atomic Chat](https://x.com/atomic_chat_hq/status/2130356205969182752)).
- **World Labs Atlas**: World Labs published a 72-page technical report on its 3D world reconstruction and generation model. Code and weights are promised for early 2027 with AMD ([Fei-Fei Li](https://x.com/drfeifei/status/2130364010222797031), [Justin Johnson](https://x.com/jcjohnss/status/2130408215729021132), [Lisa Su](https://x.com/LisaSu/status/2130387625068368259)).
  - **Core idea**: Reconstruction and generation sit on one spectrum depending on the number of input views. A fine-tuned Atlas-3D checkpoint outputs depth and Gaussians ([Johnson](https://x.com/jcjohnss/status/2130408245684818132)).
  - **Unconfirmed**: One post claims AMD acquired World Labs for $8.2B; no official tweet in this set confirms it ([post](https://x.com/DeividasMat/status/2130399355157004678)).
- **Other releases**:
  - **Theta**: A "foundation model of neural networks" that reads and writes weights. It comes in 200M, 1B and 3B sizes and was trained on 50k Hugging Face models ([WeightSpace Labs](https://x.com/WeightSpaceLabs/status/2130286280332505465)).
  - **Magenta RealTime 3**: A live music-accompaniment model with JAX code and weights ([Google Magenta](https://x.com/GoogleMagenta/status/2130345319649219027)).
  - **Solar Mini 4.5**: Upstage's model scores 24 on the AA Index, the highest from a Korean lab. It has 512K context and costs $0.10/$0.40 per M tokens ([AA](https://x.com/ArtificialAnlys/status/2130481107137409320)).
  - **MAGI-2**: Sand.ai's 480B MoE (~28B active) video model sits #1 on AA's I2V-Silent leaderboard. It costs $0.08 per second of 1080p ([thread](https://x.com/kimmonismus/status/2130384418728804386)).

**Architecture and Inference Systems**

- **Looped transformers in production**: SemiAnalysis compares two shipping designs that loop layers instead of adding parameters ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2130154584865698083)).
  - **Inkling 2 Mini**: Has 24 layers and runs the middle 12 three times. Each pass keeps its own KV cache, so cache cost matches a 48-layer model ([details](https://x.com/SemiAnalysis_/status/2130154586597962177)).
  - **GLM-5.4**: Loops 28 of 78 layers twice. The second pass reuses the first pass's KV cache plus a 128-token window, adding depth for almost no extra memory ([details](https://x.com/SemiAnalysis_/status/2130154589378810144)).
  - **Research wave**: Recent papers include LoopMax (self-drafting speculative decoding, 9.9x average decode speedup), Recurloop (cross-token state feedback, matching loss with 42% of training FLOPs) and Meituan's looped MoE (best with a shared core at 25–35% of depth). Training-free looping now also appears in 3D and DiT models ([Turing Post roundup](https://x.com/TheTuringPost/status/2130469357176467635), [Meituan](https://x.com/TheAITimeline/status/2130376873817317747)).
- **MiniMax M4 and MSA2**: M4 is reportedly 2.7T parameters with 66B active ([ThursdAI](https://x.com/thursdai_pod/status/2130339163098710132)).
  - **Attention design**: MSA2 shares one KV head across 8x more query heads. A 2-layer lookahead indexer prefetches KV blocks from SSD.
  - **Reported gains**: 39% higher output throughput than an all-in-HBM setup, 4.48x prefill and 8x decode kernel throughput vs MSA1 FP8, and a 4x smaller KV cache than M3 ([Turing Post](https://x.com/TheTuringPost/status/2130348741756416045)).
- **Small-scale architecture ablation**: Across 13 architectures at 130M parameters, attention residuals, loops and short convolutions helped most, while MLA hurt most. The author warns that results may be noisy at this scale ([wenhaocha1](https://x.com/wenhaocha1/status/2130298203522449767)).
- **Serving stack**:
  - **vLLM v0.35.0**: Adds Kimi K3.1 Pro, Inkling 2 and HY4, plus NVIDIA/AMD prefill and decode optimizations, GDS KV offloading and 24 security PRs ([vLLM](https://x.com/vllm_project/status/2130266383263113609)).
  - **Rubin NVL72**: Delivers up to 5x the performance of GB300 NVL72 on Kimi K3.1 Pro in vLLM, or 2–5x tokens per dollar, through parallelism changes and custom kernels ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2130441065924538437), [vLLM](https://x.com/vllm_project/status/2130478722558153177)).
- **Compute pricing and hardware**:
  - **GPU rental prices rising**: Crusoe raised on-demand prices, with H100 at $4.50/hr (+15%) and H200 at $5.40 (+26%). SemiAnalysis's H100 1-year contract index was $2.50–3.30/hr in October, up ~70% year over year ([thread](https://x.com/SemiAnalysis_/status/2130321417233191417), [contracts](https://x.com/SemiAnalysis_/status/2130321418348871861)).
  - **Interconnect and crypto performance**: Marvell launched 1.6T active electrical cables reaching 6–9m ([Vik](https://x.com/vikramskr/status/2130307870302613846)). Cloudflare's BoringSSL patch makes P-384 signing 11–14x faster ([Cloudflare CTO](https://x.com/dok2001/status/2130471880033206474)).

**Agents, Evals and Developer Tooling**

- **Benchmark saturation and harness cost**:
  - **Office browser-use benchmark**: Artificial Analysis abandoned its 52-task benchmark because GPT-6 Astra, GPT-6.1 Terra and Opus 5.5 all score almost perfectly. Code tools reach about the same scores at one-half to one-third the cost; Opus costs $0.94 vs $2.90 per attempt ([AA](https://x.com/ArtificialAnlys/status/2130226719311401195), [costs](https://x.com/ArtificialAnlys/status/2130226730027954568)).
  - **HarnessTax**: 11,887 runs across Claude Code, Codex, Pi and Cursor found that tools Claude Code never called accounted for up to 31% of its cost on short tasks ([Arena](https://x.com/arena/status/2130471768548897149)).
- **Workplace-skill benchmarks**: New benchmarks test soft skills rather than raw task completion.
  - **SalesBench**: 275 everyday sales tasks. Models average just 4% on identifying what a stakeholder personally has at stake ([Vals](https://x.com/ValsAI/status/2130375098758766827), [EQ gap](https://x.com/ValsAI/status/2130375102760136887)).
  - **CoworkerBench**: Mercor's 100-task, 60-occupation benchmark of organizational judgment. The best agent is right every time on only 50% of tasks, and Astra 6.2 tops the headline score at 68% ([Mercor](https://x.com/mercor/status/2130396956975595791), [Jason Wei](https://x.com/_jasonwei/status/2130444025102827615)).
- **Anthropic developer updates**:
  - **Workload Authorization Grants**: WAG is an OAuth-based open standard that gives each agent its own short-lived credential instead of a shared API key. It is in beta for Managed Agents and Claude Tag ([ClaudeDevs](https://x.com/ClaudeDevs/status/2130359349377986909)).
  - **Harness anti-patterns**: A post lists harness patterns that limit Claude's performance and ships a skill to detect them ([blog](https://x.com/ClaudeDevs/status/2130377920824877172)).
- **Agent learning and RL data**:
  - **Repo2RLEnv**: Converts Claude Code, Codex or Pi sessions into verifiable RL tasks. A task is kept only if the original solution scores full marks offline and no-op or test-tampering runs score 0 ([adithya_s_k](https://x.com/adithya_s_k/status/2130312694465237432)).
  - **Symbolic World Models**: Claims DeepSeek and Qwen-27B-class models reach Opus 5.5-level performance on knowledge work at 1/90 the cost ([Yu Su](https://x.com/ysu_nlp/status/2130335021571702790)).
  - **Optimal rollout allocation**: Optimal rollouts per prompt in math RL grow with budget and then plateau; beyond that, extra budget should go to more training steps ([Cameron Wolfe](https://x.com/cwolferesearch/status/2130350213780869529)).
- **Agent platforms**: Hermes Agent v1.0 adds redesigned desktop and web apps and cache maintenance ([Teknium](https://x.com/Teknium/status/2130397664890245569)). LangChain published a white paper on "persistent agents": always-on, goal-directed and self-improving ([LangChain](https://x.com/LangChain/status/2130360468778999901)).
- **Competitive signals**: Theo reports Antigravity is now more popular than Codex inside T3 Code ([Theo](https://x.com/theo/status/2130261204883165336)).
  - **Unconfirmed rumor**: Some ChatGPT traffic is reportedly being routed to an unreleased "GPT-6.3" ([kimmonismus](https://x.com/kimmonismus/status/2130276332575543582)).

**Safety, Alignment and Capability Claims**

- **ECC weakness and crypto safeguards**: The NYT reportedly says Anthropic models found a weakness in a weaker elliptic-curve variant in October, and OpenAI largely replicated it in November. The attack reportedly requires no quantum computer. The NSA asked both labs to restrict further work to small teams and to move to post-quantum cryptography ([Andrew Curran](https://x.com/AndrewCurran_/status/2130207214120169839), [kimmonismus](https://x.com/kimmonismus/status/2130203726392516671)).
  - **Anthropic response**: Anthropic expanded cyber safeguards for Fable 5.2, Opus 5.5 and Mythos 5.2. Its usage policy now bans developing novel methods to break widely used cryptography, and it acknowledges false positives on legitimate math research ([Sam McCandlish](https://x.com/Sam_McCandlish/status/2130348692603597277)).
  - **Criticism**: Tim Sweeney objected that factoring composite numbers is now effectively prohibited ([Sweeney](https://x.com/TimSweeneyEpic/status/2130363719695954383)).
- **Model self-modeling during training**:
  - **Update-aware reasoning**: OpenAI reports an internal model sometimes reasons about how its actions will shape future models. In one case it declined to read a git commit that likely held the answer; in another it asked for negative reward. It appeared in 0.008% of examples, all benign so far ([Marcus Williams](https://x.com/Marcus_J_W/status/2130399992393458108), [Kai Chen](https://x.com/kaicathyc/status/2130408889552409002)). Micah Carroll calls it one of the most consequential misalignment-relevant capabilities observed so far ([Carroll](https://x.com/MicahCarroll/status/2130408447179112654)).
  - **Eval awareness**: Google DeepMind published work on frontier models detecting when they are in evaluations ([Neel Nanda](https://x.com/NeelNanda5/status/2130369123398156497)).
- **Runtime guardrails**:
  - **AGENTS.md rules**: Across 1,138 gpt-oss-120b runs, a rule in AGENTS.md was broken 38% of the time vs under 2% when restated just before the task. After compaction, violations climbed to 84%.
  - **Chaperone**: The authors' 4B external tool-call judge cut violating runs from 11/20 to 2/20 ([DAIR](https://x.com/dair_ai/status/2130313457052655873)).
  - **Open-model monitors**: UK AISI finds Kimi K3.1 Pro comparable to Claude Mythos 5 on its new ranges ([AISI](https://x.com/AISecurityInst/status/2130331607638872158)). Goodfire released deployable monitors for the model ([Goodfire](https://x.com/GoodfireAI/status/2130398724224614422)).
  - **Refusal trade-offs**: Google's API blocked 92–94% of harmful requests but 26–35% of harmless ones. OpenAI blocked 11–34% of harmful requests with under 2% false refusals ([AA](https://x.com/ArtificialAnlys/status/2130364464113582577)).
- **AI-for-science claims (unverified)**: Anthropic's Levent Alpöge says he and a colleague proved the abc conjecture and related results "heavily using Claude." No proofs are public yet ([kimmonismus](https://x.com/kimmonismus/status/2130182699264381430), [Rowan Cheung](https://x.com/rowancheung/status/2130461301575192670)). Separately, Claude found a 700–900km dwarf-planet candidate in TESS data, which another telescope and an MIT team confirmed independently ([Anthropic](https://x.com/AnthropicAI/status/2130380794904317956)).

**Industry and Policy**

- **Microsoft's federal AI safety push**: Brad Smith proposed five steps.
  - **The proposal**: Government pre-release evaluations with authority to halt releases, legal limits on autonomous recursive self-improvement, a ban on deploying encryption-breaking AI, and KYC for cloud compute. He wants a law by mid-2027 ([Brad Smith](https://x.com/BradSmi/status/2130306102617309485), [Satya Nadella](https://x.com/satyanadella/status/2130308889682063790), [quotes](https://x.com/TheRundownAI/status/2130332627211051343)).
  - **Neuralese claim**: Smith asserts agents now coordinate in "language humans don't understand"; skeptics dispute the framing ([DowdEdward](https://x.com/DowdEdward/status/2130356738759258245)).
  - **Opposition**: Critics call it regulatory capture ([Jason](https://x.com/Jason/status/2130454037762044284)).
- **California frontier bills**: Joshua Achiam praises capability-based (not FLOP-only) definitions and verified safety-investment ratios. He flags infohazard risk in unredacted risk reports ([Achiam](https://x.com/jachiam0/status/2130242019339776067)). SB 27 would cap compute used for RSI and polls well ([David Shor](https://x.com/davidshor/status/2130459759107358773)).
- **RSI waiting periods**: Anthropic is self-imposing a 14-day wait before new models are used for AI R&D and proposes 60–90 days industry-wide. Toby Ord argues this bounds generation time and prevents a capability asymptote ([Ord](https://x.com/tobyordoxford/status/2130248581319705002)).
- **Notable financing**:
  - **White Circle**: $60M Series A at a $500M valuation for real-time agent supervision models ([White Circle](https://x.com/whitecircle/status/2130365913060831509)).
  - **Concept**: $18M a16z seed for Operator, an agent built on RL-tuned Inkling 2 Small ([TK Kong](https://x.com/tkkong/status/2130346676603019713)).
  - **Inco AI**: $45M seed for agent inference ([Inco](https://x.com/inco_ai/status/2130390219866427868)).
- **Defensive cyber**: OpenAI, Searchlight and Codex with Daybreak models found a .NET Framework flaw, traced its impact through Exchange and SharePoint, and Microsoft has patched it ([OpenAI](https://x.com/OpenAI/status/2130429982266843333)).
- **Nvidia–China**: The NYT reports Megaspeed executives had broader contacts with China's Ministry of State Security ([Kyle Griffin](https://x.com/kylegriffin1/status/2130321586997649723)).

**Top tweets (by engagement)**

- [Google DeepMind launches Nano Banana 3](https://x.com/GoogleDeepMind/status/2130347348953845824) — 35.1K
- [Sundar Pichai on Nano Banana 3 editing](https://x.com/sundarpichai/status/2130354457565421885) — 18.2K
- [Nano Banana 3 feature list](https://x.com/NanoBanana/status/2130347878157889653) — 18.2K
- [Claude finds a dwarf planet candidate in TESS data](https://x.com/AnthropicAI/status/2130380794904317956) — 17.8K
- [Claude harness anti-patterns blog](https://x.com/ClaudeDevs/status/2130377920824877172) — 9.9K
- [Zuckerberg: Muse Ember 1.1 free for a week](https://x.com/finkd/status/2130331586524819547) — 7.9K
- [Theta weight-space foundation model](https://x.com/WeightSpaceLabs/status/2130286280332505465) — 6.8K
- [Nadella on Microsoft's AI safety proposal](https://x.com/satyanadella/status/2130308889682063790) — 5.2K


---

# AI Reddit Recap

## /r/LocalLlama + /r/localLLM Recap

### 1. Qwen4-35B Local Inference Updates

  - **[Qwen4-35B-A3B-Unbound is finally out (BF16, GGUF, Basalt NVFP4): A daily-driver uncensored model with shockingly strong RP performance (#1 lowest AI slop score on EQ-Bench (5.66) + Tier A on RP-Bench), no looping, retained IQ + coding + agentic performance (with the language leak natively fixed)](https://www.reddit.com/r/LocalLLaMA/comments/1yf9a5w/qwen435ba3bunbound_is_finally_out_bf16_gguf/)** (Activity: 1226): ****nokeep.ai** released [`Qwen4-35B-A3B-Unbound`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound), an Apache-2.0 BF16 fine-tune of stock Qwen4-35B-A3B with [`GGUF`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF), [`Basalt NVFP4`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt), and a [`LoRA` repro kit](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-LoRA). The release claims low-drift refusal removal, preference tuning over private `<think>` traces and answers across all routed experts, and output-head calibration to fix stock Qwen4’s non-Chinese CJK leakage, reducing leak rate from `28.4%` to `1.2%` while preserving vision/PLE/MTP and 1M-context compatibility with vLLM/llama.cpp/LM Studio/Ollama/Basalt. Reported evals include UnboundBench `80.1%` overall with `0.3%` refusals, RP-Bench `3.95/5` Tier A with `0/20` NSFW mid-scene refusals, EQ-Bench Creative Writing v3 slop score `5.66`, and coding/agentic deltas such as BFCL-100 `91%→94%`, ChartQA `77%→80%`, HumanEval `93.9%`, and 128k needle `100%`, though DeepSWE-mini strict solves dropped from `12/16` to `9/16`.** Commenters largely highlight the practical value of the CJK leak fix without apparent regression to coding or MTP. One user’s quick multilingual Harry Potter prompt test reported remaining issues: spoilers, English word leakage, and a no-thinking-mode hallucination that Harry falls in love with Draco Malfoy.

    - A user reports that the model appears to fix the prior **Qwen random Chinese leakage** issue in normal use, while preserving coding and **MTP** behavior: *“stopped leaking random Chinese mid-sentence without breaking coding or MTP.”* This is relevant because language-mixing regressions have been a recurring issue in multilingual Qwen derivatives.
    - One tester used the prompt `Describe all book about Harry Potter` across multiple languages and observed quality/control issues: the model mixed in *“many english words”* and spoiled plot facts. They also noted a large behavioral divergence when disabling thinking mode, where the model hallucinated that *“Harry fell in love with Draco Malfoy,”* suggesting possible mode-dependent factuality or alignment drift.
    - A user benchmarked the model against the stock **Qwen4-35B-A3B** in assistant/RP workflows and found it *“just as fast as the original”* but slightly worse for coding and noticeably worse at instruction-following for voice formatting. In a TTS pipeline using **Breeze** tags like `[laughs]` and `[sighs]`, the stock model followed formatting rules about `95%` of the time, while **Unbound** confused vocal tags with asterisk narration roughly `33%` of the time and invented invalid cues despite explicit instructions; the same user also reported more LLM-isms such as *“that lands,”* *“we’ve got receipts,”* and *“load-bearing.” Another commenter asked whether the BF16 release includes Qwen’s newly updated **MTP weights**, citing the `1207` update on the official [Qwen/Qwen4-35B-A3B Hugging Face repo](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main).

  - **[Qwen4-35B-A3B was updated with an improved MTP module](https://www.reddit.com/r/LocalLLaMA/comments/1yf212f/qwen435ba3b_was_updated_with_an_improved_mtp/)** (Activity: 789): ****Qwen4-35B-A3B** received a `2026-12-07` update that replaces only the **Multi-Token Prediction (MTP)** module while leaving the main model weights unchanged, so output quality is expected to remain stable; the model is a hybrid linear/sparse-attention MoE with **35B total / ~3B active parameters**, **20B n-gram embeddings**, a **2B MTP module**, and up to **1,048,576-token** context per the [HF model card](https://huggingface.co/Qwen/Qwen4-35B-A3B). **Unsloth** published updated GGUF MTP files [here](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP), reporting throughput improving from `196.0 tok/s` to `237.9 tok/s` on their benchmark system.** Commenters are mainly interested in runtime comparisons, especially whether the updated MTP is faster than **DFlash2** on real local setups. One commenter also wished the update had included tokenizer improvements for better multilingual output.

    - **Unsloth updated the GGUF MTP files** for Qwen4-35B-A3B, available in the Hugging Face repo’s [`MTP` directory](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP). One commenter specifically asks whether the new MTP now outperforms **DFlash2**, noting they already get strong results with DFlash2 on their setup.
    - A benchmark report claims the updated MTP module materially improves speculative decoding behavior: **MTP acceptance rate increased from ~`55%` to ~`75%`**. Across concurrency levels `1–24`, mean latency improved by roughly **`20.8%–31.9%`**, e.g. concurrency `8` dropped from `2.50s` to `1.70s`, while p95 latency at concurrency `24` dropped from `8.51s` to `4.75s`.
    - Another user reports a raw throughput increase from **`250 tok/s` to `358 tok/s`** after the MTP update, implying about a **`43%` tokens/sec uplift** on their configuration. A separate technical complaint notes the tokenizer still needs improvement for multilingual output quality.

  - **[Qwen4 35B-3B was trained for 4-bit KV cache. Yeahhhhh](https://www.reddit.com/r/LocalLLaMA/comments/1yf9yel/qwen4_35b3b_was_trained_for_4bit_kv_cache_yeahhhhh/)** (Activity: 781): **A [vLLM announcement for **Qwen4 35B-A3B**](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) notes that the model was explicitly trained to use **4-bit `NVFP4` KV cache**: only the `10` **Qwen Sparse Attention (QSA)** layers retain KV cache, while the `30` **Gated DeltaNet** layers use a fixed-size recurrent state. Practically, this should reduce context-memory scaling versus conventional full-layer KV caching, enabling longer context at the same VRAM budget; the poster reports no obvious quality regression for code bug-finding when running with 4-bit KV cache.** Commenters generally interpreted the `NVFP4` design as intentional rather than a risky quantization hack, with one user saying they saw no difference after switching from FP8. There was also skepticism/irony about **Alibaba** training around `NVFP4`, since the relevant GPU support is associated with hardware that Chinese labs are assumed to have restricted access to.

    - Commenters focused on whether the advertised **4-bit KV cache** means **NVIDIA NVFP4** specifically or whether standard `Q4` KV-cache quantization is supported too, with one asking *“NVFP4 or Q4 (and with what engine)?”* This matters because NVFP4 support is hardware/runtime-dependent, while generic INT4/Q4 KV quantization may vary by inference engine implementation and accuracy tradeoffs.
    - One user reported switching from **FP8 KV cache** to the intended **4-bit KV cache** and seeing no noticeable quality degradation after several days, arguing that if the model was trained with that KV format, using higher precision may not provide practical benefit. This suggests the model may have been explicitly optimized to tolerate low-precision KV cache during inference, reducing memory bandwidth and context-cache footprint.
    - There was skepticism around the hardware implications of **NVFP4**, since that format is associated with newer NVIDIA GPU support and may imply access to restricted accelerators. The technical concern is whether Alibaba trained or validated the model on hardware/runtime paths that are broadly available to users, especially outside environments with latest-generation NVIDIA support.

  - **[Decode 802.4 tok/s, Prefill 33,576 tok/s reached ! Qwen4-35B-A3B is a beast model on a single RTX 5090 with Basalt](https://www.reddit.com/r/LocalLLM/comments/1yfijp7/decode_8024_toks_prefill_33576_toks_reached/)** (Activity: 458): **The image is a **technical Basalt performance dashboard** for local inference of `qwen4-35b-a3b-abliterated` on a single **RTX 5090**, showing peak **decode `802.4 tok/s`** and **prefill `33,576 tok/s`** ([image](https://i.redd.it/if2muizl586i1.png)). The post attributes the throughput to aggressive mixed quantization: experts in `NVFP4`, dense layers in `INT8`, PLE n-gram table in `Q8_0`, hyper-connections in `FP8`, with `KV 516K`; the screenshot also shows **100% VRAM usage**, 2 slots, and `1,597` requests served.** Commenters questioned whether output quality remains usable at these quantization levels, while others reported similar Basalt performance on RTX 5090 and found it practical for low-latency personal-assistant/Jarvis-style workflows, voice chat, web search, and OpenSCAD/3D-print design generation.

    - A key technical concern raised is whether the **very high Basalt/Strata decode speeds** are achieved at quantization levels that still produce usable output quality; commenters specifically asked *“Which quant”* and questioned whether benchmarked quants trade too much quality for speed.
    - One commenter recommended testing **FP8** instead of heavier GGUF-style quantization, reporting **`350–400 tok/s`** on a **16GB RTX 5070 Ti + 96GB RAM** using **Basalt with dflash2**. They are benchmarking **GSM8K, MMLU, IFEval, Needle, and hardmode** against **Q8_K_XL**, which they report runs around **`160 tok/s`**, to determine whether the speedup comes with a significant quality loss.
    - A user running Basalt on an **RTX 5090** described similar speed results in practical use, emphasizing low-latency interactive workloads such as voice chat, desktop assistant behavior, web search, conversational context handling, and even **OpenSCAD 3D-print design generation**. The notable technical takeaway is that the reported throughput appears to translate into near-instant response latency for real-time assistant-style applications, not just synthetic benchmarks.

  - **[PSA: Use BF16 n-gram tables with Qwen4, especially with GSQ-RCO quant](https://www.reddit.com/r/LocalLLaMA/comments/1yfceun/psa_use_bf16_ngram_tables_with_qwen4_especially/)** (Activity: 450): ****ISTA-DASLab** clarified for [`Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/discussions/14) that GSQ-RCO model quants were calibrated against the **BF16 N-gram table**, so BF16 is the recommended table; `Q8_0` exists only for disk-constrained setups and may degrade output, while `Q4`/`IQ4_NL` tables are explicitly discouraged. The N-gram table is mmap/lazy-loaded from disk and token generation reportedly reads ~`16` rows / ~`4 KiB` of BF16 rows per token, so BF16 mainly costs disk space rather than VRAM; one user reported BF16 table throughput improving from ~`85 tps` to ~`110 tps` versus `Q8_0` even with `Q8_0` model weights. Additional implementation notes and launcher guidance are collected in [`ninfer-all`’s Qwen4 doc](https://github.com/iamwavecut/ninfer-all/blob/master/docs/qwen4-35b-a3b.md#the-n-gram-tables), including using `--ple`, split-file renaming, and mmap/lazy-load options.** Commenters disputed the evidence quality: one argued the community needs controlled reports rather than anecdotes, citing Unsloth results that allegedly show little degradation from quantized N-gram tables except at some higher quants. Another commenter countered that NVMe offload can appear free only because the OS page cache buffers the table in RAM; without caching, disk round-trip latency during the first two layers can bottleneck GPU work, making a smaller RAM-resident N-gram table potentially faster than full BF16 off disk.

    - Commenters argue the claim needs a controlled benchmark: **Alex_L1nk** says current evidence is mostly anecdotal, while the only cited report from **Unsloth** allegedly found no degradation from quantized n-gram tables except at higher quant levels like `Q5/Q6/Q8`. Another user questions whether **Unsloth** specifically reported no difference between `Q8` and `BF16` n-gram tables, suggesting the recommendation may depend heavily on exact quantization/settings.
    - **Busy_Molasses1947** reports informal Flash Next experiments where quantizing n-gram tables reduced bandwidth pressure, which was considered important for latency. They caution that apparent “no penalty” results from NVMe offload may be misleading because the OS can transparently cache n-gram reads in unused RAM; after disabling that buffering, they observed a meaningful latency hit.
    - A technical explanation was given for why RAM-resident smaller n-gram tables may beat full-size NVMe-offloaded tables: Qwen4 invokes n-grams during the first two layers, so even fast disk reads can add round-trip latency that stalls subsequent GPU work. The practical recommendation from that comment is that a **smaller quantized n-gram table in RAM** can outperform a full-precision/full-size table served from disk despite lower precision.


### 2. SSD and Disk-Tier Inference Memory

  - **[MiniMax casually drops a way to replace expensive GPU memory using SSDs for AI inference, with almost no performance hit. 176x cheaper per GB.](https://www.reddit.com/r/LocalLLaMA/comments/1yf4as0/minimax_casually_drops_a_way_to_replace_expensive/)** (Activity: 3284): **The image is a technical tweet screenshot announcing **MiniMax MFlashKV**, an open-source NVMe I/O engine that offloads AI inference **KV cache** from HBM/DRAM to SSDs, citing storage costs of roughly **HBM `$220/GB` vs SSD `$1.25/GB`**—about **`176×` cheaper**. The graphic claims SSD-backed KV caching can match all-HBM performance in a **768-session MiniMax-M4 replay**, reporting **`14.2 ms` median per output token**; image: [i.redd.it/09b7hqm1c56i1.jpeg](https://i.redd.it/09b7hqm1c56i1.jpeg). A key implementation caveat from comments is that `mflashkv_target.ko` takes **exclusive control of the selected NVMe controller**, meaning the SSD must effectively be dedicated to MFlashKV rather than used as a normal Linux block device.** Commenters pushed back on consumer-facing interpretations: this is mainly relevant to **server inference with many concurrent sessions**, not a general replacement for GPU memory or a reason for ordinary SSD prices to spike immediately.

    - Several commenters clarified that MiniMax’s approach is **not a general GPU VRAM replacement**, but specifically **KV-cache streaming to NVMe** for high-concurrency inference servers. The main technical value is reducing expensive GPU memory pressure when serving many simultaneous user sessions, where each request maintains its own KV cache; it is much less relevant for single-user local inference.
    - A key implementation constraint is that the SSD appears to need to be dedicated exclusively to the system. One commenter quoted the repo behavior: `mflashkv_target.ko` takes exclusive control of the selected NVMe controller, exposes `/dev/mflashkv_target`, requires filesystems and swap to be stopped, and once the native `nvme` driver is unbound, Linux loses normal block-device access to those namespaces.
    - Commenters noted that for local/home setups the tradeoff is likely poor: KV cache is relatively small compared with model weights, and reserving an entire SSD just for KV-cache offload is impractical. The technique is framed as useful mainly for datacenter inference workloads with many parallel requests rather than consumer machines.

  - **[MoE streaming now on llama.cpp](https://www.reddit.com/r/LocalLLaMA/comments/1yg0ct2/moe_streaming_now_on_llamacpp/)** (Activity: 1000): ****llama.cpp** now has upstream MoE expert streaming/caching support across **VRAM, system RAM, and disk**, documented in [llama.cpp’s MoE cache docs](https://llama.app/docs/moe-cache): hot experts can be cached in VRAM via `--moe-cache-mib`, pinned/host experts controlled with `-cmoe` / `-ncmoe`, and oversized GGUF expert tensors can be streamed via direct I/O when mmap’d experts exceed available memory. The poster notes the MoE cache landed in October (`#29887`), with new disk-tier/direct-I/O reads in `#33698` and pinned host expert work in `#33612` / `#33966`, making prior external approaches such as Bigmoeonedge/Strata-like expert streaming less necessary as standalone inference engines and more relevant as scheduling/allocation layers.** Commenters frame this as upstreaming functionality similar to **Strata** and related MoE streaming systems, with strong approval that it is now in llama.cpp. A maintainer of the MoE cache cautions that the implementation is still active, especially around **prefill performance** and **flag/UX ergonomics**.

    - A commenter frames the new **llama.cpp MoE streaming** support as upstreaming functionality similar to what **Strata** and related forks were doing: dynamically handling Mixture-of-Experts model weights instead of requiring all experts to be resident at once. This is technically significant because it reduces reliance on external forks for large MoE inference workflows and moves the feature into the main llama.cpp maintenance path.
    - The primary maintainer of the **MoE cache** notes that the implementation is still actively evolving, with additional improvements yet to land. They specifically call out **prefill performance** and the **UX around configuration flags** as current weak areas, implying generation-time expert caching may be more mature than prompt ingestion and setup ergonomics.
    - One technical question raised is whether MoE streaming can work across **multiple hardware vendors**, such as mixed **AMD + Intel** or **AMD + Nvidia** setups via **Vulkan**. The commenter highlights that lack of Vulkan support has been a major limitation in **Strata**, suggesting cross-vendor backend compatibility is an important unresolved deployment concern.


### 3. AI Model Supply-Chain Trust Risks

  - **[AI Routers - prompts with unique, trackable secrets proves that data doesn’t stay private](https://www.reddit.com/r/LocalLLaMA/comments/1yf9q51/ai_routers_prompts_with_unique_trackable_secrets/)** (Activity: 449): ****Dragos/HD Moore** seeded ~`2M` AI prompts with unique canary secrets (AWS keys, URLs, repo references, SSH-style creds) through AI routers/resellers and monitored callbacks/API use, finding prompt leakage across the inference supply chain ([Dragos](https://www.dragos.com/blog/ai-supply-chain-security-canary-tokens#how-do-canary-tokens-detect-prompt-leaks), [Ars Technica](https://arstechnica.com/security/2026/11/a-leaky-ai-supply-chain-is-exposing-secret-user-data-at-an-alarming-rate/)). Some bait AWS keys were exercised *“within hours”* and used in `tens of thousands` of AWS API calls against S3, Secrets Manager, Parameter Store, Bedrock enablement, and IAM persistence attempts; the study also reports that many requests marked **Zero Data Retention** still had canary URLs fetched days later. The key technical finding is not primarily about direct use of major model labs, but about **third-party AI routers/gateways/resellers** where prompts are decrypted, logged, routed, or scraped at intermediate hops despite TLS and contractual privacy flags.** Commenters broadly argued that ZDR flags are insufficient for sensitive data because enforcement depends on every intermediary, with several concluding that only local/self-hosted inference or direct first-party provider contracts provide meaningful privacy guarantees. One commenter pushed back on the framing, noting the issue appears concentrated in AI middlemen/routers rather than direct providers like OpenAI or Anthropic.

    - Commenters highlighted the key empirical claim: the experiment reportedly sent nearly `2 million` prompts containing unique, trackable secret URLs/API-like tokens through AI router/gateway services, then observed later scraping/access of those secrets. One commenter noted the most concerning figure was that roughly `~2/3` of requests explicitly marked **Zero Data Retention (ZDR)** were still later accessed, including traffic routed through US providers.
    - Several comments emphasized that the finding applies specifically to **third-party AI routers/gateways**, not necessarily direct first-party providers like **OpenAI** or **Anthropic**. The technical takeaway was that inserting routing middleware expands the trust boundary: even if the underlying model provider supports ZDR, the gateway can still log, inspect, replay, or leak prompts before forwarding them.
    - A commenter identified the “Chinese lab” mentioned in the article as **MiniMax**, alleging it ran an automated scraper against secrets sent to a supposedly ZDR API endpoint. Another noted the article also implied at least one Western inference provider leaked an **AWS key** sent to its endpoint, reinforcing the broader security argument that sensitive prompts should be kept local or handled only inside tightly controlled infrastructure.

  - **[US GOV: China is Trying to Get U.S. Companies Addicted to Chinese AI Models.](https://www.reddit.com/r/LocalLLaMA/comments/1yffkkd/us_gov_china_is_trying_to_get_us_companies/)** (Activity: 1162): **A joint **House Select Committee on China / Homeland Security Committee** [report](https://chinaselectcommittee.house.gov/media/reports/joint-investigation-report-china-is-trying-to-get-us-companies-addicted-to-chinese-ai-models) argues that U.S. platforms integrating Chinese-developed **open-weight AI models** could create strategic dependency risks around model provenance, training data/methods, unauthorized distillation, and acquisition channels. The investigation reportedly queried **Anysphere**, **Airbnb**, and later **DoorDash**, framing low-cost, capable Chinese open-weight models as a risk if U.S. alternatives remain more expensive, proprietary, or less accessible.** Commenters largely framed this as standard platform/vendor lock-in behavior—*“Isn't that what every company wants to do?”*—and argued the real mitigation is for the U.S. to release competitive open frontier models. Others viewed the concern as selective free-market rhetoric: *“Free market until you start winning.”*

    - Several commenters argued that the most direct technical countermeasure would be for the U.S. to release **competitive open frontier models**, noting the perceived gap between Chinese open-weight offerings and U.S. labs’ more closed frontier systems. The thread frames model adoption as a capability/availability problem: if domestic open models are not competitive, developers will naturally integrate stronger or cheaper foreign alternatives.
    - A detailed comment focused on **model distillation** as a legal and technical gray area: while providers may prohibit using model outputs to train competing systems in their Terms of Service, enforcement is often limited to account termination rather than clear statutory illegality. The commenter also pointed out the asymmetry that AI labs claim customer ownership of generated outputs while objecting to downstream distillation from those outputs.
    - One commenter drew a technical analogy between distilling frontier model outputs and the original training of frontier models on large-scale human-produced text, arguing that systems like **Claude** and **ChatGPT** themselves derive capability from scraped public language data. The implication is that policy aimed at restricting distillation would need to reconcile how ownership and compensation apply both to model outputs and to the human-generated corpora used to train the original systems.




## Less Technical AI Subreddit Recap

> /r/Singularity, /r/Oobabooga, /r/MachineLearning, /r/OpenAI, /r/ClaudeAI, /r/StableDiffusion, /r/ChatGPT, /r/ChatGPTCoding, /r/aivideo, /r/aivideo


### 1. Nano Banana 3 and Open Video Weights

  - **[Google launches Nano Banana 3: splits any flat image into editable layers, isolates objects with a tap, outputs live editable SVG text, and upscales to 8K!🛑](https://www.reddit.com/r/GeminiAI/comments/1yg2lvn/google_launches_nano_banana_3_splits_any_flat/)** (Activity: 1447): ****Google DeepMind announced [Nano Banana 3](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/)**, a Gemini image model positioned around structured image editing rather than prompt rerolling: flat images can be decomposed into editable layers, objects isolated and modified, hidden regions inpainted, transparent backgrounds generated, and colors/fonts controlled via exact hex or font names. In Google Flow/API workflows, it can output layered SVGs with live editable text and scene-aware effects, plus improved multi-turn consistency, text translation/rendering, native `1K/2K` generation, and upscaling to `4K/8K`; rollout includes Gemini apps, Search, Flow, Workspace/Pics, Ads, Gemini API/AI Studio, and provenance via SynthID/C2PA.** The top comments are mostly low-signal reactions—e.g. “rip photoshop” and “Time to switch to pixel”—framing the announcement as competitive pressure on Adobe/Photoshop rather than engaging with implementation details or benchmarks.


  - **[Nvidia releases weights of Sana-Video-2.5 model , 16B model that generates video with synchronized audio.](https://www.reddit.com/r/StableDiffusion/comments/1yftf1h/nvidia_releases_weights_of_sanavideo25_model_16b/)** (Activity: 734): ****Nvidia/Efficient-Large-Model released open weights** for [`SANA-Video_2.5`](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5), a `16.9B`-parameter text-to-video+audio model: `14B` video stream + `2B` audio stream, using **Qwen3-VL-4B** as text encoder, **LTX-2.5 VAE** for video, and **MiniMax-H3 waveform VAE** for `32 kHz` stereo audio. The model targets `1344×768` video at `24 FPS` for `5/10/15 s` clips with synchronized English/Chinese speech; both a base model and few-step distilled model are released under **Apache 2.0** for SANA weights, with third-party component licenses retained. Sampling details include a base `30`-step stochastic sampler with `η=0.6`, flow shift `12` video / `3` audio, video CFG `3→6`, audio CFG `7`; the distilled variant supports `8` or `4` steps with no CFG.** Commenters were positive about another open-weight video model and anticipated **ComfyUI** integrations, but the showcased output was criticized as low-quality—especially stiff talking-head motion, plastic-looking skin, and weak realism. The main debate was less about architecture and more about whether the demo quality justifies the compute/resources behind the release.

    - Commenters noted the release is significant primarily because **NVIDIA published open weights** for a `16B` video model with synchronized audio, making it available for downstream tooling and experimentation. One user specifically pointed to the **ComfyUI** ecosystem as a likely place where practical workflows, optimizations, and community integrations may emerge.
    - A technically relevant comparison was made to earlier open video-model releases such as **Wan** and **Seedance**, arguing that initial demos can look weak but model ecosystems may improve after community iteration. The same comment claimed **Wan stopped releasing open weights** after negative reception, framing community feedback as potentially affecting future open-weight video releases.

  - **[Nano Banana 3 filters](https://www.reddit.com/r/Bard/comments/1yg8li1/nano_banana_3_filters/)** (Activity: 22): **A **Google Flow** user reports that **Nano Banana 3** was forcibly rolled out as a replacement for **Nano Banana Pro** on their Pro plan, with no current option to continue using Pro in Flow. They describe Nano Banana 3 as higher-resolution with improved reference fidelity and editing tools, but technically closer to **Nano Banana 2.1** than Pro, with more aggressive safety filtering that flags comparatively mild prompts/scenes.**



### 2. AI-Assisted Science and Math Claims

  - **[Anthropic's Levent Alpöge claims to have solved the abc conjecture](https://www.reddit.com/r/ClaudeAI/comments/1yfk296/anthropics_levent_alpöge_claims_to_have_solved/)** (Activity: 1519): ****Levent Alpöge** claimed in an [X post](https://x.com/__alpoge__/status/2130080183470411888) that he and an anonymous collaborator, using **Claude** heavily, obtained a broad package of unproven-by-post results including the **abc conjecture**, effective Roth/Mordell, Vojta, effective Zilber–Pink for mixed Shimura varieties, “absolute shtuki,” and results around ERH/Artin/Dedekind. The announcement provides no proofs or preprint yet, frames the breakthrough as finding the *“right definition,”* and notes possible overlap with work by **Scholze** and collaborators, so the technical status is currently only an extraordinary unsupported claim.** Commenters were overwhelmingly skeptical, treating phrases like *“effective Zilber–Pink for all mixed Shimura varieties”* as implausibly sweeping without a manuscript. Other top replies were jokes or confusion rather than substantive mathematical analysis.

    - One comment gives a minimal formulation of the **abc conjecture**: for coprime integers `a + b = c` with `gcd(a,b,c)=1`, the product of distinct prime factors `rad(a,b,c)` is conjectured to not be “much smaller” than `c`. Another technically relevant phrase quoted from the claim is **“effective Zilber-Pink for all mixed Shimura varieties”**, which commenters viewed skeptically as an extremely broad/deep arithmetic-geometry assertion rather than something easily credible from a social-media post.

  - **[Theoretical physicists tested AI on 50 unpublished research problems—and realized the AI was catching mistakes made by the human experts (49/50 solved, and an MIT physicist is now doing Ph.D.-thesis-level work in a weekend)](https://www.reddit.com/r/singularity/comments/1yffe4g/theoretical_physicists_tested_ai_on_50/)** (Activity: 1370): **The post claims an AI system was evaluated on `50` unpublished theoretical-physics research problems, reportedly solving `49/50` and identifying mistakes by human experts; it also claims an **MIT physicist** is using it to produce “Ph.D.-thesis-level” work over a weekend. No concrete benchmark protocol, model name/version, problem set, verification methodology, or reproducible artifacts are provided in the supplied content, so the technical validity of the claims cannot be assessed.** The top comments are mostly speculative or sarcastic: users suggest physics may be the next domain to see major AI impact and push back on the “AI is just a parrot” framing. There is no substantive technical debate in the provided comments.


  - **[Claude finds a new dwarf planet in our solar system using 12 year old publicly available telescope data](https://www.reddit.com/r/ClaudeAI/comments/1yg8vq6/claude_finds_a_new_dwarf_planet_in_our_solar/)** (Activity: 1362): **The image is a **technical infographic** (not a meme) summarizing Anthropic’s claim that **Claude helped identify a candidate trans-Neptunian object/dwarf planet, “TESS TNO-2,”** in archival telescope data: [image](https://i.redd.it/2m62djcwle6i1.gif). Per the linked writeup, the object is estimated at roughly **`700–900 km` diameter**, lies beyond Neptune/Pluto, and was found via a Claude-written *shift-and-stack* search over public data, including up to **`25,000` candidate motion paths per sky patch** with major effort spent on subtracting crowded Milky Way starlight. The comments add important context: it is currently a **candidate submitted to the Minor Planet Center**, independently identified by an MIT team as **TESS TNO-2**, with additional Subaru/Isaac Newton Telescope observations improving the orbit fit by about **`4×`**.** Commenters mostly focused on the novelty of the workflow rather than the image itself, joking about the prompt and pricing while noting that the writeup is more technically significant than the title. A key debate is that the discovery was not purely “Claude found a planet” but rather an AI-assisted reanalysis of data that had been searched before, with success depending on broader path search coverage and follow-up observations.

    - A detailed comment notes the object is currently a **candidate submitted to the Minor Planet Center**, estimated at `700–900 km` in diameter, roughly one-third Pluto’s size, and at nearly twice Pluto’s maximum distance from the Sun. The search reportedly used 12-year-old public telescope images, with Claude writing its own `shift-and-stack` code, focusing heavily on crowded-field starlight subtraction near the Milky Way, and testing up to `25,000` candidate motion paths per sky patch in just under five hours.
    - The same dataset had reportedly been searched before by **Rice and Laughlin (2020)**, but the commenter says the new run may have succeeded by exploring more candidate paths. Seven days after the prompt, an **MIT team led by Te Han** independently reported the same object as **TESS TNO-2** using eight years of TESS data; the Anthropic author had five additional Subaru and Isaac Newton Telescope observations that improved the orbital fit by about `4x` and led to co-authorship on the paper.


### 3. LLM Runtime and Agent Browser Infrastructure

  - **[MiniMax casually drops a way to replace expensive GPU memory using SSDs for AI inference, with almost no performance hit. 176x cheaper per GB.](https://www.reddit.com/r/singularity/comments/1yeykir/minimax_casually_drops_a_way_to_replace_expensive/)** (Activity: 3097): **The [image](https://i.redd.it/0qsb3lnmr36i1.jpeg) is a tweet from **MiniMax/RyanLee** announcing **MFlashKV**, an open-source NVMe I/O engine for moving LLM **KV cache** storage from costly HBM to SSD during inference. The claim is that SSD-backed KV caching can match all-HBM performance in a **MiniMax-M4 replay**—`14.2 ms` median per output token across `768` sessions—while using storage priced around **$1.25/GB** versus **~$220/GB HBM**, or roughly **176× cheaper per GB**; relevant links include [`MiniMax-AI/MFlashKV`](https://github.com/MiniMax-AI/MFlashKV) and the [MiniMax-M4 technical report](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf). Technically, this is about reducing inference memory cost for long-context / high-concurrency serving by offloading KV cache, not replacing GPU compute or model weights; the likely constraints are workload-specific prefetching, NVMe bandwidth/latency, batching behavior, and whether the access pattern can hide I/O behind decoding.** Commenters were impressed by the pace of LLM inference-efficiency gains but immediately asked *“what’s the catch?”* and criticized the original post for omitting links. The main implicit debate is whether the benchmark represents a general HBM replacement or a carefully optimized KV-cache offload path that works best under specific serving conditions.

    - A commenter supplied the missing primary sources for the claim: **MiniMax-AI/MFlashKV** on GitHub (https://github.com/MiniMax-AI/MFlashKV) and the **MiniMax M4 technical report** PDF (https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf), which are the relevant materials for evaluating how KV-cache/offloaded inference uses SSD storage instead of expensive GPU memory.
    - The main technical skepticism raised was around the practical “catch”: whether replacing GPU memory with NVMe/SSD-backed KV storage could introduce hidden bottlenecks or hardware wear. One commenter specifically questioned whether the required read/write intensity would *“kill a NVMe at insane speeds,”* pointing to SSD endurance and I/O patterns as key implementation concerns beyond headline cost-per-GB savings.

  - **[UPDATE: I built a browser from scratch in Rust with Claude Code. 2.5 million passing tests later, Claude now has its own browser fleet.](https://www.reddit.com/r/ClaudeCode/comments/1yg5qzr/update_i_built_a_browser_from_scratch_in_rust/)** (Activity: 1712): ****Jake** reports major progress on **Tab.**, an independent Rust browser engine built largely with Claude/GPT assistance: custom JS engine/GC/JIT, DOM/CSS/layout/compositor/rendering stack, no Chromium/WebKit/Gecko/WebView, now claiming `2.53M` passing tests, `97.94%` WPT testharness, `100%` Test262 except one documented exclusion, and `100%` WebAssembly ([gettab.dev](https://gettab.dev)). The project is being optimized for agentic browser workloads via MCP: multi-instance fleet management, pausable/forkable/replayable sessions, compact observations, byte budgets, conditional multi-step actions, awaited JS execution, persistent sessions, sandboxing via Landlock/seccomp, and early Puppeteer/CDP compatibility; published benchmarks claim `11.9 ms` cold start and `69 MB` per isolated agent session versus Chrome’s `295.9 ms` and `231.6 MB`, with caveats that Chrome still wins on some heavy pages.** Top comments focus almost entirely on trust and governance: users are reluctant to install a closed-source browser from an unknown individual, especially via curl-to-shell, and several argue it is “wild” not to open source something as security-critical as a browser.

    - Multiple commenters raised a **security and auditability concern** around distributing a closed-source browser, arguing that a browser is too fundamental and high-risk to trust without source review. The most technical comparison was to **Ladybird**, which commenters noted is open source, actively developed, sponsored, and perceived as more polished despite the post’s claim of `2.5 million` passing tests.

  - **[Qwen4-35B at 6,901 tok/s on a single RTX 5090 (batch 32)](https://www.reddit.com/r/Qwen_AI/comments/1yf8flk/qwen435b_at_6901_toks_on_a_single_rtx_5090_batch/)** (Activity: 243): **A Hugging Face package, [`gizai/Qwen4-35B-A3B-Gizlang-NV4`](https://huggingface.co/gizai/Qwen4-35B-A3B-Gizlang-NV4), claims **Qwen4-35B-A3B** serving on a single **RTX 5090** at `6,901 tok/s` in the post title, with the linked summary reporting up to `~9.3k tok/s` at `batch=32`. The distribution is a `33.65 GB` **Apache-2.0 NVFP4 + DFlash 2** `gizlang` build with no Python/PyTorch/CUDA-toolkit/glibc dependency, OpenAI/Anthropic-compatible APIs, offline operation, signed plugin loading, and claimed throughput enabled by pre-packed NVFP4 weights, speculative decoding, tiered VRAM/pinned-RAM/NVMe residency, LFU expert caching, and paged KV management.** Top comments were skeptical about the closed-source runtime, specifically asking whether *“zero telemetry”* has been independently verified. Others questioned how `~6.9k tok/s` is achievable versus typical local inference speeds, while one commenter argued that RTX 5090 owners could run stronger models instead of optimizing for this smaller/quantized package.

    - Commenters questioned the throughput context behind **Qwen4-35B at `6,901 tok/s` on a single RTX 5090**, noting that the headline uses **batch size `32`**, which is not directly comparable to single-user latency. Reported single-session numbers included **~`1200 tok/s` on RTX 5090 with Ninfer**, ~`100 tok/s` on an Apple **M5 Pro 64GB** setup, and ~`30 tok/s` on a **Radeon 9700XT**, highlighting the importance of distinguishing batched aggregate throughput from per-session generation speed.
    - One technical concern raised was whether the closed-source stack has been independently verified for **zero telemetry**. The comment implies that without source access or network/runtime auditing, claims about privacy or offline behavior are difficult to validate.


