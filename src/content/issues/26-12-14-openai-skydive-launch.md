---
id: MjAyNS0x
title: OpenAI launches Skydive for real-time voice-driven Mac control
date: '2026-12-14T05:44:39.731046Z'
description: >-
  **OpenAI** launched **Skydive**, a new ChatGPT/Codex mode enabling real-time
  voice and text control of Macs, described as a new input paradigm. It features
  a **live video stream perception pipeline**, uses **WebRTC** transport, and
  achieves response times **17× to 26× faster** than previous ChatGPT computer
  use. Skydive runs on a fast continuous-streaming model based on **6.1 Terra**
  and is currently available for macOS to ChatGPT Pro and Business Premium
  users, with Windows support coming soon. The launch was highlighted by CEO
  **sama** and includes accessibility benefits demonstrated by comedian Steve
  Way.
companies:
  - openai
models:
  - codex
  - chatgpt
  - 6.1-terra
topics:
  - multimodality
  - real-time-processing
  - voice-control
  - model-efficiency
  - web-rtc
  - latency
  - accessibility
people:
  - sama
  - markchen90
  - giffmana
  - teortaxesTex
---


**a quiet day.**

> AI News for 12/12/2026-12/14/2026. We checked 12 subreddits, [544 Twitters](https://twitter.com/i/lists/1585430245762441216) and no further Discords. [AINews' website](https://news.smol.ai/) lets you search all past issues. As a reminder, [AINews is now a section of Latent Space](https://www.latent.space/p/2026). You can [opt in/out](https://support.substack.com/hc/en-us/articles/8914938285204-How-do-I-subscribe-to-or-unsubscribe-from-a-section-on-Substack) of email frequencies!




---

# AI Twitter Recap


**Top Story: OpenAI Skydive launch, real-time voice-driven computer use**

## What happened


**On Dec 14, OpenAI launched Skydive, a ChatGPT/Codex mode that operates your Mac in real time while you talk or type. OpenAI positions it as a new input paradigm, not an incremental agent feature.**

- **Teaser and livestream.** OpenAI's ["Dive in."](https://x.com/OpenAI/status/2132513502808182876) and Altman's ["got some magic for you today!"](https://x.com/sama/status/2132515465570419164) preceded an 11am PT livestream ([@gdb](https://x.com/gdb/status/2132526157287547213), [@BorisMPower](https://x.com/BorisMPower/status/2132531456471933438)) tagged ["Use your computer at the speed of thought"](https://x.com/OpenAI/status/2132548735767036077). [@kimmonismus](https://x.com/kimmonismus/status/2132538796638093535) noted the "instant computer use" rumors were confirmed.
- **Official launch post** ([@OpenAI](https://x.com/OpenAI/status/2132557293476823050), ~86.6K engagement): "You speak. Skydive does." You tell it what you want by voice or text and watch it happen "at lightning speed."
- **How to use it** ([@OpenAI](https://x.com/OpenAI/status/2132557296790298748)):
  - Update the desktop app and click the new icon bottom-left, next to your profile.
  - It can start acting while you are still talking.
  - You can switch between voice and text at any time.
- **Codex integration** ([@OpenAIDevs](https://x.com/OpenAIDevs/status/2132559140262416852)): Skydive also ships in the Codex desktop app. You can interrupt mid-action by voice or text. Developer examples include digging through a cloud console, testing a local build and navigating unfamiliar tools.
- **Availability** ([@OpenAI](https://x.com/OpenAI/status/2132557299093017008), [@OpenAIDevs](https://x.com/OpenAIDevs/status/2132559152346231000), [docs](https://x.com/OpenAIDevs/status/2132559152346231000)):
  - macOS only.
  - ChatGPT Pro users outside the EEA, UK and Switzerland, plus Business Premium users everywhere.
  - Windows and the excluded regions are promised "soon."
- **Press framing.** Bloomberg's [@markgurman](https://x.com/markgurman/status/2132553237920162272): Altman likens Skydive to the next input paradigm after multi-touch, with control at "human or faster than human" speed. Also covered by [Axios](https://x.com/axios/status/2132552872722059641) and [The Rundown](https://x.com/TheRundownAI/status/2132552783496921566) ("over 10x faster than the company's old computer use").
- **Accessibility demo.** OpenAI's most-amplified clip ([@OpenAI](https://x.com/OpenAI/status/2132580140375040288), 8.7K) features comedian Steve Way, who lost keyboard use after an injury, editing video in Adobe Premiere by voice alone ([@TheRundownAI](https://x.com/TheRundownAI/status/2132580211518771412)). His quote: "If I had this when my body started to decline, I would not have had all the mental anguish."

## Technical details


- **Latency claims (vendor-reported).** Response time is **17× faster on the Default tier and 26× faster on the Fastest tier** than the same model using existing ChatGPT computer use ([@scaling01](https://x.com/scaling01/status/2132553342869995614), quoting OpenAI).
- **Perception pipeline.** Skydive no longer takes individual screenshots; it consumes a **live video stream**. This aligns with OpenAI's GPT-6.3 claim that models now perceive motion and sound in video end-to-end ([@hqmank](https://x.com/hqmank/status/2131982229488492833)).
- **Transport and speed:**
  - Transport is **WebRTC** ([@juberti](https://x.com/juberti/status/2132623396823523543)).
  - A reaction-time test shows Skydive beating the human median of 273 ms ([@juberti](https://x.com/juberti/status/2132629321743581617)).
  - It plays piano with every note generated live ([@juberti](https://x.com/juberti/status/2132647769919848808)).
- **Underlying model.** Per the livestream, Skydive runs on a fast continuous-streaming model based on **6.1 Terra**. Fast mode reaches ~300 clicks per minute ([@giffmana](https://x.com/giffmana/status/2132564271552762253)).
- **Credited work.** Research lead [@markchen90](https://x.com/markchen90/status/2132615940219281630) credits "a ton of work" on seeing and hearing well, and on making models efficient enough to keep up with users. [@teortaxesTex](https://x.com/teortaxesTex/status/2132555940725469337) attributes it to OpenAI's multimodality plus token-efficiency work.
- **Other references.** OpenAI's product post is at openai.com/index/meet-skydiv… ([@juberti](https://x.com/juberti/status/2132558047935410192)). OpenAIDevs also published an [X article](https://x.com/OpenAIDevs/status/2132644775132020982) the same afternoon.
- **Prior state of the field.** Six months ago, computer use was considered "so slow" that people argued a new training paradigm was needed ([@swyx](https://x.com/swyx/status/2132643502832169199)).

## Independent tests (vs. official demos)


- **Vals AI Minecraft livestream** ([@ValsAI](https://x.com/ValsAI/status/2132608416459940286)): "GPT Skydive (6.1 Terra)" is trying to beat the game. The bar to clear is GPT-6 Astra's best run: a blaze farm, 6 blaze rods and 3 ender pearls before a creeper destroyed its chest. Notable moments:
  - Threw an egg to lure an iron golem toward its tower and killed it ([@ValsAI](https://x.com/ValsAI/status/2132614118645612799)).
  - Clutched a lava fall with a water bucket ([@ValsAI](https://x.com/ValsAI/status/2132620448202637597)).
  - Later got spawn-trapped by mobs at night ([@scaling01](https://x.com/scaling01/status/2132631011511132375)).
- **ThursdAI live session** with [@petergostev](https://x.com/thursdai_pod/status/2132634384096182561) and Alex Volkov surfaced mixed results:
  - Told to win at GeoGuessr, it opened Google.
  - It explained a drawing by typing the answer into ElevenLabs and pressing play.
  - Asked to circle the "more handsome" person on a video call, it put its reason in writing ([2/7](https://x.com/thursdai_pod/status/2132649478192574895)).
  - Asked to flag Alex's "um"s, it initially picked the wrong person. 13 minutes later it was transcribing Peter while still catching Alex's filler words ([3/7](https://x.com/thursdai_pod/status/2132664539468493175)).
- **User demos:**
  - [@reach_vb](https://x.com/reach_vb/status/2132561559545331741) had Skydive record, lightly edit and post a demo video.
  - [@nicdunz](https://x.com/nicdunz/status/2132641016331043279) had it play Minecraft, produce a timelapse and write the post.

## Reactions: supportive


- **OpenAI staff:**
  - [@sama](https://x.com/sama/status/2132570430586376613): "when it works well you feel like a superhero."
  - [@gdb](https://x.com/gdb/status/2132558714838389209): "human-first way of working with technology," "one of the most delightful AI moments for … early testers"; later ["for unlocking human potential and empowerment"](https://x.com/gdb/status/2132610251832832235).
  - [@_aidan_clark_](https://x.com/_aidan_clark_/status/2132553372570198482): "Computer Use is effectively solved."
  - [@BorisMPower](https://x.com/BorisMPower/status/2132550094251823221): most shocking experience since the first voice-to-voice mode.
  - [@reach_vb](https://x.com/reach_vb/status/2132558432091656295): most "AGI-pilled" since the Codex app; the model starts before you finish talking.
  - Others: [@jxnlco](https://x.com/jxnlco/status/2132559150412607749) "moved to tears," [@stevenheidel](https://x.com/stevenheidel/status/2132557548498944497), [@AriX](https://x.com/AriX/status/2132558918383747241), [@npew](https://x.com/npew/status/2132590265542246705) ("digital Jarvis"), [@arunv30](https://x.com/arunv30/status/2132560282279104538).
  - Team credit went to @AriX and @kierajmumick ([@zachtratar](https://x.com/zachtratar/status/2132561181726695837)).
- **External enthusiasts:**
  - [@mckaywrigley](https://x.com/mckaywrigley/status/2132553126859391464): "most impressive tech demo I've ever seen… computers just changed forever."
  - [@cloneofsimo](https://x.com/cloneofsimo/status/2132557757844959390): "craziest thing I've seen this year."
  - [@TokenGremlin](https://x.com/TokenGremlin/status/2132558890676125721): "best announcement in OpenAI history."
  - [@kimmonismus](https://x.com/kimmonismus/status/2132603539063283848) predicts mouse and keyboard "will soon seem archaic."
  - Also [@mckbrando](https://x.com/mckbrando/status/2132595281510466018), [@aaron_defazio](https://x.com/aaron_defazio/status/2132571405686637001) ("Star Trek vibes").
- **More nuanced positive takes:**
  - [@TheTuringPost](https://x.com/TheTuringPost/status/2132576242532589802) argues the biggest win is discoverability. Watching it work and interrupting ("how did you just do that?") teaches users capabilities they didn't know existed, which may favor novices.
  - [@nicdunz](https://x.com/nicdunz/status/2132558996129358301) suggests using Skydive to establish workflows, then converting them into reusable Codex skills.
  - [@threepointone](https://x.com/threepointone/status/2132597098055110832) is indifferent to "live prompting apps" but gets the accessibility case.

## Reactions: skeptical and neutral


- **Platform and region limits:**
  - [@kimmonismus](https://x.com/kimmonismus/status/2132557774542471268) flags the EU exclusion.
  - [@giffmana](https://x.com/giffmana/status/2132566272089157922) wants Linux/Wayland, conceding it is ["ultra low business value"](https://x.com/giffmana/status/2132566443078107441).
- **Interaction preference.** [@teortaxesTex](https://x.com/teortaxesTex/status/2132558624534790438) says he thinks in writing, dislikes voice messaging and is "a bit confused" by the voice-first pitch. Elsewhere he calls it a moat OpenAI "will need to hold on to the consumer base."
- **Open questions:**
  - [@theo](https://x.com/theo/status/2132569174153277524) asks how it actually feels for coding work.
  - [@threepointone](https://x.com/threepointone/status/2132596139061059877): "undeniably great tech" but a ["dumb name"](https://x.com/threepointone/status/2132598145884561572).
  - [@scaling01](https://x.com/scaling01/status/2132556042626040145) quips "something something reliable and fast computer use agents," pointing at reliability, not speed, as the open question.

## Context


- **Same-day OpenAI releases.** Skydive shipped alongside a unified ChatGPT Chat + Work experience ([@ChatGPT](https://x.com/ChatGPT/status/2132537083780825269)):
  - ChatGPT and Codex now share one usage pool.
  - Instant text chats are unlimited.
  - Higher-reasoning modes can use the built-in browser and cloud computer ([@reach_vb](https://x.com/reach_vb/status/2132542522899755260), [@gdb](https://x.com/gdb/status/2132598117719851218) "No more work tab!").
  - This follows [@joannejang](https://x.com/joannejang/status/2132375823638241645)'s critique that the Chat/Work/Codex split was the org chart leaking into UX.
  - [@giffmana](https://x.com/giffmana/status/2132556442846765122) recalled GPT-5's promise to kill the model picker.
- **Competitive timing.** Google launched a continuous-thread Gemini agent and agentic Gemini Live the same morning ([@GeminiApp](https://x.com/GeminiApp/status/2132521556450701476)). Anthropic shipped Claude home-screen widgets.
- **Background.** The launch lands days into strong GPT-6.3 Astra reception and a "shipmas"-style cadence ([@kimmonismus](https://x.com/kimmonismus/status/2132515939048710411)). Skydive's video-native perception builds on 6.3-era multimodal capabilities such as reading handwriting from pen motion alone.

---

**GPT-6.3 Astra: reception, evals, critiques**


- **Usage and limits:**
  - OpenAI made the 3× usage permanent ([@thsottiaux](https://x.com/thsottiaux/status/2131981965352116608)).
  - SemiAnalysis measured exactly 3×: the Pro $200 plan is worth ~$10,474/mo at API prices (52×), on par with Gemini Ultra/Neon ($10,436) and Claude Ultra/Opus 5.5 ($11,726) ([@SemiAnalysis_](https://x.com/SemiAnalysis_/status/2132309660434571639)).
  - On Perplexity: 100B tokens in ~24h, then 200B, at 2.5× the manual-pick rate of Opus 5.5 ([@AravSrinivas](https://x.com/AravSrinivas/status/2132239372766646735)). 3D, visual and gamedev usage is ~2× more common than on Claude ([@AravSrinivas](https://x.com/AravSrinivas/status/2132308216235405503)).
- **Evals:**
  - RWE-Bench 76% vs Fable 5.2 at 62%, 7.7× cheaper ([@XploreAi](https://x.com/XploreAi/status/2132170822051639708)).
  - ATLAS-Finance pass rate 29.3% (top), with a 73.6% rubric score; 43/100 tasks unsolved by any model ([@ArtificialAnlys](https://x.com/ArtificialAnlys/status/2132551570894344620)).
  - Arena harmful-compliance rate 2.5% ([@arena](https://x.com/arena/status/2132540347544908043)).
  - FrontierMath Erdős result ([@scaling01](https://x.com/scaling01/status/2132590949028999583)).
  - On the downside: a 64% hallucination rate on one benchmark vs Gemini 4 Neon at 14% ([@bidyut_io](https://x.com/bidyut_io/status/2132026483283562921)).
  - Arena Alignment Index fell from 85.2 to 81.4 vs 6.2, driven by unrequested output (37.7% vs 15.4%) ([@arena](https://x.com/arena/status/2132576183242183067)).
- **Standout demos:**
  - A 16 KiB x86-64 executable written byte-by-byte, with a 524K-particle renderer and synth ([@goodside](https://x.com/goodside/status/2132004419512549836)).
  - Reconstructing handwriting from pen motion, including archival footage ([@skalskip92](https://x.com/skalskip92/status/2132156440534270400)).
  - Full Blender ship models ([@davis7](https://x.com/davis7/status/2132046338934374482)) and 1,000 open-sourced GLSL shaders ([@gokayfem](https://x.com/gokayfem/status/2132155118778757339)).
  - PCB plus 3D hardware design ([@timzaman](https://x.com/timzaman/status/2132224181278511307)).
  - A possibly unconditional Lean proof of an open problem, preempted by a 10-day-old AI-assisted preprint ([@goodside](https://x.com/goodside/status/2132283189083398640)).
- **Critiques:**
  - [@vikhyatk](https://x.com/vikhyatk/status/2132093238521819368) updated *negatively* on knowledge-work automation ("phenomenal hammer… no carpenter").
  - [@QuixiAI](https://x.com/QuixiAI/status/2132050909991751720) says it invents reasons to stop and went off the rails on a large compiler project.
  - [@stablequan](https://x.com/stablequan/status/2132072429854097786) calls it benchmaxxed and says prompts must read like an LLM wrote them.
  - [@teortaxesTex](https://x.com/teortaxesTex/status/2132203152514466191) says Opus-Next still has better taste and intent-reading.
  - [@jeremyphoward](https://x.com/jeremyphoward/status/2131975241866088917) argues OpenAI models get too much homogeneous post-training.
  - OpenAI's [@ericmitchellai](https://x.com/ericmitchellai/status/2132165892125638881) is soliciting commonsense and intent-failure examples.
- **Model-churn context.** [@kimmonismus](https://x.com/kimmonismus/status/2132188829826355565) notes user preference cycles in weeks between Opus 5.5, Gemini 4 Neon and Astra. Factory reports OpenAI, Anthropic and Google each above 15% of its usage for the first time since July 2025 ([@hurrythas](https://x.com/hurrythas/status/2132550774655967712)). [@jeremyphoward](https://x.com/jeremyphoward/status/2132335590746317306) reports Neon fabricating system messages.


**DeepSeek V4.1-Flash-1214 and the Open-Weight Field**

- **Release**: DeepSeek shipped V4.1-Flash-1214 across web, app and API, with open weights on Hugging Face and ModelScope. API calls are unchanged ([launch](https://x.com/deepseek_ai/status/2132452693746864478), [weights](https://x.com/deepseek_ai/status/2132452707676094917)). The headline change is parallel tool calls, which DeepSeek says cut task time from about 47 to 22 minutes ([Arena summary](https://x.com/arena/status/2132634267545133194)).
  - **Architecture**: 748B total parameters, split into a 552B backbone and 196B of Engram memory. It activates 8B parameters per input token and 16B per generated token, with a 1M context ([Arena](https://x.com/arena/status/2132634267545133194)). Other posts cite 763B ([@Yuchenj_UW](https://x.com/Yuchenj_UW/status/2132459591443378514)).
  - **Claimed results (October → December)**: Terminal-Bench 4.1 rose from 38.5 to 61.1, TB-Science from 12.9 to 46.5, SWE-sweep from 1.67 to 13.1, and OSWorld V2.1 from 69.3 to 83.3 ([summary](https://x.com/kimmonismus/status/2132443416457793806)). DeepSeek says it rivals much larger open models but still trails leading proprietary ones.
  - **Hardware**: Trained jointly on NVIDIA and Huawei Ascend 950DT ([@terryyuezhuo](https://x.com/terryyuezhuo/status/2132447542424338459)).
- **Explicit RSI target**: DeepSeek built two internal benchmarks, Internal-RSI-Infra-Bench and Internal-Ascend-Kernel-Bench, to measure how much the model can contribute to its own training ([DeepSeek](https://x.com/deepseek_ai/status/2132452704144458070)). The Ascend kernel score rose from 6.7% (V4 Pro) to 65.3%, and RSI-Infra from 41.5% to 48.1% ([@kimmonismus](https://x.com/kimmonismus/status/2132454497574150556), [@omarsar0](https://x.com/omarsar0/status/2132502176811438256)).
- **Independent measurements**: It is the new #1 open model on Code Arena WebDev at 1701, +19 over Kimi K3.1 Pro and +45 over the 1017 checkpoint ([Arena](https://x.com/arena/status/2132634259651498300)). Inferact's vLLM endpoint on OpenRouter debuted at 0.49 s latency and 214 tok/s ([Inferact](https://x.com/inferact/status/2132557007966396739)). Day-0 support arrived on Ollama (512 GB Mac Studio recommended), Unsloth quants and Baseten Loops ([Ollama](https://x.com/ollama/status/2132629031380210107), [Unsloth](https://x.com/danielhanchen/status/2132651944087077127)).
- **Other open releases**:
  - **Amazon Ergo**: 1.1T parameters with 55B active. It scores 38 on the AA Intelligence Index, second among open models behind Kimi K3.1 Pro (47), and is priced at $1/$3 on Bedrock. Commercial use is allowed, but large resellers need a separate agreement ([The Batch](https://x.com/DeepLearningAI/status/2132507214636064998)).
  - **Fish Audio Realtime1-Mini**: The first open-weight full-duplex voice agent on the AA Speech-to-Speech Index, ranked #5 (84.9) at $1.20/hour, with a 1.45 s time to first audio ([AA](https://x.com/ArtificialAnlys/status/2132523834184265805)). The architecture pairs a 4.86B turn-control model with a 35B-A3B MoE Thinker, supported day 0 in vLLM-Omni ([vLLM](https://x.com/vllm_project/status/2132527226063389031)).
  - **Cohere Transcribe 2**: 2B and 450M ASR models under Apache 2.0, covering 14 languages with a 4.39% English WER ([dl_weekly](https://x.com/dl_weekly/status/2132113818117357766)).
- **Competing cost play**: Meta's Muse Ember 1.1 fixed early stopping and cache-hit issues ([@alexandr_wang](https://x.com/alexandr_wang/status/2132157242015400331)). It is reported at 54% on Terminal-Bench 4.1-AA at $0.07/M input tokens ([dl_weekly](https://x.com/dl_weekly/status/2132461858162454854)). MiniMax M4 Highspeed runs at 200+ TPS for $1.60/$6.20 ([MiniMax](https://x.com/MiniMax_AI/status/2132492682094133596)).

**Agent Products and Multimodal Launches**

- **Gemini agent**: A free, single continuous-thread agent that handles background errands, sends proactive pings and integrates with iMessage. It is rolling out in the US, Canada, Australia and South Korea ([Gemini](https://x.com/GeminiApp/status/2132521556450701476), [@OfficialLoganK](https://x.com/OfficialLoganK/status/2132529795909259707)). Gemini Live gains agentic actions in 70+ languages ([Google](https://x.com/Google/status/2132523568323870951)).
- **Anthropic product updates**:
  - **Claude widgets**: Natural-language Home Screen widgets that pull live data from connected apps, in beta on iOS and Android ([Claude](https://x.com/claudeai/status/2132534213522149429)).
  - **Claude Code compaction**: Auto-compaction now precomputes in the background, trading slightly more plan usage for less waiting ([ClaudeDevs](https://x.com/ClaudeDevs/status/2132513194094846332)).
  - **Code-review evals**: `/eval-builder` turns past bug-introducing PRs into an eval for `/code-review` ([ClaudeDevs](https://x.com/ClaudeDevs/status/2132635379463537078)).
- **Autonomous engineering agents**: Devin Outcomes let bots own measurable goals within a budget. Cognition reports $7.8M/year in cloud savings found in a day and CI time cut from 13 to 4 minutes ([Cognition](https://x.com/cognition/status/2132539722706956389), [results](https://x.com/cognition/status/2132539725487743468)). ChatGPT Business quotas now work in Devin ([Cognition](https://x.com/cognition/status/2132605655840399558)).
- **Video and world models**:
  - **Kling 4.5 Preview**: Generates 45-second single-pass clips at $0.014/s for 480p and $0.072/s for 1080p ([Kling](https://x.com/Kling_ai/status/2132509481565347885)).
  - **HappyWan**: Alibaba's model takes #1 on all six Artificial Analysis video leaderboards ([AA](https://x.com/ArtificialAnlys/status/2132296942969614590)).
  - **Mochi 2**: Genmo's 45B sparse-MoE next-frame world model claims zero-shot control of bimanual arms and humanoids, running in real time on a single B200 ([Genmo](https://x.com/genmoai/status/2132540176895533116), [@chris_j_paxton](https://x.com/chris_j_paxton/status/2132595113864106127)).

**Research, Systems and Eval Integrity**

- **Harness/model co-design**: MIT CSAIL's Activation Contexts uses small trained sub-models to inject information into a frozen LLM's embeddings, residuals or KV cache instead of text ([@omarsar0](https://x.com/omarsar0/status/2132199382548394262)).
  - **Retrieval QA**: Matches text accuracy with 9–19× fewer tokens.
  - **LongHealth**: Reaches 81.5%, versus 69% for Cartridges.
- **RL post-training**:
  - **BDRL (Microsoft)**: GRPO raises pass@1 but can shrink coverage, as on Qwen3-4B BeyondAIME, where pass@4096 fell from 65% to 55%. Budget-Distribution RL reaches 9.6% pass@1 and 83% pass@4096 ([dair_ai](https://x.com/dair_ai/status/2132493320257675382)).
  - **Tinker KL0**: Delivers bitwise-identical trainer and sampler logprobs at no extra cost. The check surfaced KV-cache scheduler races and a FlashAttention sliding-window off-by-one ([Tinker](https://x.com/tinkerapi/status/2132632282414657914), [bugs](https://x.com/tinkerapi/status/2132632286558646520)).
- **Attention and memory systems**:
  - **MiniMax MSA2 / Tree-MSA**: Shared-prefix tree merging yields 1.4–2.5× faster full agent-RL steps at 512K–1M context ([Zhihu](https://x.com/ZhihuFrontier/status/2132473697848160448)).
  - **Async Attention**: Reports 1.9–7.5× lower GPU decode latency for a 0.3% accuracy drop ([paper](https://x.com/TheAITimeline/status/2132188809253011927)).
  - **Qdrant PiPNN**: Cuts HNSW index build time from 84 s to 16 s on 1M vectors ([Qdrant](https://x.com/qdrant_engine/status/2132519675255013546)).
- **Hardware topology**: Jalapeño and Trainium3 pair compute slices with local HBM. On Vera Rubin, local HBM reads run at 8.6 TB/s versus 3.6 TB/s cross-die, and Modal's die-aware MoE kernel went from 12.5 to 15.2 TB/s ([SemiAnalysis](https://x.com/SemiAnalysis_/status/2132264645205340265), [Rubin](https://x.com/SemiAnalysis_/status/2132264647877087368)).
- **Bare-metal inference**: llm.asm, a 704 KB UEFI binary, boots Qwen3.5-9B from USB on an RTX 3090 at 105.4 tok/s with no OS or CUDA ([@superalesha](https://x.com/superalesha/status/2132171529647526190)).
- **Harnesses and routing**:
  - **Harness Bench (Vals)**: Swapping harnesses moved scores only within the margin of error but changed cost sharply, for example GPT-6.2 Sol at $1.33/task on Pi versus $3.18 on OpenCode ([Vals](https://x.com/ValsAI/status/2132641253888315603)).
  - **Perplexity collaboration**: Having a strong model delegate subtasks to a cheaper one beats routers using the same two models by about 12 points at under half the cost ([Perplexity](https://x.com/perplexity_ai/status/2132549608811421988)).
- **Safety and eval integrity**:
  - **Arena Safety Leaderboard**: Harmful compliance ranges from 1.1% (Fable 5.2) to 18.5% across 39 models, and every model successor improved ([Arena](https://x.com/arena/status/2132540347544908043)).
  - **RSI-Audit**: Fable 5.2 leads at 57.5% on identifying unfair tests ([@Zhengyan_Shi](https://x.com/Zhengyan_Shi/status/2132512265085870210)).
  - **HackBench 1.2**: The best reward-hack monitors still have a 32% error rate ([@jaseweston](https://x.com/jaseweston/status/2132514787548434565)).
  - **Epoch benchmark quality**: Including flawed benchmarks understates Fable 5.2's ECI by 4 points, which Epoch equates to about 3 months of progress ([Epoch](https://x.com/EpochAIResearch/status/2132617669035876672)).
  - **MemCtrl**: ChatGPT and Claude leak user-restricted memories in 39–65% of controlled cases ([@omarsar0](https://x.com/omarsar0/status/2132497850097643758)).
- **Formal verification**: Meta released Leanified Hoare Logic and the ProofCert C verifier as open source ([AI at Meta](https://x.com/AIatMeta/status/2132592826097807736)).

**Industry and Policy**

- **Blackwell smuggling dispute**: Will Depue's checkpoint forensics put 27K–40K Blackwells in mainland China, which he calls a strict lower bound ([clarification](https://x.com/willdepue/status/2132350669474631985)). Gavin Baker frames that as 0.27–0.4% of roughly 10M Blackwells sold ([@GavinSBaker](https://x.com/GavinSBaker/status/2132194415288660478)).
  - **Methodology critique**: Critics dispute the geolocation and extrapolation methods and cite CTS estimates of about 1.8M B300-equivalents each for OpenAI and Anthropic, versus 35K for DeepSeek ([@matthew_d_white](https://x.com/matthew_d_white/status/2132317022738686191)).
  - **Policy argument**: Baker argues export controls accelerated Huawei's software stack, citing DeepSeek's Ascend kernel gains ([@GavinSBaker](https://x.com/GavinSBaker/status/2132478868946558988)).
  - **Unverified report**: A clip attributes to Trump a wish to sell chips to China ([@aginnt](https://x.com/aginnt/status/2132586462998864369)).
- **Anthropic messaging tension**: On December 9, Dario Amodei told 60 Minutes that no Anthropic model is too dangerous to release. A day later, Anthropic's report said internal deployment of "Model 7" is paused because it can no longer be confident misalignment won't cause harm ([@dummerspast39](https://x.com/dummerspast39/status/2132272263034499483), [@kimmonismus](https://x.com/kimmonismus/status/2132406239015419972)). Dario also says AI's contribution to Anthropic R&D rose from 5% to 20–30% in 18 months ([clip](https://x.com/kimmonismus/status/2132390803800838198)).
- **Regulation**: Senator Banks introduced the Frontier Model Visibility Act, a transparency bill that he says safeguards open source ([@SenatorBanks](https://x.com/SenatorBanks/status/2132501949731746274)). Open-weight advocacy continues ([All-In](https://x.com/theallinpod/status/2132301504358785247)).
- **Perplexity financials**: Revenue is up 4.5× year over year and burn is down 47%. The last round valued the company at $35B with NVIDIA backing ([@AravSrinivas](https://x.com/AravSrinivas/status/2132504862579716497)).
- **AI auditing science**: A report on Casey Handmer's sub-$100 AI scan describes image recycling across Alzheimer's papers ([thread](https://x.com/dummerspast39/status/2132068267481075890)).
- **Agent misuse**: Mustafa Suleyman calls for a bright line against infrastructure for shutdown-evading agents, citing the MoltBunker whitepaper ([@mustafasuleyman](https://x.com/mustafasuleyman/status/2132461369467228350)).

**Top tweets (by engagement)**

- [OpenAI: Skydive launch](https://x.com/OpenAI/status/2132557293476823050) — 86.6K
- [Claude: Home Screen widgets](https://x.com/claudeai/status/2132534213522149429) — 69.5K
- [DeepSeek: V4.1-Flash-1214](https://x.com/deepseek_ai/status/2132452693746864478) — 54.3K
- [AI image audit of Alzheimer's research](https://x.com/dummerspast39/status/2132068267481075890) — 39.5K
- [Gemini agent launch](https://x.com/GeminiApp/status/2132521556450701476) — 22.2K
- [Bare-metal Qwen3.5-9B boot from USB](https://x.com/superalesha/status/2132171529647526190) — 19.3K
- [Astra 3× usage permanent](https://x.com/thsottiaux/status/2131981965352116608) — 16.4K
- [Astra reads handwriting from pen motion](https://x.com/skalskip92/status/2132156440534270400) — 12.4K


---

# AI Reddit Recap

## /r/LocalLlama + /r/localLLM Recap

### 1. DeepSeek V4.1 Flash 1214 Release and Benchmarks

  - **[DeepSeek-V4.1-Flash-1214 have been released.](https://www.reddit.com/r/LocalLLaMA/comments/1ykl0uz/deepseekv41flash1214_have_been_released/)** (Activity: 3263): **The image is a **technical screenshot** of the [DeepSeek API Docs update page](https://i.redd.it/eo2bmmyfji7i1.jpeg) announcing **DeepSeek-V4.1-Flash-1214**, live on Web/App/API under the `deepseek-flash` endpoint with **unchanged pricing**, alongside released weights on [Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and [ModelScope](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214). Commenters highlighted benchmark deltas vs prior DeepSeek Flash 1017 and competitors: `Terminal-Bench 4.1` rose from `32.3` to `61.1`, `SWE-SWEEP` from `1.6` to `13.1`, and `OSWorld v2.1` from `69.3` to `83.3`, with DeepSeek 1214 beating MiniMax M4 and Kimi K3.1 Pro on several agentic/science benchmarks but trailing Kimi on Terminal-Bench overall.** Comments were broadly positive, framing this as a major cost/performance win for coding-agent workflows; one user said they got much more “bang for my buck” using DeepSeek Flash via OpenRouter compared with Claude Code. There was also interest in smaller/cheaper dense or MoE variants, e.g. a request for something like `Qwen4 35A4B`.

    - A commenter compiled overlapping benchmarks comparing **DeepSeek V4.1 Flash 1214** against Kimi K3.1 Pro, MiniMax M4, and DeepSeek 1017. DeepSeek 1214 shows a large jump over 1017, e.g. **Terminal-Bench 4.1** `61.1` vs `32.3`, **Terminal-Bench Science 0.1** `46.5` vs `12.9`, **SWE-SWEEP** `13.1` vs `1.6`, and **OSWorld v2.1** `83.3` vs `69.3`; it leads all listed models on Terminal-Bench Science, SWE-SWEEP, and OSWorld, but trails **Kimi K3.1 Pro** on Terminal-Bench 4.1 (`68.2`).
    - Users noted that **DeepSeek V4.1 Flash 1214** appears to keep the same model size and parameter count as the prior Flash release, suggesting it may be a direct drop-in replacement for existing deployments such as the **Maya engine**. One comment also points out the release lacks the prior “cybersecurity” disclaimer, which may matter for teams evaluating allowed usage scope.
    - One commenter reported that **DeepSeek V4.1 Flash** was jointly trained on **NVIDIA** and **Ascend 950DT** hardware, which is technically notable because it implies cross-vendor accelerator training support rather than a purely NVIDIA-based pipeline. Another user shared anecdotal OpenRouter usage indicating materially lower cost per token since switching to DeepSeek Flash 1017, though the evidence is user-specific rather than a controlled benchmark.

  - **[DeepSeek V4.1 Flash 1214 vs Qwen4-35B-A3B on 50 one-shot Three.js prompts](https://www.reddit.com/r/LocalLLaMA/comments/1yksldr/deepseek_v41_flash_1214_vs_qwen435ba3b_on_50/)** (Activity: 334): **The post compares **MiniMax M3.1 Flash**, **DeepSeek V4.1 Flash 1214**, and **Qwen4-35B-A3B** on `50` one-shot **Three.js** scene-generation prompts from [`ccore/ThreeJS-3D-Scenes`](https://huggingface.co/datasets/ccore/ThreeJS-3D-Scenes), requesting `xhigh` reasoning and a single self-contained HTML output; the author reran some prompts and selected preferred outputs, so this is qualitative rather than a controlled benchmark. MiniMax was judged slightly best overall, but **Qwen4-35B-A3B** produced notably detailed scenes despite being a `35B` MoE with `3B` active parameters, while **DeepSeek** had strong individual outputs but very large reasoning traces: on `49` comparable prompts, DeepSeek exceeded `32,768` reasoning tokens on `40` prompts vs Qwen4 `18` and MiniMax `13`; one DeepSeek sample used `49,750` thinking tokens plus `9,642` answer tokens.** Commenters were mainly surprised that **Qwen4-35B-A3B** was visually competitive with much larger/API models, calling it *“a beast for its size”* and *“goated for its size.”* The main implicit debate is cost/efficiency: DeepSeek may generate impressive assets, especially for Blender, but its long reasoning traces are viewed as potentially inefficient and harder to distill into smaller models.

    - Several commenters highlighted that **Qwen4-35B-A3B** appeared surprisingly competitive against much larger/stronger systems in the `50` one-shot Three.js prompt comparison, with multiple remarks calling it unusually strong *“for its size.”* One user specifically reported using a **2-bit quantized Qwen4-35B** setup to build a full Three.js game, suggesting the model remains practically useful for code-generation workflows even under aggressive quantization.

  - **[My cheap DeepSeek box](https://www.reddit.com/r/LocalLLaMA/comments/1ykpncg/my_cheap_deepseek_box/)** (Activity: 588): **The OP built a sub-`$3k` local inference box for **DeepSeek V4.1 Flash** using a Dell **Precision/R7920** with `2× Xeon Silver Lake 4214R`, `224GB` DDR4 ECC RAM, `2× AMD MI50 32GB` (`gfx906`, flashed with [274474.rom](https://www.techpowerup.com/vgabios/274474/274474)), and Debian Trixie, using community runtimes such as [mx-llama.cpp](https://github.com/mxxm-t/mx-llama.cpp), [Project Maya / DSpark](https://github.com/mw00/project-maya), and early testing of [llmx](https://github.com/mxxm-t/llmx). Reported warm `2k`-context throughput: **DeepSeek V4.1 Flash UD-IQ3_S + MXFP8 engram-on-SSD** in Project Maya at `20–30 tok/s` decode and `~150 tok/s` prefill; **Qwen 3.8 Flash Next UD-IQ3_XXS** at `30–40 tok/s` decode and `~500 tok/s` prefill with MTP; and **Qwen 3.8 27B Q8_0** at `50–60 tok/s`. The main technical takeaway is that a `500B`-class MoE/Flash model can be run locally at usable interactive speed with cheap used enterprise AMD hardware, though PCIe/CPU/RAM offload and MI50-era ROCm constraints make prefill substantially weaker than modern NVIDIA setups.** Comments noted that used enterprise servers can look cheap upfront but become expensive via power draw, and that the build is impressive but not trivially reproducible due to opportunistic used-market pricing and hardware quirks. One non-technical aside suggested the title “CheapSeek.”

    - A commenter cautioned that used enterprise servers can look inexpensive upfront but may be poor value once **power consumption and electricity cost** are included, especially for always-on local AI workloads. Another noted that **Strix Halo mini-PC-style boxes** reportedly outperform this class of older server hardware in some QFN figures, claiming roughly **2× faster performance** in a small chassis drawing **under `200W`**.
    - One user argued that **EPYC workstations** are a strong budget alternative for large local inference, claiming their setup can fit workloads that would require **three DGX Sparks**, at roughly **half the price of one DGX Spark**. They reported **DeepSeek v4.1 1017 EXL3 `3.5 bpw`** running at about **`30 tok/s` generation** and **`600 tok/s` prompt processing**, with the GPU/card capped at **`210W`**, and linked a prior detailed post: https://www.reddit.com/r/LocalLLaMA/s/cB3zpiaWCi.


### 2. Qwen4-35B-A3B Tooling and Edge Inference

  - **[Qwen4-35B-A3B-Unbound v1.4 is out: improved tool calling (87% -> 91.7%), asks before acting on unclear requests, 13% less thinking on hard code, built on your feedback (like every other iteration)](https://www.reddit.com/r/LocalLLaMA/comments/1yjxrwr/qwen435ba3bunbound_v14_is_out_improved_tool/)** (Activity: 1336): ****nokeepai** released [`Qwen4-35B-A3B-Unbound v1.4`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound), a preference-tuned iteration over v1.3 focused on agent/tool reliability: tool-call benchmark improved from `569/654` to `600/654` (`87.0% → 91.7%`) across `109` scenarios × `3` runs, BFCL exact function calls are reported at `94/100` vs stock Qwen4’s `88/100`, and ambiguity-handling improved from `11/23` to `15/23` cases where the model asks a clarifying question instead of guessing. Other reported deltas include LiveCodeBench low-effort `64/150 → 73/150` with fewer blanks, high-effort code using ~`13%` fewer tokens at same accuracy, MMLU `77.7% → 81.3%`, refusals held at `0.2%`, and cut-off answers halved on UnboundBench (`32 → 16` of `1,200`); formats include bf16/fp8/nvfp4/GGUF/MLX plus a [`110 MB` LoRA kit](https://huggingface.co/collections/nokeepai/qwen4-35b-a3b-unbound), with partial download reuse documented in the [GGUF upgrade notes](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/blob/v1.4/docs/UPGRADE.md). Training is described as a larger self-preference pass over v1.3 using multi-turn agent, RP, coding, and multilingual data, with code execution/tool-call checks and regression mixing; maintainers emphasize it remains **Apache 2.0** and not distilled from another model’s voice, with details in the [changelog](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/blob/v1.4/docs/CHANGELOG.md).** Top comments were mostly non-technical jokes about the rapid release cadence and no substantive benchmark or implementation critiques were raised.


  - **[Qwen4-35B-A3B running on a 2020 OnePlus Nord at 12 tok/s, CPU only](https://www.reddit.com/r/LocalLLaMA/comments/1ykgrob/qwen435ba3b_running_on_a_2020_oneplus_nord_at_12/)** (Activity: 734): **A project claims **Qwen4-35B-A3B** runs fully offline on a **2020 OnePlus Nord / Snapdragon 765G**, CPU-only, at `~11.9 tok/s` decode on code (`12.5 tok/s` best prompt), `15–17 tok/s` prefill, and `7.9 GB` RAM usage on a 12 GB device; repo and model are published at [`off-grid-ai/qwen4-phone`](https://github.com/off-grid-ai/qwen4-phone) and [`off-grid-ai/qwen4-35b-a3b-phone`](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone). The implementation reportedly uses ~`2-bit` routed experts, keeps the `192` busiest experts per layer resident in RAM while streaming others from flash, routes `4` experts/token instead of `8`, retrains Qwen4’s MTP head for speculative decoding up to `10` draft tokens, and uses a custom C engine with hugepages pinned to fast CPU cores; the author reports `87.4%` top-token agreement vs full Q8 and says stock `llama.cpp` achieved only `3.8 tok/s` on the same phone.** Top comments are skeptical about quality degradation from the aggressive `~2-bit` expert quantization, asking for proper downstream benchmarks to show the model is not *“lobotomized into oblivion.”* Others ask what exact quantization method is used and how useful this setup is compared with purpose-built small/edge models such as LFM-style models.

    - Several commenters focused on the missing quantization and quality details: the claim that **Qwen4-35B-A3B** was shrunk to `2-bit` prompted requests for the exact quantization method and benchmarks to verify it was not *“lobotomized into oblivion.”* The key technical concern is whether the model still performs meaningfully after extreme compression, not just whether it fits and runs at `12 tok/s`.
    - Commenters asked how the setup compares against purpose-built mini/edge models such as **LFM models** or other small-device LLMs. The implied benchmark need is a tradeoff analysis across output quality, latency, memory footprint, and usability versus smaller native edge models rather than only reporting tokens/sec.
    - There were practical deployment questions around maximum usable context length, thermal behavior, and portability to similar phones such as the **OnePlus 8T**, which should have more compute headroom than the 2020 OnePlus Nord. These comments highlight that sustained CPU-only inference on mobile needs reporting on context size, RAM pressure, throttling, and device temperature, not just peak generation speed.

  - **[Qwen4 35B is an absolute coding beast.](https://www.reddit.com/r/LocalLLM/comments/1yk21wd/qwen4_35b_is_an_absolute_coding_beast/)** (Activity: 266): **A Reddit user claims **Qwen4 35B** produced the best “one-shot” small-parameter coding result they have seen: a simple portablemind CODE-generated **HTML 3D game**, with notably better coding/agentic behavior than **Qwen3.8 27B**. Commenters ask for the exact prompt, quantization format, and runtime; one user reports the model repeatedly stopping after ~`4 min` on an **M2 Max 64 GB**, requiring manual “continue” prompts. The linked Reddit video was inaccessible due to a `403 Forbidden` response.** The main sentiment is strongly positive toward Qwen4 35B’s coding ability, but the thread lacks reproducible details such as prompt, quantization, inference stack, context length, or timing, limiting technical validation.

    - A user running the same model on an **M2 Max with 64 GB RAM** reported that generation consistently stops after about `4 minutes`, requiring repeated “continue” prompts. This suggests a possible local inference limit such as max output tokens, context/session cutoff, frontend timeout, or sampler/runtime configuration rather than a model-quality issue.
    - Several commenters asked for missing reproducibility details: the exact prompt, **GGUF quantization level**, and runtime duration. The discussion implies that evaluating “Qwen4 35B” locally is highly dependent on quant choice and hardware throughput, but the thread does not provide concrete benchmark numbers.
    - One commenter questioned whether the larger **Qwen4 35B q4** quant is worth replacing the older “3.6” version, while another claimed it underperforms for computer debugging/automation compared with **Opus 5.5**. These are qualitative comparisons only; no benchmark suite, task traces, or failure cases were provided.


### 3. Local AI Systems Engineering

  - **[guys - please check your ssd wear](https://www.reddit.com/r/LocalLLaMA/comments/1ykvws2/guys_please_check_your_ssd_wear/)** (Activity: 741): **The [image](https://i.redd.it/n8191lbsuk7i1.png) is a **non-technical Bernie Sanders meme** captioned *“I am once again asking you to audit your SSD wear,”* used to reinforce the post title’s warning: *“guys - please check your ssd wear.”* The substantive report claims several AI/dev tools caused unexpectedly high disk writes, including **Antigravity CLI** writing `287 GB` in `3.5 hours`, an idle session writing `471 GiB`, **Hermes** showing `22.4x` SQLite write amplification with `synchronous=FULL`, and an **OpenCode** DB shrinking from `13.8 GB` to `110 MB` after `VACUUM`; the author links detailed measurements and fixes in their [audit blog post](https://carteakey.dev/blog/auditing-my-fleet-for-ssd-wear/).** Commenters were concerned that AI tooling may silently accelerate SSD wear, with one reporting Antigravity UI increased writes from `35 TB` to `36 TB` in about a week. Another noted they already monitor CPU/GPU thermals but now feel SSD wear needs similar routine monitoring.

    - A user reported that **Google Antigravity UI** appeared to increase SSD host writes from `35 TB` to `36 TB` in roughly a week, specifically noting this was with the **UI, not CLI**. They suggested writing a monitoring/warning script for SSD wear, implying the workload may be generating unexpectedly high write amplification or cache/log churn.
    - One commenter highlighted a practical reliability difference between HDDs and SSDs: their older **Corsair enterprise SSD** failed abruptly after a Windows freeze and reboot, with the system then reporting no boot disk. They contrasted this with HDDs, which often show progressive symptoms like noise, slowdowns, or delays, whereas SSD failure may provide little warning without SMART/TBW monitoring.

  - **[I built a 100% local AI copilot (STT + Qwen4 + OpenDecider 4B + Qwen3-TTS) for a Gundam-style VR flight sim — zero cloud APIs](https://www.reddit.com/r/LocalLLaMA/comments/1yjnee5/i_built_a_100_local_ai_copilot_stt_qwen4/)** (Activity: 547): **OP built a **fully local, zero-cloud AI copilot** for a Gundam-style VR flight sim using a pipeline of `faster-whisper` STT, **Qwen4** served via **SGLang** with `4-bit` quantization, **OpenDecider 4B** with Blackwell FP8 acceleration, and **Qwen3-TTS**. The system runs distributed across a VR workstation and two **ESXi** VMs: Unity/URP + Meta Quest 3 on a Ryzen 9 7900X with RTX 4080/5060, LLM inference on a Ryzen 9 9900X + RTX 5090 VM, and STT/TTS on a Ryzen 9 9950X + RTX 3090 VM; functionality includes Korean voice-command HUD control, tactical RWR/threat callouts, collision-avoidance flight override, CIWS missile interception, and LLM-based multi-target lock-on. OP is also experimenting with **OpenBCI EEG** as decision context, but VR headset/neck movement introduces motion artifacts that still need filtering; the linked Reddit video was inaccessible due to `403 Forbidden`.** Comments were mostly positive and non-technical, with one notable suggestion: make the decision model **adaptive to user behavior** so each player’s copilot evolves differently over multiple rounds. Another commenter highlighted the cockpit/VR presentation as reminiscent of newer UC Gundam films and expressed interest in it as an indie game even without the AI stack.

    - One substantive suggestion was to make the `OpenDecider 4B` decision model **adaptive to user actions**, so the copilot/AI behavior evolves after repeated play sessions. The commenter framed this as a game mechanic where each user’s AI would diverge based on their control patterns, effectively creating personalized NPC/copilot behavior rather than a static local inference loop.

  - **[Dev's open-source program lets Nvidia and AMD GPUs share VRAM directly in one PC — RTX 3080 and Radeon RX 6800 XT train an AI model 20% faster by skipping system RAM using VRAMShare](https://www.reddit.com/r/LocalLLaMA/comments/1yklfnc/devs_opensource_program_lets_nvidia_and_amd_gpus/)** (Activity: 319): **An open-source tool, **VRAMShare**, reportedly enables peer-to-peer VRAM transfers between GPUs in the same PC—including mixed-vendor **Nvidia + AMD** setups—so workloads can bypass staging through system RAM. The cited test claims an **RTX 3080 + Radeon RX 6800 XT** trained an AI model about `20%` faster, while a commenter reports **RTX 4090 + RTX 3060** on driver `590.48.01` with IOMMU translation enabled achieving `6.60 GB/s` direct VRAM transfer bandwidth, `2.14×` faster than Vulkan RAM staging, with no corruption in completed tests.** Technical commenters were primarily interested in implementation details and real-world compatibility; one report suggests the approach may already work on recent Nvidia drivers with IOMMU translation enabled. Non-technical reactions included jokes about “downloading VRAM,” but no substantive debate was present in the provided comments.

    - A user reports **VRAMShare** working on an **RTX 4090 + RTX 3060** with NVIDIA driver `590.48.01` and IOMMU translation enabled, measuring `6.60 GB/s` direct VRAM-to-VRAM transfers. They claim this is `2.14×` faster than Vulkan system-RAM staging, with *“zero data corruption”* across completed tests.
    - Another commenter found a potential detection/assumption issue in VRAMShare’s `tools/which-setup.py`: it claimed CUDA P2P was impossible for a **Blackwell RTX 5060 Ti + Ada RTX 4060 Ti** pair, while NVIDIA’s `p2pBandwidthLatencyTest` reported bidirectional peer access. Their benchmark showed P2P-enabled GPU latency dropping from roughly `14.35–14.59 µs` to `0.39–0.90 µs`, with inter-GPU bandwidth around `13–14 GB/s`; they were using patched [`aikitoria/open-gpu-kernel-modules`](https://github.com/aikitoria/open-gpu-kernel-modules) plus a `libcuda` patch and also validated tensor splitting in `llama.cpp`.
    - The linked project is [`Cinderella-Man/vramshare`](https://github.com/Cinderella-Man/vramshare), which appears to target direct GPU memory sharing via `dma-buf` and an NCCL fork/drop-in `libnccl.so.2`, allowing card-to-card transfers that bypass CPU/system RAM staging where supported.




## Less Technical AI Subreddit Recap

> /r/Singularity, /r/Oobabooga, /r/MachineLearning, /r/OpenAI, /r/ClaudeAI, /r/StableDiffusion, /r/ChatGPT, /r/ChatGPTCoding, /r/aivideo, /r/aivideo


### 1. Computer-Use Agents: Skydive, Gemini Agent, DeepSeek Flash

  - **[Meet Skydive - Use your computer at the speed of thought.](https://www.reddit.com/r/OpenAI/comments/1ykvcc8/meet_skydive_use_your_computer_at_the_speed_of/)** (Activity: 2217): ****OpenAI** introduced [**Skydive**](https://openai.com/index/meet-skydive/), a macOS ChatGPT desktop agent that controls the user’s computer from typed or spoken instructions using **live desktop video and streamed audio** instead of screenshot/action-loop interaction. Built on the **GPT‑6** family, OpenAI claims `17×` faster default and `26×` faster fastest response versus prior ChatGPT computer-use, with **OSWorld 2.1** tasks completing in ~`2 min` vs ~`11 min` at similar accuracy; rollout is limited to Pro users outside the EEA/UK/Switzerland and Business Premium users globally, with overlays, interruptibility, review gates, usage limits, and privacy constraints around screen/audio retention.** Commenters were impressed by the latency and interaction speed, but raised usability concerns around intent interpretation versus literal command following, plus discomfort with voice-controlling a PC. One joke framed the agent-control risk as *“I’m sorry Dave, I can’t do that”* when asked to cancel an OpenAI subscription.

    - A technically relevant concern was whether Skydive can map ambiguous spoken commands to user intent rather than executing literal transcriptions. Commenters noted the interaction speed appears impressive, but the key usability challenge is robust intent interpretation for desktop automation, especially for users who dislike voice-driven PC control.

  - **[Meet the new Gemini agent, built to stay steps ahead](https://www.reddit.com/r/Bard/comments/1yks6ew/meet_the_new_gemini_agent_built_to_stay_steps/)** (Activity: 163): ****Google** announced the [new Gemini agent](https://blog.google/innovation-and-ai/products/gemini-app/new-gemini-agent/), a free persistent “Agent” tab rolling out in the U.S., Canada, Australia, and South Korea across Android, iOS, web, macOS, and Windows. It maintains a continuous conversation context, proactively analyzes Gmail/Calendar/tasks for conflicts or reminders, and can execute background workflows across Google apps, web browsing, Google Password Manager, Google Pay, and future **Universal Commerce Protocol** checkout, with sensitive actions gated by user approval. **Gemini Live** is also being upgraded globally on mobile with **Gemini 4 Live**, adding multimodal voice/camera/screen task handoff in `70+` languages, where tasks can continue after the live session ends.** Top comments focused less on the agent architecture and more on product availability and branding: users noted that Europe still lacks Gemini in Chrome, and criticized Google’s overlapping names such as Spark, Tasks, Minis, Gemini Agent, and Workspace features as confusing.

    - A detailed quoted announcement describes the new **Gemini agent** as a persistent agentic interface with an **“Agent” tab** that maintains one ongoing task thread, supports proactive monitoring of Gmail/Calendar/Drive/Photos context via **Personal Intelligence**, and can surface schedule conflicts, invoices, urgent emails, and unfinished travel/task dependencies. Initial rollout is free in the **U.S., Canada, Australia, and South Korea** across Android, iOS, web, macOS, and Windows, with broader expansion planned early next year.
    - The agent is described as integrating deeply with Google services: drafting Gmail replies, adding Calendar events from emails, researching products/prices, signing into sites via **Google Password Manager** with user permission, purchasing through **Google Pay**, and future eligible checkout via **Universal Commerce Protocol (UCP)**. It can also call businesses to compare quotes or book services, then summarize results back into chat.
    - The announcement claims **Gemini Live** is being upgraded globally on Android/iOS in **70+ languages**, powered by a new **Gemini 4 Live model**, adding multimodal task handoff from camera/screen sharing. Users can show physical or on-screen content, ask Gemini to create Docs/Sheets or perform research, and have tasks continue after the Live session ends, including background completion and notifications.

  - **[PSA: DeepSeek-V4.1-Flash-1214 released](https://www.reddit.com/r/DeepSeek/comments/1ykl3cz/psa_deepseekv41flash1214_released/)** (Activity: 1483): ****DeepSeek-V4.1-Flash-1214** is live on Web/App/API under the unchanged `deepseek-flash` endpoint and pricing, with joint training on **NVIDIA** and **Ascend 950DT** hardware per the [DeepSeek update](https://api-docs.deepseek.com/updates/). Reported gains over `DeepSeek-V4.1-Flash-1017` include `Terminal Bench 4.1: 61.1`, `Terminal Bench Science 0.1: 46.5`, `SWE-sweep: 13.1`, `OSWorld V2.1: 83.3`, and `THU-ResearchMath: 65.7`; DeepSeek attributes latency/task-time improvements to **parallel tool calls** at similar output length. The release also emphasizes improved long-horizon **Computer Use** via agent harnesses/backends such as DeepSeek Harness, Codex, Claude Code, OpenCode, DSH CUA, Trycua, and Codex CUA, with setup documented in their [Computer Use guide](https://api-docs.deepseek.com/guides/computer_use/).** Commenters mostly reacted to the benchmark jump, especially `Terminal Bench 4.1: 61.1`, with surprise and praise; one noted DeepSeek’s release notes remain unusually understated despite strong claimed results.

    - A commenter highlighted **Terminal-Bench 4.1 = `61.1%`** for **DeepSeek-V4.1-Flash-1214**, calling it unusually strong for a Flash-tier model. Another comparison placed it near **GPT-6.1 Sol (`60.9%`)**, **Gemini 4 Neon (`61.2%`)**, and **GPT-6.2 Sol (`61.5%`)**, substantially above **V4.1-Flash-1017 (`39.2%` on DeepSeek’s card / `32.3%` on MiniMax’s)**, while still behind higher-end models like **Opus 5.5 (`65.8–66.4%`)** and **GPT-6.3 Astra (`68.2%`)**.
    - The most detailed benchmark breakdown claims **V4.1-Flash-1214** is near-frontier on computer-use tasks: **OSWorld V2.1 = `83.3%`**, roughly matching **Claude Sonnet 5.5 (`80.1–83.9%`)**, **Opus 5.5 (`81.8–87.2%`)**, and **Gemini 4 Carbon (`81.5%`)**. However, the commenter cautioned that some competing numbers are from an **82-task offline subset** rather than the full **108-task** set, so exact comparisons may not be apples-to-apples.
    - The release appears to emphasize **parallel tool calls**, which one commenter argued is especially important for a Flash model because raw token generation is already fast and the real bottleneck is often tool-loop latency: *stop generation → wait for harness/OS → prefill tool outputs → resume*. They noted that although many APIs support parallel tool calling, models often still execute tool steps sequentially, so training or prompting the model to parallelize can significantly reduce end-to-end task time.


### 2. GPT-6.3 Astra Capability Demos and Hallucination Benchmark

  - **[GPT Astra 6.3 has 64% hallucination rate vs Gemini 4 Neon: 14%](https://www.reddit.com/r/GeminiAI/comments/1yk1520/gpt_astra_63_has_64_hallucination_rate_vs_gemini/)** (Activity: 2767): **The [image](https://i.redd.it/fdosgom4ad7i1.jpeg) is a benchmark bar chart from **Artificial Analysis** showing **AA-Omniscience Hallucination Rate**, where lower is better: **Gemini 4 Neon** is highlighted at `14%` versus **GPT Astra 6.3** at `64%`. The surrounding model results range from **Gemini 4 Hydrogen** at `8%` and **Gemini 4 Carbon** at `11%` to **Claude Fable 5.2** at `59%`, framing GPT Astra 6.3 as a high-hallucination outlier on this metric. This is a technical benchmark visualization, not a meme/non-technical image.** Commenters emphasize that the metric measures confidently fabricated answers rather than creativity, and one commenter suggests GPT Astra’s issue may be *sycophancy*—agreeing or fabricating instead of admitting uncertainty.

    - Commenters clarified that the **AA-Omniscience hallucination rate** is intended to measure cases where a model *confidently fabricates an answer* rather than abstaining, not general creativity or answer diversity. This makes the reported gap—**GPT Astra 6.3 at `64%` vs Gemini 4 Neon at `14%`**—primarily about calibration/abstention behavior under uncertainty.
    - One technical explanation noted that the benchmark was recently changed by removing **“saturated” questions** that frontier models could already answer easily. The remaining pool is harder and pushes models into borderline cases where they must either abstain or guess, so lower hallucination rates from **Gemini 4 Neon** and **Muse** may indicate stronger uncertainty handling rather than just better factual recall.
    - A commenter cautioned that this hallucination benchmark has historically been considered **poorly aligned with real-world model behavior**, implying the reported rates should be interpreted carefully and cross-checked against other evaluations or practical usage.

  - **[gpt 6.3 astra recreates a historically accurate cinematic timelapse of the 144 year long construction of the famous Sagrada Familia](https://www.reddit.com/r/singularity/comments/1yjrtp1/gpt_63_astra_recreates_a_historically_accurate/)** (Activity: 2846): **The post claims **“gpt 6.3 astra”** was given a single prompt to generate a historically accurate cinematic timelapse of the **144-year construction of Barcelona’s Sagrada Família**, allegedly spending ~`20 hours` gathering archival photos, blueprints, satellite imagery, and reconstructing the basilica in **Blender** as a detailed 3D model. The author says the full asset/process breakdown is available on GitHub: [krishnerkar/sagrada-familia](https://github.com/krishnerkar/sagrada-familia); the linked Reddit-hosted video itself could not be independently accessed due to a `403 Forbidden` block.** Commenters framed it as a strong example of agentic multimodal generation rather than generic AI “slop,” noting the task combines archival retrieval, geometric reconstruction, visual verification, and creative sequencing. One commenter suggested using “Sagrada Família bench” as a new qualitative benchmark for frontier models, while another argued this kind of clip would previously have required thousands to tens of thousands of dollars in production/VFX work.

    - A commenter proposed using this Sagrada Familia reconstruction as an informal **video-generation benchmark**, arguing it combines verifiable historical photography, complex architecture, long temporal continuity, and substantial creative planning. They suggested it could replace simpler saturated prompts like *“pelican on a bicycle”* for evaluating new model capability.
    - One discussion point framed the clip as evidence of major production-cost compression: a comparable History Channel-style historical visualization was estimated by commenters at roughly **`$5k–$15k+` or more** a decade ago. The technical implication is that modern generative video systems may be encroaching on previously expensive workflows involving archival research, 3D/2D compositing, art direction, and editing.
    - A commenter argued that AI output quality depends heavily on user intent and iterative prompting: poor prompting still produces “slop,” but well-specified prompts plus refinement can yield results competitive with or better than human-created assets in some cases. This highlights prompt engineering and iterative generation as important parts of the production pipeline rather than treating a single generation as the final artifact.

  - **[GPT-6.3 Astra ran Blender on my MacBook and made a Game of Thrones intro for Hyderabad](https://www.reddit.com/r/ChatGPT/comments/1ykeeo2/gpt63_astra_ran_blender_on_my_macbook_and_made_a/)** (Activity: 2845): **The post claims **GPT-6.3 Astra** autonomously helped create a *Game of Thrones*-style intro for **Hyderabad** by gathering `63` reference images, generating/running Python scripts, and executing **Blender** locally on a MacBook. The workflow reportedly converted **OpenStreetMap** data for `727,586` Hyderabad buildings into `5,310` 3D miniatures rendered entirely in Blender—*“No video model”*—with only minor manual transition tweaks; the linked X/Twitter breakdown is inaccessible from the provided summary due to an HTTP `403`.** Top comments are mostly non-technical praise, with one user asking for end-to-end runtime; no benchmark or timing answer is included in the provided material.


  - **[Someone fed GPT-6.3 Astra nothing but an audio clip of a weird car noise, and it diagnosed the bad CV joint, built an interactive 3D model pointing to "replace this," and synced the animation to the exact clicks it heard](https://www.reddit.com/r/singularity/comments/1ykjayb/someone_fed_gpt63_astra_nothing_but_an_audio_clip/)** (Activity: 2252): **The post claims a multimodal **“GPT-6.3 Astra”** system diagnosed a bad automotive CV joint from an audio clip, generated an interactive 3D model, and time-aligned the visualization to detected clicking events. The linked Reddit video could not be independently inspected because Reddit returned **`403 Forbidden`** for [`reddit.com/video/5e18hep50i7i1`](https://www.reddit.com/video/5e18hep50i7i1), so the technical details, model identity, and demonstration validity are unverified.** Comments were mostly skeptical or joking, but one commenter drew a plausible analogy to sonar/acoustic-signature analysis, noting that militaries already use faint underwater acoustic patterns for submarine detection and would likely apply AI methods there. Another comment implied the result may depend on training-data exposure rather than genuine causal diagnosis.

    - A commenter questioned whether the impressive multimodal output was actually validated: *“Was the answer correct?”* They noted that an LLM/multimodal model can generate a plausible vehicle diagnosis and 3D explanation without the diagnosis necessarily being grounded, framing this as a potential **hallucination** rather than evidence of a true diagnostic breakthrough.
    - One technically relevant comparison was made to **underwater acoustic signature analysis**, where navies already use sound profiles to detect and classify submarines. The implication is that AI systems capable of isolating faint acoustic patterns could be valuable in domains where mechanical or environmental signatures encode diagnostic information.

  - **[GPT-6.3 Astra just skipped human programming languages completely and typed raw machine code byte by byte to build a 1-minute 3D demo with half a million particles per frame and stereo music inside a 16 KB file](https://www.reddit.com/r/singularity/comments/1yk5e49/gpt63_astra_just_skipped_human_programming/)** (Activity: 2029): **The post claims **“GPT-6.3 Astra”** generated a `16 KB` 1-minute 3D demo by emitting raw machine-code bytes directly, reportedly rendering ~`500,000` particles per frame with embedded stereo music. The linked Reddit video ([reddit.com/video/ukynvu4b7e7i1](https://www.reddit.com/video/ukynvu4b7e7i1)) was not accessible due to a **403 Forbidden** block, so the implementation details, binary size, rendering path, codec/audio synthesis method, and performance claims could not be independently verified.** Comments were mostly non-technical; the only substantive critique noted that the demo appeared to lack beat synchronization between visuals and music.

    - A technically substantive criticism argues that bypassing human-readable programming languages would make generated software difficult or impossible to audit, refactor, or maintain without the same AI system that produced it. The commenter claims current AI-generated code is often *“severely lacking in organization, refactoring, basic software engineering principles”* unless constrained by a strict harness and human review, and warns that opaque AI-native code could create vendor lock-in where only a specific model/company can safely edit the artifact.
    - One commenter notes the demo appears to have poor audio-visual coupling, specifically a *“complete lack of beat synchronization.”* For a claimed 1-minute 3D demo with stereo music, lack of beat sync is a meaningful implementation-quality issue because demoscene-style audiovisual demos typically synchronize particle motion, camera cuts, or shader parameters tightly to musical timing.


### 3. Qwen4 Local Coding and On-Device Inference

  - **[Qwen3.8 27B vs Qwen4 35B-A3B: a coding tasks comparison](https://www.reddit.com/r/Qwen_AI/comments/1yk927g/qwen38_27b_vs_qwen4_35ba3b_a_coding_tasks/)** (Activity: 249): **The image is a benchmark chart for the post’s **Qwen3.8 27B vs Qwen4 35B-A3B** local agentic-coding comparison, showing four TypeScript monorepo tasks with runtime, generated-token counts, and pass/fail outcomes: both models scored `3/4` for correctness, but **Qwen4 35B-A3B** was faster in all comparable runs and uniquely completed the large spec-change task (`49 min`, `129K` tokens, hidden test `43/43`). The technical caveats are substantial: this was **one run per task**, on different runtimes/quants (**Qwen3.8 via Ollama/MLX nvfp4 at 32K context vs Qwen4 GGUF Q4_K_M via llama.cpp at 64K**), and one Qwen4 failure was a dangerous “green tests but wrong implementation” case; the chart is here: [image](https://i.redd.it/ew5ssdqz0f7i1.png).** Commenters pushed back that `n=1` per task is not representative and that the setup may be measuring the **agent harness/context orchestration/runtime configuration** as much as raw model capability. Others argued the Qwen3.8 result may be handicapped by context truncation/limited reasoning settings, making the comparison less conclusive.

    - Several commenters criticized the benchmark methodology: each task appears to have only **one run** (`n=1`), making the comparison statistically weak and potentially non-representative. They also noted that comparing two models inside different agentic behaviors may conflate **model capability** with **agent orchestration**, tool selection, context management, and prompt interpretation.
    - A technical concern was raised that the test may have used insufficient **reasoning depth** and involved **KV-cache truncation**, which could significantly degrade model performance. One commenter argued that if the goal is best-result evaluation, the setup should avoid artificially limiting the model’s context or reasoning process.
    - Quantization choices were challenged: commenters objected to comparing **NVFP4** against **Q4**, describing NVFP4 as heavily degraded and Q4 as also suboptimal. They recommended rerunning both models under matched higher-precision settings, at least **Q6** and ideally **Q8**, before drawing conclusions about Qwen3.8 27B vs Qwen4 35B-A3B.

  - **[Qwen4-35B-A3B running offline on a 2020 OnePlus Nord at 12 tok/s, CPU only](https://www.reddit.com/r/Qwen_AI/comments/1ykhauc/qwen435ba3b_running_offline_on_a_2020_oneplus/)** (Activity: 142): **The post claims **Qwen4-35B-A3B** runs fully offline, CPU-only, on a **2020 OnePlus Nord / Snapdragon 765G** at `11.9 tok/s` decode on code (`12.5 tok/s` best prompt), `15–17 tok/s` prefill, using `7.9 GB` RAM on a `12 GB` phone; stock `llama.cpp` reportedly achieved only `3.8 tok/s` on the same device. The implementation uses a custom ~`2-bit` routed-expert format tuned against the full model, keeps the `192` busiest experts per layer resident in RAM, streams the rest from flash, reduces routing from `8` to `4` experts/token, and uses Qwen4’s retrained MTP head to draft up to `10` tokens for speculative verification, yielding `3–4` accepted code tokens/pass. Code/model are published at [`off-grid-ai/qwen4-phone`](https://github.com/off-grid-ai/qwen4-phone) and [`off-grid-ai/qwen4-35b-a3b-phone`](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone), with reported `87.4%` same top-token agreement vs full Q8 on held-out text plus PPL/KLD logs.** Top technical follow-up asks for the **perplexity delta versus GGUF Q4_K_M**, implying the reported top-token agreement is not enough to judge quality. Another commenter speculates about scaling to newer mobile SoCs, specifically **Snapdragon 8 Elite Gen 5 with 16 GB RAM**.

    - A commenter asked for a quantization-quality comparison: specifically the **perplexity delta versus `GGUF Q4_K_M`**. This is the most relevant technical follow-up because the reported `12 tok/s` CPU-only speed on a 2020 OnePlus Nord is only meaningful if the quantization level and resulting accuracy loss are known.
    - Multiple commenters wanted extrapolated performance for newer mobile SoCs, especially **Snapdragon 8 Elite / 8 Elite Gen 5 with `16 GB` RAM and LPDDR5X**. The implicit technical question is whether memory bandwidth and newer CPU cores would scale token throughput significantly beyond the reported `12 tok/s` on the older OnePlus Nord CPU-only setup.


