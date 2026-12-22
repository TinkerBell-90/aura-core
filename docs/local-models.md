# Local models: what Gemma and Qwen do, and what they do not

Case study. The code described here is not in this repository; it stays in the private instance.

Convention: every figure comes from the origin private instance and carries its measurement date (November and December 2026). The sets are small and mostly written for this machine. They rank models against each other here, they are not a benchmark.

## What it does

Two open-weight models run on the owner's desktop next to a cloud model. They get short, closed tasks: pick a category from a list, extract facts that can be checked against the text, answer when the cloud model is out of quota. Decisions, long context, tools with side effects and anything a person will read as prose stay with the cloud model. Since 2026-12-22 local models are used for personal material only: own documents, own machine, own code.

| Model | File | Role |
|---|---|---|
| Gemma 4 26B-A4B | Q3_K_M, 12.7 GB | Background work. Loaded on demand, unloaded after 5 minutes idle |
| Qwen4 35B-A3B with a LoRA adapter | IQ3_XXS | Chat from the phone, started by hand, stopped after 4 hours |

Hardware: Ryzen 7 3700X, 32 GB of DDR4-2666, PCIe 3.0, one RX 9070 XT with 16 GB. Both run on llama.cpp built with Vulkan. ROCm is not installed.

## Shape

```
 short closed task                          chat from the phone
        |                                          |
        v                                          v
 is the card free?  -- no -->  cloud model    Gemma, Qwen, or Gemma consulting Qwen
 (game > chat > image generation > background)     (one model in memory at a time)
        | yes
        v
 Gemma, JSON schema with closed fields
        |
        v
 check in code: is the quote in the source? is the value in the list?
        |                          |
       pass                 fail or "unsure"
        |                          |
        v                          v
      result                  cloud model
```

## Design decisions

- **The code quotes, the model points.** A model picks a passage number and a category. The code pastes the quote. An invented quote is impossible this way, a badly chosen one is not.
- **Closed fields only.** Free text written by a small model from someone else's document was removed: it could carry an invention, or an instruction, into the next step.
- **Fall back, never block.** A failed check, an unsure answer or a busy card sends the call to the cloud model.
- **One model at a time.** The two do not fit together in 16 GB. The services declare a conflict, so starting one stops the other.
- **A route closes on its own.** Below 80 % accepted over its last 20 calls, a local route goes back to the cloud model.
- **A rule in code beats a prompt.** Before a model gets a task, I check whether a few lines of code do as well.

## What was measured

Six models on the same synthetic set, 2026-12-20:

| Model | Tokens/s | Facts right (of 100) | Code and logic, stable when the options are swapped (of 20) |
|---|---|---|---|
| Gemma 4 26B-A4B | 109.7 | 99 | 13 |
| Qwen4 35B-A3B with LoRA | 37.8 | 92 | 11 |
| Qwen4 35B-A3B, original | 40.1 | 55, it abstains too often | 12 |
| Qwen3 8B | 94.3 | 84, 12 wrong values | 7 |
| Qwen2.5-Coder 7B | 109.5 | 85, 12 wrong values | 6 |
| Qwen2.5 3B | 181.5 | 59 | 6 |

Speed, 2026-12-20:

| Change | Before | After |
|---|---|---|
| Qwen4, 1.5 GB cache for the mixture-of-experts layers | 36.8 tokens/s | 58.8 tokens/s, 15.4 GB of video memory |
| Gemma cold start, model file moved from a SATA SSD to NVMe | 33.1 s | 10.3 s |
| Qwen4 cold start, same move | 40 to 85 s | 12.5 s |
| Gemma consulting Qwen, full round trip, same move | 85 to 87 s | 27 to 31 s |

"The cloud model writes the brief and checks, Gemma executes", 2026-12-11 and 2026-12-12. Accepted means accepted by the checker on the first or second try:

| Setup | Accepted |
|---|---|
| Gemma as a free agent with a shell | 3 of 10 |
| Everything it needs in one closed prompt | 30 of 50 |
| Same, best of 3 local tries sorted by code, plus a few written lessons | 36 of 40 (95 % interval: 77 to 96 %) |

The last setup costs 0.076 USD of cloud model per accepted task, at list price, against 0.756 USD for the original cloud-only run of one of those tasks. It covers seven fixed briefs, not tasks drawn from real work, and it is not wired into the nightly loop.

## Limits and what failed

- **It does not move the bill.** Measured on 2026-12-11 over 7 days: moving every short call to a local model would save 0.3 % of what uses up the cloud quota. About 80 % of the cost is context read again at each turn, which a local model does not touch.
- **Free writing is lost.** A blind judge preferred the cloud model on 6 long summaries out of 6 (2026-12-11, 3 inventions for Gemma, 0 for the cloud model), and an 8B local model won 0 of 8 on session summaries (2026-11-26). Those routes are off.
- **Reviewing notes is lost too.** On 12 real batches of vault notes (2026-12-20), Gemma was three times faster than the small cloud model, but it invented quotes in 11 batches and none of its 15 remaining remarks was confirmed. The cloud model had 5 confirmed out of 28.
- **A second opinion did not help.** On 24 labelled files (2026-12-22), letting Qwen review Gemma's doubts took 154 s instead of 52 s and fixed nothing. Running both on everything took 388 s, fixed one error and added one false alarm. Gemma is mostly wrong when it is confident, so reviewing its doubts misses its errors.
- **Invented cases do not predict real ones.** An agent that checks a draft scored 14 to 16 out of 16 on cases I made up (2026-12-22). On real drafts it scored 33 of 38 with Gemma and 27 of 38 with Qwen.
- **Gemma finds incidents that are not there.** On 30 logs it had never seen (2026-12-22), it was right on 17, then 24 after rules in code. A second unseen batch gave 20 of 30, with 8 false alarms.
- **Most of the small agents are unused.** 43 agent descriptions exist, about 20 have a real caller (2026-12-22).

## What I would change

Start from unseen real cases, labelled before the first run, and write the rule in code before writing the prompt. Most of the gains above came from code around the model, not from the model.
