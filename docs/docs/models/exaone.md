---
layout: docs
title: EXAONE
nav_order: 11
parent: Models
---

## 🧩 Model Card: [LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct)

- **Type:** Text-to-Text
- **Languages:** English, Korean
- **Think:** No
- **Tool Calling Support:** No
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct)
- **Quantization:** Q4_K (`exaone3.5:2.4b`, 8-bit output head) or Q8_0 (`exaone3.5-q80:2.4b`)
- **Max Context Length:** 32k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **Requires:** FLM >= v1.0.18
- **License:** [EXAONE AI Model License Agreement 1.1 - NC](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct/blob/main/LICENSE). The weights are for **research and non-commercial use only**.

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run exaone3.5:2.4b
```

`exaone3.5:2.4b` is the smaller and faster 4-bit model. `exaone3.5-q80:2.4b` keeps 8 bits and stays closer to the BF16 model:

```powershell
flm run exaone3.5-q80:2.4b
```

The model card upstream recommends giving a system prompt, for example `/set sys-msg You are EXAONE model from LG AI Research, a helpful assistant.`

---
