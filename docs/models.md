---
layout: page
title: "Models"
permalink: /models/
description: "Curated Ryzen AI-ready model catalog with first-class FastFlowLM recipes."
sections:
  - type: hero
    kicker: "Model catalog"
    title: "Choose a recipe"
    body: |
      FastFlowLM curates the most requested families and publishes tuned manifests under `flm pull <model>`.
      We validate every build on Ryzen™ AI laptops and provide matching cards—see them [here](/docs/models/).
      The catalog already covers models spanning Qwen4 (35B-A3B MoE, Vision, low-memory package with CPU experts, DFlash 2 speculative decoding), Qwen3.8 (27B, MTP and DFlash 2 speculative decoding), Qwen3.6 (MoE), Qwen3.5 (Vision, DFlash 2 speculative decoding), Gemma4 (omni, 26B-A4B MoE), Nemotron Bolt (DFlash speculative decoding), Qwen3, GPT-OSS-20B (MoE), DeepSeek-R1, Whisper
      (Audio: large-v3-turbo and medium), Parakeet-TDT (Speech recognition: English in v2, 25 European languages in v3), Qwen3-ASR (Speech recognition, 30 languages), Qwen3-TTS (Text to speech: 9 voices, voice cloning, 10 languages), Hy-MT2, Hy-MT3 (Translation), MiniCPM-V 4.7 (Vision, 1B in Q4_K, Q8_0 with batched serving and BF16, and 35B-A3B MoE), MiniCPM-OCR (documents), MiniCPM5 (15B-A2.5B MoE, tool use), MedGemma (Medical), Qwen3-Reranker (8B, ranks documents for a query), Sweep Next-Edit (0.5B and 1.5B, predicts the next code edit), EmbeddingGemma 2 (embeds text, images and audio in one vector space), BERT Embeddings (`bge-small:en-v1.5`, `all-minilm:l6-v2`, `bge-base:en-v1.5`, fused INT8 text embeddings), Inkling-2 (Vision, 26B-A3B MoE, DFlash 2 speculative decoding), Bonsai (PrismML's 8B with 1-bit weights and 2.5 27B with 2-bit ternary weights), Flint 1.1 (40B-A2.5B MoE for coding agents, tool use), Muse Glimmer 1.5 (Vision and video, dense 30B, tool use, DFlash 2 speculative decoding), Ornith-1.5 (9B for coding agents, Vision, tool use), Decision 3.0 (d3-edge, d3-lite, d3-nano, d3-mini, d3-flash, d3-turbo, d3-ultra, the System One
      decision model of vLLM Semantic Router), Decision d1 (d1 and d1-omni, Liquid AI's decision models for text, pictures and audio), EXAONE-3.5 (LG AI Research, 2.4B, English and Korean, research use), and other leading open families.
    ctas:
      - label: "View model docs"
        href: "/docs/models/"
        style: primary
    right:
      title: "Supported families"
      body: |
        Each manifest describes quantization, context window, tokenizer, and recommended memory,
        so there are no surprises after download.
      pills:
        - "Qwen4 (Vision and MoE; low-memory package)"
        - "Qwen3.8 (Vision, MTP and DFlash 2 speculative decoding)"
        - "Qwen3.6 (Vision and MoE)"
        - "Gemma 4 (omni, incl. 26B-A4B MoE)"
        - "Nemotron Bolt (NVIDIA, tool use; DFlash speculative decoding)"
        - "Qwen3.5 (Vision, DFlash 2 speculative decoding)"
        - "Qwen 3 (Vision)"
        - "MiniCPM-V 4.7 (Vision, incl. 35B-A3B MoE)"
        - "MiniCPM5 (MoE, tool use)"
        - "Inkling-2 (Vision, MoE, tool use; DFlash 2 speculative decoding)"
        - "Bonsai (PrismML, 1-bit 8B and 2-bit ternary 27B, reasoning, tool use)"
        - "Flint 1.1 (MoE, coding agents, tool use)"
        - "Muse Glimmer 1.5 (Vision and video, dense 30B, tool use; DFlash 2 speculative decoding)"
        - "Ornith-1.5 (Vision, coding agents, tool use; DFlash speculative decoding)"
        - "GPT-OSS (MoE)"
        - "LFM2 / LFM3 (Liquid AI; DSpark speculative decoding)"
        - "EmbeddingGemma (RAG)"
        - "EmbeddingGemma 2 (RAG; text, image and audio)"
        - "BERT Embeddings (BGE-small, BGE-base, all-MiniLM; fused INT8 RAG)"
        - "Sweep Next-Edit (next-edit code completion)"
        - "Qwen3-Reranker (RAG reranking)"
        - "Whisper (Audio: large-v3-turbo, medium)"
        - "Confucius4-R2T2 (Speech recognition)"
        - "Parakeet-TDT (Speech recognition, 25 European languages)"
        - "Qwen3-ASR (Speech recognition, 30 languages)"
        - "Qwen3-TTS (Text to speech, voice cloning)"
        - "Hy-MT2 (Translation)"
        - "Hy-MT3 (Translation)"
        - "SmolVLA (Robotics)"
        - "Decision 3.0 (System One)"
        - "Decision d1 (Liquid AI; System One, omni)"
        - "MedGemma (Medical)"
        - "DeepSeek R-1"
        - "EXAONE-3.5 (English and Korean, research use)"
        - "LLaMA 3.x"
       
        # - "xLAM-2 (Tool-calling, Salesforce), and their corresponding Chat Templates and major API (e.g., OpenAI-compatible API)"

  - type: two_column
    left:
      kicker: "Roadmap"
      title: "Upcoming drops"
      body: |
        Follow the GitHub project for rolling releases. We publish nightly builds for community testing and
        stable channels every few weeks.
      items:
        - heading: "Fill this in"
          body: "Coming soon!"
    right:
      title: "Stay in the loop"
      ctas:
        - label: "Release notes"
          href: "https://github.com/ROCm/FastFlowLM/releases"
          style: primary
          external: true
        - label: "Discord"
          href: "https://discord.com/invite/jtWZdMJ8ee?utm_source=site"
          style: ghost
          external: true
---

