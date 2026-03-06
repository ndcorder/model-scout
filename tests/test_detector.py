"""Tests for model_scout.detector module."""

import pytest

from model_scout.detector import (
    RECOMMENDED_QUANTS,
    detect_model_type,
    detect_special_flags,
    extract_architecture,
    extract_context_length,
    extract_model_size,
    extract_quant_type,
    extract_sampling_params,
    extract_system_prompt,
    suggest_gguf_repo,
)


# -- detect_model_type --


class TestDetectModelType:
    def test_instruct_default(self):
        assert detect_model_type("Qwen/Qwen3-8B") == "instruct"

    def test_embedding(self):
        assert detect_model_type("BAAI/bge-small-en-v1.5") == "embedding"
        assert detect_model_type("nomic-ai/nomic-embed-text-v1.5") == "embedding"
        assert detect_model_type("Snowflake/snowflake-arctic-embed-m") == "embedding"

    def test_reranker(self):
        assert detect_model_type("BAAI/bge-reranker-v2-m3") == "reranker"
        assert detect_model_type("some/rerank-model") == "reranker"

    def test_reasoning(self):
        assert detect_model_type("microsoft/Phi-4-reasoning-plus") == "reasoning"
        assert detect_model_type("deepseek-ai/DeepSeek-R1") == "reasoning"
        assert detect_model_type("Qwen/QwQ-32B") == "reasoning"

    def test_ocr(self):
        assert detect_model_type("allenai/olmOCR-7B") == "ocr"
        assert detect_model_type("nanonets/nanonets-ocr") == "ocr"

    def test_coding(self):
        assert detect_model_type("Qwen/Qwen2.5-Coder-7B") == "coding"
        assert detect_model_type("bigcode/starcoder2-7b") == "coding"
        assert detect_model_type("deepseek-ai/deepseek-coder-6.7b") == "coding"

    def test_vision(self):
        assert detect_model_type("llava-hf/llava-v1.6-mistral-7b") == "vision"
        assert detect_model_type("openbmb/MiniCPM-V-2_6") == "vision"

    def test_card_text_fallback(self):
        assert detect_model_type("generic/model", card_text="embedding model") == "embedding"

    def test_priority_order(self):
        # OCR should win over embedding if both match
        assert detect_model_type("some/olmocr-embed") == "ocr"


# -- detect_special_flags --


class TestDetectSpecialFlags:
    def test_embedding_flag(self):
        flags = detect_special_flags("BAAI/bge-small", "embedding")
        assert "--embedding" in flags

    def test_reranker_flag(self):
        flags = detect_special_flags("BAAI/bge-reranker", "reranker")
        assert "--reranking" in flags

    def test_phi_reasoning_jinja(self):
        flags = detect_special_flags("microsoft/Phi-4-reasoning-plus", "reasoning")
        assert "--jinja" in flags

    def test_olmo_chatml(self):
        flags = detect_special_flags("allenai/OLMo-7B", "instruct")
        assert "--chat-template chatml" in flags

    def test_no_flags(self):
        flags = detect_special_flags("Qwen/Qwen3-8B", "instruct")
        assert flags == []


# -- extract_model_size --


class TestExtractModelSize:
    def test_integer_size(self):
        assert extract_model_size("Qwen3-8B") == "8B"

    def test_decimal_size(self):
        assert extract_model_size("DeepSeek-R1-6.7B") == "6.7B"

    def test_no_size(self):
        assert extract_model_size("some-model") is None

    def test_lowercase(self):
        assert extract_model_size("llama-70b-chat") == "70B"


# -- extract_context_length --


class TestExtractContextLength:
    def test_max_position_embeddings(self):
        config = {"max_position_embeddings": 32768}
        assert extract_context_length(config) == 32768

    def test_n_ctx(self):
        config = {"n_ctx": 4096}
        assert extract_context_length(config) == 4096

    def test_nested(self):
        config = {"text_config": {"max_position_embeddings": 8192}}
        assert extract_context_length(config) == 8192

    def test_context_fallback(self):
        config = {"sliding_window_context": 4096}
        assert extract_context_length(config) == 4096

    def test_too_small(self):
        config = {"max_position_embeddings": 128}
        assert extract_context_length(config) is None

    def test_no_context(self):
        config = {"hidden_size": 4096}
        assert extract_context_length(config) is None


# -- extract_architecture --


class TestExtractArchitecture:
    def test_architectures_list(self):
        config = {"architectures": ["Qwen2ForCausalLM"]}
        assert extract_architecture(config) == "qwen2"

    def test_model_type(self):
        config = {"model_type": "llama"}
        assert extract_architecture(config) == "llama"

    def test_complex_name(self):
        config = {"architectures": ["MistralForCausalLM"]}
        assert extract_architecture(config) == "mistral"

    def test_no_architecture(self):
        config = {"hidden_size": 4096}
        assert extract_architecture(config) is None


# -- extract_system_prompt --


class TestExtractSystemPrompt:
    def test_tokenizer_config(self):
        prompt = extract_system_prompt(
            "",
            tokenizer_config={"default_system_message": "You are a helpful assistant."},
        )
        assert prompt == "You are a helpful assistant."

    def test_section_header(self):
        card = """# Model Card

## System Prompt

You are Qwen, created by Alibaba Cloud.

## Usage
"""
        prompt = extract_system_prompt(card)
        assert "Qwen" in prompt

    def test_json_pattern(self):
        card = '''Example usage:

```json
{"role": "system", "content": "You are a helpful coding assistant."}
```
'''
        prompt = extract_system_prompt(card)
        assert prompt == "You are a helpful coding assistant."

    def test_no_prompt(self):
        card = "This is a model card with no system prompt."
        prompt = extract_system_prompt(card)
        assert prompt is None

    def test_tokenizer_takes_priority(self):
        prompt = extract_system_prompt(
            '{"role": "system", "content": "Card prompt"}',
            tokenizer_config={"default_system_message": "Tokenizer prompt"},
        )
        assert prompt == "Tokenizer prompt"


# -- extract_sampling_params --


class TestExtractSamplingParams:
    def test_temperature(self):
        card = "## Recommended\n\ntemperature: 0.7\ntop_p: 0.9"
        params = extract_sampling_params(card)
        assert params["temperature"] == "0.7"
        assert params["top_p"] == "0.9"

    def test_no_params(self):
        card = "Just a regular model card."
        params = extract_sampling_params(card)
        assert params is None

    def test_repetition_penalty(self):
        card = "Use repetition_penalty=1.1 for best results."
        params = extract_sampling_params(card)
        assert params["repetition_penalty"] == "1.1"


# -- extract_quant_type --


class TestExtractQuantType:
    def test_q8_0(self):
        assert extract_quant_type("model-Q8_0.gguf") == "Q8_0"

    def test_q4_k_m(self):
        assert extract_quant_type("model-Q4_K_M.gguf") == "Q4_K_M"

    def test_bf16(self):
        assert extract_quant_type("model-BF16.gguf") == "BF16"

    def test_f16(self):
        assert extract_quant_type("model-F16.gguf") == "F16"

    def test_iq4_xs(self):
        assert extract_quant_type("model-IQ4_XS.gguf") == "IQ4_XS"

    def test_ud_prefix(self):
        result = extract_quant_type("Model-UD-Q8_K_XL.gguf")
        assert result == "Q8_K_XL"

    def test_no_quant(self):
        assert extract_quant_type("model.gguf") is None


# -- suggest_gguf_repo --


class TestSuggestGgufRepo:
    def test_base_model(self):
        result = suggest_gguf_repo("Qwen/Qwen3-8B")
        assert result == "Qwen/Qwen3-8B-GGUF"

    def test_already_gguf(self):
        result = suggest_gguf_repo("Qwen/Qwen3-8B-GGUF")
        assert result is None

    def test_case_insensitive(self):
        result = suggest_gguf_repo("model/name-gguf")
        assert result is None
