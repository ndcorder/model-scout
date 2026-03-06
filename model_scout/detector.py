"""
Model type detection, flag detection, and system prompt extraction.

Adapted from herd/lib/hf.py with additional extraction logic for
system prompts, sampling parameters, and architecture details.
"""

import re
from typing import Dict, List, Optional, Tuple


# Model type detection patterns -- checked in priority order
MODEL_PATTERNS = {
    "ocr": [
        r"ocr", r"olmocr", r"nanonets", r"donut", r"trocr", r"got-ocr", r"chandra",
    ],
    "embedding": [
        r"embed", r"bge-(?!rerank)", r"e5-", r"gte-", r"instructor",
        r"sentence", r"nomic-embed",
    ],
    "reranker": [
        r"rerank", r"bge-reranker", r"cohere-rerank",
    ],
    "coding": [
        r"code", r"starcoder", r"codellama", r"deepseek-coder", r"codegeex",
        r"codestral", r"qwen.*coder", r"wizard-?coder",
    ],
    "reasoning": [
        r"reasoning", r"thinking", r"cot", r"chain-of-thought",
        r"\br1\b", r"-r1-", r"qwq",
    ],
    "vision": [
        r"vision", r"vl\b", r"llava", r"minicpm-v", r"internvl",
    ],
}


def detect_model_type(repo: str, card_text: str = "") -> str:
    """Detect model type from repo name and optional model card text.

    Checks repo name first, then model card content as fallback.
    Returns one of: ocr, embedding, reranker, coding, reasoning, vision, instruct.
    """
    combined = f"{repo} {card_text}".lower()
    for model_type, patterns in MODEL_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, combined, re.IGNORECASE):
                return model_type
    return "instruct"


def detect_special_flags(repo: str, model_type: str) -> List[str]:
    """Detect special llama-server flags needed for this model."""
    flags = []
    lower = repo.lower()

    if model_type == "embedding":
        flags.append("--embedding")
    if model_type == "reranker":
        flags.append("--reranking")
    if "phi" in lower and "reasoning" in lower:
        flags.append("--jinja")
    if "olmo" in lower:
        flags.append("--chat-template chatml")

    return flags


def extract_model_size(name: str) -> Optional[str]:
    """Extract model size from name (e.g., 'Qwen3-8B' -> '8B').

    Returns the human-readable size string, or None.
    """
    match = re.search(r"(\d+\.?\d*)\s*[bB]\b", name)
    if match:
        val = float(match.group(1))
        if val == int(val):
            return f"{int(val)}B"
        return f"{val}B"
    return None


def extract_context_length(config: Dict) -> Optional[int]:
    """Extract context length from a model config.json, including nested configs.

    Strategy:
    1. Check known field names (highest confidence)
    2. Scan all fields containing 'context' as fallback
    """
    known_fields = [
        "max_position_embeddings", "max_sequence_length", "n_positions",
        "n_ctx", "model_max_length", "seq_length", "context_length",
    ]

    def _check_fields(d: Dict, fields: List[str]) -> Optional[int]:
        for field in fields:
            val = d.get(field)
            if isinstance(val, int) and 512 <= val <= 1_000_000:
                return val
        return None

    def _scan_context_keys(d: Dict) -> Optional[int]:
        for key, val in d.items():
            if "context" in key.lower() and isinstance(val, int):
                return val
        return None

    # Top-level known fields
    result = _check_fields(config, known_fields)
    if result:
        return result

    # Nested dicts for known fields
    for _key, sub in config.items():
        if isinstance(sub, dict):
            result = _check_fields(sub, known_fields)
            if result:
                return result

    # Fallback: any key containing 'context'
    result = _scan_context_keys(config)
    if result:
        return result

    for _key, sub in config.items():
        if isinstance(sub, dict):
            result = _scan_context_keys(sub)
            if result:
                return result

    return None


def extract_architecture(config: Dict) -> Optional[str]:
    """Extract model architecture from config.json."""
    # Try architectures list first (most common)
    archs = config.get("architectures")
    if isinstance(archs, list) and archs:
        # e.g. "Qwen2ForCausalLM" -> "qwen2"
        arch = archs[0]
        match = re.match(r"^([A-Za-z0-9]+?)(?:For|Model)", arch)
        if match:
            return match.group(1).lower()
        return arch.lower()

    # Try model_type field
    model_type = config.get("model_type")
    if isinstance(model_type, str):
        return model_type.lower()

    return None


def extract_parameters(config: Dict) -> Optional[str]:
    """Estimate parameter count from config.json if available."""
    # Some configs include this directly
    for key in ("num_parameters", "n_params", "total_params"):
        val = config.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return _format_params(val)
    return None


def _format_params(n: float) -> str:
    """Format a parameter count into human-readable form."""
    if n >= 1e12:
        return f"{n / 1e12:.1f}T"
    if n >= 1e9:
        val = n / 1e9
        if val == int(val):
            return f"{int(val)}B"
        return f"{val:.1f}B"
    if n >= 1e6:
        val = n / 1e6
        if val == int(val):
            return f"{int(val)}M"
        return f"{val:.1f}M"
    return str(int(n))


def extract_system_prompt(
    model_card: str,
    tokenizer_config: Optional[Dict] = None,
) -> Optional[str]:
    """Extract recommended system prompt from model card and tokenizer config.

    Search strategy (in priority order):
    1. default_system_message in tokenizer_config.json
    2. Explicit "System Prompt" / "System Message" sections in model card
    3. JSON/code examples with {"role": "system", "content": "..."} patterns
    """
    # 1. tokenizer_config.json default_system_message
    if tokenizer_config:
        default_msg = tokenizer_config.get("default_system_message")
        if isinstance(default_msg, str) and default_msg.strip():
            return default_msg.strip()

    if not model_card:
        return None

    # 2. Explicit section headers: "## System Prompt", "### System Message", etc.
    section_pattern = re.compile(
        r"#{1,4}\s*(?:system\s*prompt|system\s*message|recommended\s*(?:system\s*)?prompt)"
        r"\s*\n+(.*?)(?=\n#{1,4}\s|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    match = section_pattern.search(model_card)
    if match:
        text = match.group(1).strip()
        # Strip markdown code fences if present
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip().strip('"').strip("'")
        if text:
            return text

    # 3. JSON-style: "role": "system", "content": "..."
    json_pattern = re.compile(
        r'["\']role["\']\s*:\s*["\']system["\']\s*,\s*["\']content["\']\s*:\s*["\']'
        r"((?:[^\"\\']|\\.)*)[\"\']",
        re.IGNORECASE,
    )
    match = json_pattern.search(model_card)
    if match:
        content = match.group(1)
        # Unescape common JSON escapes
        content = content.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
        content = content.strip()
        if content:
            return content

    # 3b. Try multiline content block pattern (triple-quoted or backtick-fenced)
    multiline_pattern = re.compile(
        r'["\']role["\']\s*:\s*["\']system["\']\s*,\s*["\']content["\']\s*:\s*"'
        r"((?:[^\"]|\\.)*)\"",
        re.IGNORECASE | re.DOTALL,
    )
    match = multiline_pattern.search(model_card)
    if match:
        content = match.group(1)
        content = content.replace("\\n", "\n").replace('\\"', '"')
        content = content.strip()
        if content:
            return content

    return None


def extract_sampling_params(model_card: str) -> Optional[Dict[str, str]]:
    """Extract recommended sampling parameters from model card.

    Looks for temperature, top_p, top_k, repetition_penalty mentions
    in the context of recommendations.
    """
    if not model_card:
        return None

    params = {}
    lower = model_card.lower()

    # Look for a "Recommended" or "Sampling" or "Inference" section
    section_match = re.search(
        r"#{1,4}\s*(?:recommended|sampling|inference|generation).*?\n(.*?)(?=\n#{1,4}\s|\Z)",
        model_card,
        re.IGNORECASE | re.DOTALL,
    )
    search_text = section_match.group(1) if section_match else model_card

    # temperature
    temp_match = re.search(
        r"temperature[\"'\s:=]*(\d+\.?\d*)", search_text, re.IGNORECASE
    )
    if temp_match:
        params["temperature"] = temp_match.group(1)

    # top_p
    top_p_match = re.search(
        r"top[_\s]?p[\"'\s:=]*(\d+\.?\d*)", search_text, re.IGNORECASE
    )
    if top_p_match:
        params["top_p"] = top_p_match.group(1)

    # top_k
    top_k_match = re.search(
        r"top[_\s]?k[\"'\s:=]*(\d+)", search_text, re.IGNORECASE
    )
    if top_k_match:
        params["top_k"] = top_k_match.group(1)

    # repetition_penalty
    rep_match = re.search(
        r"repetition[_\s]?penalty[\"'\s:=]*(\d+\.?\d*)", search_text, re.IGNORECASE
    )
    if rep_match:
        params["repetition_penalty"] = rep_match.group(1)

    return params if params else None


# Common quant types and their quality ranking (lower = better quality)
QUANT_RANK = {
    "F32": 0, "F16": 1, "BF16": 2,
    "Q8_0": 10, "Q8_K": 10,
    "Q6_K": 20, "Q6_K_L": 21,
    "Q5_K_M": 30, "Q5_K_S": 31, "Q5_K": 30, "Q5_0": 32,
    "Q4_K_M": 40, "Q4_K_S": 41, "Q4_K": 40, "Q4_0": 42, "Q4_1": 43,
    "Q3_K_M": 50, "Q3_K_S": 51, "Q3_K_L": 52,
    "Q2_K": 60, "Q2_K_S": 61,
    "IQ4_XS": 44, "IQ4_NL": 45,
    "IQ3_M": 53, "IQ3_S": 54, "IQ3_XS": 55, "IQ3_XXS": 56,
    "IQ2_M": 62, "IQ2_S": 63, "IQ2_XS": 64, "IQ2_XXS": 65,
    "IQ1_M": 70, "IQ1_S": 71,
}

# Recommended quants for general use
RECOMMENDED_QUANTS = {"Q8_0", "Q6_K", "Q6_K_L", "Q5_K_M", "Q4_K_M"}


def extract_quant_type(filename: str) -> Optional[str]:
    """Extract quantization type from a GGUF filename."""
    # Match common patterns: Q8_0, Q4_K_M, IQ4_XS, UD-Q8_K_XL, BF16, F16, F32
    match = re.search(
        r"(?:UD-)?((?:I?Q\d+_(?:K_(?:XL|XXS|XS|[A-Z]+)|[A-Z0-9]+|[0-9]))|(?:B?F(?:16|32)))",
        filename,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).upper()
    return None


def suggest_gguf_repo(repo: str) -> Optional[str]:
    """Suggest a GGUF variant repo name from a base model repo.

    Heuristic: if the repo doesn't end with -GGUF, suggest common
    GGUF publishers.
    """
    if repo.lower().endswith("-gguf"):
        return None

    owner, name = repo.split("/", 1) if "/" in repo else ("", repo)

    # Common GGUF publishers
    suggestions = [
        f"{owner}/{name}-GGUF",
        f"bartowski/{name}-GGUF",
        f"unsloth/{name}-GGUF",
    ]
    return suggestions[0]
