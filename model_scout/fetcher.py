"""
HuggingFace API client for model-scout.

Handles all HTTP communication with the HuggingFace API,
including authentication, error handling, and data extraction.
"""

import os
from typing import Dict, List, Optional, Tuple

import requests

from . import detector

# Timeout for all API requests (seconds)
REQUEST_TIMEOUT = 15

# HuggingFace API base URL
HF_API = "https://huggingface.co/api/models"
HF_RAW = "https://huggingface.co"


class HFError(Exception):
    """Base exception for HuggingFace API errors."""
    pass


class RepoNotFoundError(HFError):
    """Repository does not exist or is not accessible."""
    pass


class GatedRepoError(HFError):
    """Repository requires access approval."""
    pass


class RateLimitError(HFError):
    """API rate limit exceeded."""
    pass


def _headers() -> Dict[str, str]:
    """Build auth headers if HF_TOKEN is set."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _get(url: str, timeout: int = REQUEST_TIMEOUT, **kwargs) -> requests.Response:
    """Make a GET request with standard headers and error handling."""
    try:
        r = requests.get(url, headers=_headers(), timeout=timeout, **kwargs)
    except requests.ConnectionError:
        raise HFError("Connection failed. Check your internet connection.")
    except requests.Timeout:
        raise HFError(f"Request timed out after {timeout}s.")

    if r.status_code == 404:
        raise RepoNotFoundError(f"Repository not found: {url}")
    if r.status_code == 403:
        raise GatedRepoError("This is a gated model. Set HF_TOKEN to access it.")
    if r.status_code == 429:
        raise RateLimitError("Rate limited by HuggingFace. Try again later.")
    if r.status_code >= 400:
        raise HFError(f"API error {r.status_code}: {r.text[:200]}")

    return r


def fetch_model_info(repo: str) -> Dict:
    """Fetch model info from HuggingFace API.

    Returns the full model info dict including cardData, tags,
    siblings (files), license, etc.
    """
    r = _get(f"{HF_API}/{repo}")
    return r.json()


def fetch_readme(repo: str) -> Optional[str]:
    """Fetch the raw README.md / model card content."""
    try:
        r = _get(f"{HF_RAW}/{repo}/raw/main/README.md")
        return r.text
    except HFError:
        return None


def fetch_config(repo: str, filename: str = "config.json") -> Optional[Dict]:
    """Fetch config.json (or another JSON file) from a repo.

    Falls back to the base model's config if the repo doesn't have one.
    """
    try:
        r = _get(f"{HF_RAW}/{repo}/raw/main/{filename}")
        return r.json()
    except (HFError, ValueError):
        pass

    # Try base model
    try:
        info = fetch_model_info(repo)
        base = info.get("cardData", {}).get("base_model")
        if isinstance(base, list) and base:
            base = base[0]
        if isinstance(base, str) and base:
            try:
                r = _get(f"{HF_RAW}/{base}/raw/main/{filename}")
                return r.json()
            except (HFError, ValueError):
                pass
    except HFError:
        pass

    return None


def fetch_tokenizer_config(repo: str) -> Optional[Dict]:
    """Fetch tokenizer_config.json from a repo, with base model fallback."""
    return fetch_config(repo, "tokenizer_config.json")


def fetch_repo_tree(repo: str) -> List[Dict]:
    """Fetch the file tree for a repo."""
    try:
        r = _get(
            f"{HF_API}/{repo}/tree/main",
            params={"recursive": "true"},
        )
        return r.json()
    except HFError:
        return []


def list_gguf_files(repo: str) -> List[Dict]:
    """List all GGUF files in a repo with sizes and quant types.

    Returns list of dicts:
    [{"path": "file.gguf", "size": 12345, "quant": "Q8_0"}, ...]
    """
    entries = fetch_repo_tree(repo)
    results = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path", "")
        if not path.lower().endswith(".gguf"):
            continue

        # Get size from LFS metadata or direct
        lfs = entry.get("lfs", {})
        size = lfs.get("size", entry.get("size", 0)) if lfs else entry.get("size", 0)

        quant = detector.extract_quant_type(path)

        results.append({
            "path": path,
            "size": size,
            "quant": quant,
        })

    return sorted(results, key=lambda x: x.get("size", 0), reverse=True)


def check_repo_exists(repo: str) -> bool:
    """Check if a repo exists on HuggingFace."""
    try:
        _get(f"{HF_API}/{repo}")
        return True
    except HFError:
        return False


def scout_model(repo: str) -> Dict:
    """Perform a full model scout -- gather all available information.

    Returns a dict with all extracted model information.
    """
    # Fetch model info (required -- raises on failure)
    info = fetch_model_info(repo)

    # Extract basic metadata
    card_data = info.get("cardData", {}) or {}
    tags = info.get("tags", []) or []
    license_info = card_data.get("license") or _extract_license_from_tags(tags)

    # Fetch README for system prompt and sampling params
    readme = fetch_readme(repo)

    # Detect model type from repo name + card text
    card_text = ""
    if readme:
        # Use first ~2000 chars for type detection to avoid false positives
        card_text = readme[:2000]
    model_type = detector.detect_model_type(repo, card_text)

    # Extract model size from repo name
    repo_name = repo.split("/")[-1] if "/" in repo else repo
    model_size = detector.extract_model_size(repo_name)

    # Fetch config.json for architecture and context
    config = fetch_config(repo)
    architecture = None
    context_length = None
    parameters = None

    if config:
        architecture = detector.extract_architecture(config)
        context_length = detector.extract_context_length(config)
        parameters = detector.extract_parameters(config)

    # GGUF metadata context length (preferred if available)
    gguf_meta = info.get("gguf")
    if isinstance(gguf_meta, dict):
        ctx = gguf_meta.get("context_length")
        if isinstance(ctx, int) and ctx >= 512:
            context_length = ctx

    # If no parameter count from config, use size from name
    if not parameters and model_size:
        parameters = model_size

    # Also check safetensors metadata for param count
    if not parameters:
        st = info.get("safetensors")
        if isinstance(st, dict):
            total = st.get("total")
            if isinstance(total, (int, float)) and total > 0:
                parameters = detector._format_params(total)

    # Fetch tokenizer config for system prompt
    tokenizer_config = fetch_tokenizer_config(repo)

    # Extract system prompt
    system_prompt = detector.extract_system_prompt(readme or "", tokenizer_config)

    # Extract sampling parameters
    sampling_params = detector.extract_sampling_params(readme or "")

    # Detect special flags
    special_flags = detector.detect_special_flags(repo, model_type)

    # Check for GGUF files in this repo
    is_gguf_repo = any(
        s.get("rfilename", "").endswith(".gguf")
        for s in info.get("siblings", [])
        if isinstance(s, dict)
    )

    # Suggest GGUF repo if this isn't one
    gguf_suggestion = None
    if not is_gguf_repo:
        gguf_suggestion = detector.suggest_gguf_repo(repo)

    return {
        "repo": repo,
        "model_type": model_type,
        "architecture": architecture,
        "parameters": parameters,
        "context_length": context_length,
        "license": license_info,
        "system_prompt": system_prompt,
        "sampling_params": sampling_params,
        "special_flags": special_flags,
        "is_gguf_repo": is_gguf_repo,
        "gguf_suggestion": gguf_suggestion,
        "tags": tags,
    }


def _extract_license_from_tags(tags: List[str]) -> Optional[str]:
    """Extract license from model tags if not in cardData."""
    license_prefixes = ("license:", "license-")
    for tag in tags:
        for prefix in license_prefixes:
            if tag.startswith(prefix):
                return tag[len(prefix):]
    return None
