"""
CLI entry point for model-scout.

Provides a formatted terminal interface for model information lookup.
"""

import argparse
import sys
from typing import Dict, List, Optional

from . import __version__
from . import fetcher


def format_size(size_bytes: int) -> str:
    """Format byte size into human-readable form."""
    if size_bytes >= 1e12:
        return f"{size_bytes / 1e12:.1f} TB"
    if size_bytes >= 1e9:
        return f"{size_bytes / 1e9:.1f} GB"
    if size_bytes >= 1e6:
        return f"{size_bytes / 1e6:.1f} MB"
    if size_bytes >= 1e3:
        return f"{size_bytes / 1e3:.1f} KB"
    return f"{size_bytes} B"


def truncate(text: str, max_len: int = 120) -> str:
    """Truncate text with ellipsis if too long."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def wrap_text(text: str, width: int = 70, indent: int = 0) -> str:
    """Wrap text to a given width with optional indentation for continuation lines."""
    lines = text.split("\n")
    result = []
    prefix = " " * indent

    for line in lines:
        if len(line) <= width:
            result.append(line)
            continue

        words = line.split()
        current = ""
        first = True
        for word in words:
            test = f"{current} {word}" if current else word
            if len(test) <= width:
                current = test
            else:
                result.append(current)
                current = f"{prefix}{word}" if not first else word
            first = False
        if current:
            result.append(current)

    return "\n".join(result)


# -- Box drawing helpers --

def box_line(label: str, value: str, label_width: int = 16) -> str:
    """Format a single label: value line for the info box."""
    return f"  {label:<{label_width}} {value}"


def print_box(title: str, lines: List[str]) -> None:
    """Print a box with a title and content lines."""
    # Calculate box width
    content_width = max(len(title) + 4, *(len(line) for line in lines if line), 40)
    box_width = content_width + 2

    print(f"\n\u256d\u2500 {title} \u2500" + "\u2500" * max(0, box_width - len(title) - 4) + "\u256e")
    for line in lines:
        if line == "---":
            print(f"\u2502{' ' * box_width}\u2502")
        else:
            padding = box_width - len(line)
            print(f"\u2502{line}{' ' * max(0, padding)}\u2502")
    print(f"\u2570" + "\u2500" * box_width + "\u256f")


def cmd_info(repo: str, files: bool = False) -> int:
    """Main info command -- scout a model and display results."""
    if files:
        return cmd_files(repo)

    try:
        result = fetcher.scout_model(repo)
    except fetcher.RepoNotFoundError:
        print(f"Error: Repository '{repo}' not found on HuggingFace.", file=sys.stderr)
        return 1
    except fetcher.GatedRepoError:
        print(
            f"Error: '{repo}' is a gated model. Set HF_TOKEN environment variable to access it.",
            file=sys.stderr,
        )
        return 1
    except fetcher.RateLimitError:
        print("Error: Rate limited by HuggingFace. Try again in a few minutes.", file=sys.stderr)
        return 1
    except fetcher.HFError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    lines = []

    # Type
    lines.append(box_line("Type:", result["model_type"]))

    # Architecture
    if result["architecture"]:
        lines.append(box_line("Architecture:", result["architecture"]))

    # Parameters
    if result["parameters"]:
        lines.append(box_line("Parameters:", result["parameters"]))

    # Context length
    if result["context_length"]:
        lines.append(box_line("Context Length:", f"{result['context_length']:,}"))

    # License
    if result["license"]:
        lines.append(box_line("License:", result["license"]))

    # System prompt
    lines.append("---")
    if result["system_prompt"]:
        prompt = result["system_prompt"]
        # Show first few lines, truncated
        prompt_lines = prompt.split("\n")
        first_line = truncate(prompt_lines[0], 60)
        if len(prompt_lines) > 1:
            first_line += f"  (+{len(prompt_lines) - 1} lines)"
        lines.append(box_line("System Prompt:", f'"{first_line}"'))

        # Show additional lines if they exist (up to 3 more)
        for extra_line in prompt_lines[1:4]:
            lines.append(box_line("", f' {truncate(extra_line, 58)}'))
        if len(prompt_lines) > 4:
            lines.append(box_line("", f" ... ({len(prompt_lines) - 4} more lines)"))
    else:
        lines.append(box_line("System Prompt:", "(none found)"))

    # Sampling parameters
    if result["sampling_params"]:
        lines.append("---")
        params_str = ", ".join(
            f"{k}={v}" for k, v in result["sampling_params"].items()
        )
        lines.append(box_line("Sampling:", params_str))

    # Special flags
    lines.append("---")
    if result["special_flags"]:
        flags_str = " ".join(result["special_flags"])
        lines.append(box_line("Special Flags:", flags_str))
    else:
        lines.append(box_line("Special Flags:", "(none)"))

    # GGUF info
    if result["is_gguf_repo"]:
        lines.append(box_line("GGUF Files:", "Yes (use --files to list)"))
    elif result["gguf_suggestion"]:
        lines.append(box_line("GGUF Variants:", f"See {result['gguf_suggestion']}"))

    print_box(result["repo"], lines)
    return 0


def cmd_files(repo: str) -> int:
    """List GGUF files in a repository."""
    try:
        files = fetcher.list_gguf_files(repo)
    except fetcher.RepoNotFoundError:
        print(f"Error: Repository '{repo}' not found on HuggingFace.", file=sys.stderr)
        return 1
    except fetcher.GatedRepoError:
        print(
            f"Error: '{repo}' is a gated model. Set HF_TOKEN environment variable to access it.",
            file=sys.stderr,
        )
        return 1
    except fetcher.RateLimitError:
        print("Error: Rate limited by HuggingFace. Try again in a few minutes.", file=sys.stderr)
        return 1
    except fetcher.HFError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not files:
        print(f"No GGUF files found in {repo}.")
        return 0

    from . import detector

    print(f"\nAvailable GGUF files in {repo}:\n")

    # Table header
    name_width = max(len(f["path"]) for f in files)
    name_width = max(name_width, 4)  # min width for "File"
    size_width = 10
    quant_width = 12

    header = f"  {'File':<{name_width}}  {'Size':>{size_width}}  {'Quant':<{quant_width}}"
    print(header)
    print(f"  {'-' * name_width}  {'-' * size_width}  {'-' * quant_width}")

    for f in files:
        path = f["path"]
        size = format_size(f["size"]) if f["size"] else "?"
        quant = f["quant"] or "-"

        # Mark recommended quants
        marker = ""
        if quant in detector.RECOMMENDED_QUANTS:
            marker = " *"

        print(f"  {path:<{name_width}}  {size:>{size_width}}  {quant:<{quant_width}}{marker}")

    print(f"\n  * = recommended quantization\n")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="model-scout",
        description="Fetch and display HuggingFace model information at a glance.",
    )
    parser.add_argument(
        "repo",
        help="HuggingFace model repository (e.g., Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--files",
        action="store_true",
        help="List GGUF files in the repository with sizes and quantization types",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"model-scout {__version__}",
    )

    args = parser.parse_args(argv)

    return cmd_info(args.repo, files=args.files)


def cli_main() -> None:
    """Entry point for console_scripts."""
    sys.exit(main())


if __name__ == "__main__":
    cli_main()
