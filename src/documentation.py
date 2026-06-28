"""Documentation generators for Java (Javadoc) and C# (XML docs)."""

from __future__ import annotations

import re
from typing import List


def generate_java_documentation(java_code: str, nl_description: str) -> str:
    """Attach Javadoc-style comments to public methods/classes."""
    lines = java_code.splitlines()
    documented: List[str] = []
    class_doc_added = False

    for line in lines:
        stripped = line.strip()
        if not class_doc_added and stripped.startswith("public class"):
            documented.extend(_javadoc_block(nl_description, indent=""))
            class_doc_added = True
        if re.search(r"public\s+[\w<>\[\]]+\s+\w+\s*\(", stripped):
            indent = re.match(r"^(\s*)", line).group(1)
            documented.extend(_javadoc_block(_method_summary(stripped, nl_description), indent))
        documented.append(line)

    header = (
        "/**\n"
        " * Auto-generated Java solution.\n"
        f" * Requirement: {nl_description}\n"
        " */\n"
    )
    return header + "\n".join(documented)


def generate_csharp_documentation(csharp_code: str, nl_description: str) -> str:
    """Attach XML documentation comments for C# members."""
    lines = csharp_code.splitlines()
    documented: List[str] = []
    class_doc_added = False

    for line in lines:
        stripped = line.strip()
        if not class_doc_added and re.search(r"\bclass\s+\w+", stripped):
            documented.extend(_xmldoc_block(nl_description, indent=""))
            class_doc_added = True
        if re.search(r"public\s+[\w<>\[\]]+\s+\w+\s*\(", stripped):
            indent = re.match(r"^(\s*)", line).group(1)
            documented.extend(_xmldoc_block(_method_summary(stripped, nl_description), indent))
        documented.append(line)

    header = (
        "/// <summary>\n"
        "/// Auto-generated C# solution.\n"
        f"/// Requirement: {nl_description}\n"
        "/// </summary>\n"
    )
    return header + "\n".join(documented)


def _method_summary(signature: str, nl_description: str) -> str:
    match = re.search(r"(\w+)\s*\(", signature)
    method_name = match.group(1) if match else "method"
    return f"Implements `{method_name}` for: {nl_description}"


def _javadoc_block(text: str, indent: str = "") -> List[str]:
    wrapped = _wrap_text(text, width=90)
    block = [f"{indent}/**"]
    for sentence in wrapped:
        block.append(f"{indent} * {sentence}")
    block.append(f"{indent} */")
    return block


def _xmldoc_block(text: str, indent: str = "") -> List[str]:
    wrapped = _wrap_text(text, width=90)
    block = [f"{indent}/// <summary>"]
    for sentence in wrapped:
        block.append(f"{indent}/// {sentence}")
    block.append(f"{indent}/// </summary>")
    return block


def _wrap_text(text: str, width: int = 90) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines
