"""CodeGen model wrappers for Java and C# generation."""

from __future__ import annotations

import re
from typing import Optional


class CodeGenGenerator:
    """Shared CodeGen-350M-multi generator."""

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.95,
        num_beams: int = 1,
    ) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with __import__("torch").no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature,
                top_p=top_p,
                num_beams=num_beams,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return _extract_generated_code(text, prompt)


def build_java_prompt(nl_description: str) -> str:
    return (
        "# Generate Java code for the following problem.\n"
        f"# Problem: {nl_description}\n"
        "public class Solution {\n"
    )


def build_csharp_prompt(java_code: str, nl_description: str) -> str:
    return (
        "# Translate the Java solution below into equivalent C# code.\n"
        f"# Problem: {nl_description}\n"
        "# Java:\n"
        f"{java_code}\n"
        "# C#:\n"
        "using System;\n"
    )


def generate_java(
    generator: CodeGenGenerator,
    nl_description: str,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.95,
    num_beams: int = 1,
) -> str:
    prompt = build_java_prompt(nl_description)
    return generator.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        num_beams=num_beams,
    )


def generate_csharp(
    generator: CodeGenGenerator,
    java_code: str,
    nl_description: str,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.95,
    num_beams: int = 1,
) -> str:
    prompt = build_csharp_prompt(java_code, nl_description)
    return generator.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        num_beams=num_beams,
    )


def _extract_generated_code(full_text: str, prompt: str) -> str:
    """Strip prompt prefix and isolate generated code block."""
    text = full_text
    if text.startswith(prompt):
        text = text[len(prompt) :]

    # Remove trailing natural-language commentary.
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and "Problem:" not in stripped:
            continue
        if re.match(r"^(Note:|Explanation:|Here)", stripped, re.I):
            break
        lines.append(line)

    code = "\n".join(lines).strip()
    return code if code else text.strip()
