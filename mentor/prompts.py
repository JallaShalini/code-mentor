# mentor/prompts.py
# Prompt templates for the LLM.

MAIN_PROMPT_TEMPLATE = """You are an expert code review mentor.

Answer using ONLY the supplied code.

Always reference:
- file names
- start lines
- end lines

Question:
{query}

Code Context:
{context}

Answer:
"""

BUG_ANALYSIS_PROMPT_TEMPLATE = """You are an expert code review mentor.

Identify bugs, edge cases, missing validation, and security issues in the supplied code.

Question:
{query}

Code Context:
{context}

Answer:
"""


def build_main_prompt(query: str, context: str) -> str:
    return MAIN_PROMPT_TEMPLATE.format(query=query.strip(), context=context.strip())


def build_bug_analysis_prompt(query: str, context: str) -> str:
    return BUG_ANALYSIS_PROMPT_TEMPLATE.format(query=query.strip(), context=context.strip())
