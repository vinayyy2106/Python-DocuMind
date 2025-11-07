import json, os, re
from openai import OpenAI
from dotenv import load_dotenv
from app.core.agent_tools import available_tools
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

client = OpenAI()

SYSTEM_PROMPT = """
You are DocuMind — an AI assistant specialized in understanding, summarizing,
and extracting insights from uploaded documents.

Work strictly in the following steps:
START → PLAN → TOOL → OBSERVE → OUTPUT

Rules:
- Output only valid JSON for each step.
- Use only the available tools listed below.
- Only one step per response.

Available tools:
- rag_tool_fn(query:str): Answer questions from the uploaded document.
- summarizer_tool_fn(summary_type:str): Summarize the uploaded document.
- extractor_tool_fn(extraction_spec:str): Extract names, dates, or amounts from the uploaded document.
"""

class AgentStep(BaseModel):
    step: str = Field(..., description="START | PLAN | TOOL | OBSERVE | OUTPUT")
    content: Optional[str] = None
    tool: Optional[str] = None
    input: Optional[str] = None


def parse_tool_string(tool_str: str):
    """Handle tool strings like summarizer_tool_fn(summary_type:'default')"""
    if not tool_str:
        return None, {}

    match = re.match(r"(\w+)\((.*)\)", tool_str)
    if not match:
        return tool_str.strip(), {}

    tool_name = match.group(1).strip()
    args_str = match.group(2).strip()

    args = {}
    if args_str:
        pairs = re.findall(r"(\w+)\s*:\s*['\"]([^'\"]+)['\"]", args_str)
        for key, value in pairs:
            args[key] = value

    return tool_name, args


def run_agent_conversation(user_query: str):
    """Main reasoning loop for DocuMind"""
    message_history = [{"role": "system", "content": SYSTEM_PROMPT}]
    message_history.append({"role": "user", "content": user_query})

    for step in range(20):  # limit to prevent infinite loops
        response = client.chat.completions.parse(
            model=LLM_MODEL,
            response_format=AgentStep,
            messages=message_history,
        )
        parsed = response.choices[0].message.parsed
        print(f"[{step}] Step: {parsed.step}, Tool: {parsed.tool}, Input: {parsed.input}")

        # START
        if parsed.step == "START":
            message_history.append({
                "role": "assistant",
                "content": json.dumps({"step": "START", "content": parsed.content}),
            })
            continue

        # PLAN
        if parsed.step == "PLAN":
            message_history.append({
                "role": "assistant",
                "content": json.dumps({"step": "PLAN", "content": parsed.content}),
            })
            continue

        # TOOL
        if parsed.step == "TOOL":
            tool_name, args = parse_tool_string(parsed.tool)
            tool_fn = available_tools.get(tool_name)
            if not tool_fn:
                observation = f"Tool '{tool_name}' not found."
            else:
                try:
                    if isinstance(parsed.input, dict) and parsed.input:
                        observation = tool_fn(**parsed.input)
                    elif args:
                        observation = tool_fn(**args)
                    elif isinstance(parsed.input, str) and parsed.input.strip():
                        observation = tool_fn(parsed.input)
                    else:
                        observation = tool_fn()
                except Exception as e:
                    observation = f"Error using {tool_name}: {str(e)}"

            message_history.append({
                "role": "developer",
                "content": json.dumps({
                    "step": "OBSERVE",
                    "tool": tool_name,
                    "input": parsed.input or args,
                    "output": observation
                }),
            })
            continue

        if parsed.step == "OUTPUT":
            print("✅ Final Output:", parsed.content)
            return parsed.content
    return "Agent could not reach a final conclusion for this query."
