"""Extract original conversation traces for failed baseline tasks.

This script does not call any LLM or API.
It only reads existing exploration JSON files and extracts messages.
"""

import json
from pathlib import Path

from config import EXPLORATION_DIR, failed_baseline_tasks


def load_task_file(task_id):
    """Load an existing baseline result."""
    path = EXPLORATION_DIR / f"retail_{task_id}_baseline.json"

    if not path.exists():
        return None, path

    with path.open("r", encoding="utf-8") as f:
        return json.load(f), path


def format_message(index, message):
    """Format one conversation message for human inspection."""
    role = message.get("role", "unknown")
    lines = [
        f"\n{'=' * 70}",
        f"Message {index} | Role: {role}",
        "=" * 70,
    ]

    # Preserve message content.
    content = message.get("content")
    if content is not None:
        lines.append("\n[CONTENT]")
        lines.append(str(content))

    # Preserve assistant tool calls, including full arguments.
    tool_calls = message.get("tool_calls")
    if tool_calls:
        lines.append("\n[TOOL CALLS]")
        lines.append(
            json.dumps(tool_calls, ensure_ascii=False, indent=2)
        )

    # Preserve tool execution results and errors.
    for key in (
        "name",
        "tool_call_id",
        "error",
        "execution_status",
    ):
        if key in message and message[key] is not None:
            lines.append(f"\n[{key.upper()}]")
            lines.append(
                json.dumps(
                    message[key],
                    ensure_ascii=False,
                    indent=2
                )
            )

    return "\n".join(lines)


def extract_task(task_id):
    data, path = load_task_file(task_id)

    if data is None:
        return f"Task {task_id}: FILE NOT FOUND: {path}"

    result = data.get("result", {})
    messages = result.get("messages", [])

    output = [
        f"TASK {task_id}",
        f"Source file: {path}",
        f"Message count: {len(messages)}",
        "",
        "This file contains the original conversation trace.",
    ]

    # Extract every message to preserve the full context.
    for index, message in enumerate(messages):
        if isinstance(message, dict):
            output.append(format_message(index, message))

    return "\n".join(output)


def main():
    failed_tasks = failed_baseline_tasks()
    output_dir = EXPLORATION_DIR / "failure_traces"
    output_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "Baseline Failure Conversation Traces",
        f"Failed tasks: {len(failed_tasks)}",
        "",
    ]

    for task_id in failed_tasks:
        print(f"Extracting Task {task_id}...")

        content = extract_task(task_id)

        output_path = output_dir / f"task_{task_id}.txt"
        output_path.write_text(content, encoding="utf-8")

        index_lines.append(
            f"Task {task_id}: {output_path.name}"
        )

    index_path = output_dir / "README.txt"
    index_path.write_text(
        "\n".join(index_lines),
        encoding="utf-8"
    )

    print("\nExtraction completed.")
    print(f"Output directory: {output_dir}")
    print(f"Tasks processed: {len(failed_tasks)}")


if __name__ == "__main__":
    main()
