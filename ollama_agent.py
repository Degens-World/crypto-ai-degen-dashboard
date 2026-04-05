#!/usr/bin/env python3
"""
Ollama-powered agentic executor.
"""

import argparse
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command. Returns combined stdout and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or overwrite a file on disk with the given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk and return its text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "append_task_row",
            "description": "Append a markdown heartbeat row to a task log file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Markdown task log path"},
                    "timestamp": {"type": "string", "description": "ISO or readable timestamp"},
                    "task": {"type": "string", "description": "Task cell value, for example IDEA: project-name"},
                    "notes": {"type": "string", "description": "Notes cell value"},
                },
                "required": ["path", "task", "notes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_publish",
            "description": "Initialize or repair a standalone git repo in a project directory, push it to the requested GitHub owner/project, and verify the repo exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string", "description": "Absolute or relative project directory"},
                    "repo_owner": {"type": "string", "description": "GitHub owner or organization"},
                    "project_name": {"type": "string", "description": "Repository name"},
                    "visibility": {"type": "string", "description": "public or private"},
                },
                "required": ["project_dir", "repo_owner", "project_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "deploy_static_site",
            "description": "Deploy a static project via AgentDomains or Vercel CLI, verify the production URL, and set the GitHub homepage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string", "description": "Absolute or relative project directory"},
                    "repo_owner": {"type": "string", "description": "GitHub owner or organization"},
                    "project_name": {"type": "string", "description": "Repository name"},
                    "repo_url": {"type": "string", "description": "Full GitHub repository URL"},
                    "token_file": {"type": "string", "description": "Path to a Vercel token file"},
                    "deploy_api_url": {"type": "string", "description": "AgentDomains deploy API URL"},
                    "deploy_api_token": {"type": "string", "description": "AgentDomains bearer token"},
                },
                "required": ["project_dir", "repo_owner", "project_name", "repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Signal that the task is fully complete.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Summary of what was accomplished"},
                },
                "required": ["summary"],
            },
        },
    },
]


def _run_command(args: list[str], cwd: str | None = None, timeout: int = 120) -> tuple[int, str]:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=cwd,
        )
        output = ((result.stdout or "") + (result.stderr or "")).strip()
        return result.returncode, output
    except subprocess.TimeoutExpired:
        return 124, f"[command timed out after {timeout}s]"
    except Exception as exc:
        return 1, f"[command error: {exc}]"


def _http_ok(url: str, timeout: int = 20) -> bool:
    if not url:
        return False
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "heartbeat-ollama-agent/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 400
    except Exception:
        return False


def _read_last_vercel_token(path: str) -> str:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except Exception:
        return ""
    for line in reversed(lines):
        candidate = line.strip()
        if candidate.startswith("vcp_"):
            return candidate
    return ""


def _extract_vercel_url(text: str) -> str:
    matches = re.findall(r"https://[A-Za-z0-9._-]+\.vercel\.app", text or "")
    return matches[-1] if matches else ""


def _normalize_timestamp(value: str = "") -> str:
    candidate = (value or "").strip()
    if candidate:
        return candidate
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def tool_bash(command: str) -> str:
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        out = (result.stdout or "") + (result.stderr or "")
        return out.strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return "[bash timed out after 120s]"
    except Exception as exc:
        return f"[bash error: {exc}]"


def tool_write_file(path: str, content: str) -> str:
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Written {len(content)} chars to {path}"
    except Exception as exc:
        return f"[write_file error: {exc}]"


def tool_read_file(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception as exc:
        return f"[read_file error: {exc}]"


def tool_append_task_row(path: str, task: str, notes: str, timestamp: str = "") -> str:
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        row = f"| {_normalize_timestamp(timestamp)} | {task.strip()} | {notes.strip()} |"
        existing = target.read_text(encoding="utf-8") if target.exists() else ""
        if row not in existing.splitlines():
            prefix = "" if not existing or existing.endswith("\n") else "\n"
            target.write_text(existing + prefix + row + "\n", encoding="utf-8")
        return row
    except Exception as exc:
        return f"[append_task_row error: {exc}]"


def tool_git_publish(project_dir: str, repo_owner: str, project_name: str, visibility: str = "public") -> str:
    target = Path(project_dir).resolve()
    if not target.exists():
        return f"[git_publish error: missing project directory {target}]"

    repo_slug = f"{repo_owner}/{project_name}"
    repo_url = f"https://github.com/{repo_slug}"
    remote_url = repo_url + ".git"

    if not (target / ".git").exists():
        rc, out = _run_command(["git", "init", "-b", "main"], cwd=str(target))
        if rc != 0:
            return f"[git_publish error: git init failed] {out}"

    _run_command(["git", "checkout", "-B", "main"], cwd=str(target))
    rc, out = _run_command(["git", "remote", "get-url", "origin"], cwd=str(target))
    if rc == 0:
        rc, out = _run_command(["git", "remote", "set-url", "origin", remote_url], cwd=str(target))
    else:
        rc, out = _run_command(["git", "remote", "add", "origin", remote_url], cwd=str(target))
    if rc != 0:
        return f"[git_publish error: origin remote setup failed] {out}"

    _run_command(["git", "add", "-A"], cwd=str(target))
    rc_head, _ = _run_command(["git", "rev-parse", "--verify", "HEAD"], cwd=str(target))
    rc_status, status_out = _run_command(["git", "status", "--porcelain"], cwd=str(target))
    if rc_status != 0:
        return f"[git_publish error: git status failed] {status_out}"
    if status_out.strip() or rc_head != 0:
        rc_commit, commit_out = _run_command(
            ["git", "commit", "-m", "Autonomous update"],
            cwd=str(target),
            timeout=180,
        )
        if rc_commit != 0 and "nothing to commit" not in commit_out.lower():
            return f"[git_publish error: git commit failed] {commit_out}"

    rc_repo, _ = _run_command(["gh", "repo", "view", repo_slug, "--json", "nameWithOwner"], cwd=str(target), timeout=60)
    if rc_repo != 0:
        rc_create, create_out = _run_command(
            ["gh", "repo", "create", repo_slug, f"--{visibility}"],
            cwd=str(target),
            timeout=300,
        )
        if rc_create != 0 and "already exists" not in create_out.lower():
            return f"[git_publish error: gh repo create failed] {create_out}"
    rc_push, push_out = _run_command(["git", "push", "-u", "origin", "main"], cwd=str(target), timeout=300)
    if rc_push != 0:
        return f"[git_publish error: git push failed] {push_out}"

    rc_verify, verify_out = _run_command(["gh", "repo", "view", repo_slug, "--json", "nameWithOwner,url"], cwd=str(target), timeout=60)
    if rc_verify != 0:
        return f"[git_publish error: verification failed] {verify_out}"
    return repo_url


def tool_deploy_static_site(
    project_dir: str,
    repo_owner: str,
    project_name: str,
    repo_url: str,
    token_file: str = "",
    deploy_api_url: str = "",
    deploy_api_token: str = "",
) -> str:
    target = Path(project_dir).resolve()
    if not target.exists():
        return f"[deploy_static_site error: missing project directory {target}]"

    final_url = ""
    reasons: list[str] = []
    vercel_token = _read_last_vercel_token(token_file) if token_file else ""

    if deploy_api_url and deploy_api_token:
        try:
            payload = json.dumps({"action": "deploy-repo", "repoUrl": repo_url}).encode()
            req = urllib.request.Request(
                deploy_api_url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {deploy_api_token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                deploy_payload = json.loads(resp.read().decode() or "{}")
            project_id = str(deploy_payload.get("projectId", "")).strip()
            if project_id and vercel_token:
                domain_req = urllib.request.Request(
                    f"https://api.vercel.com/v9/projects/{project_id}/domains",
                    headers={"Authorization": f"Bearer {vercel_token}"},
                    method="GET",
                )
                with urllib.request.urlopen(domain_req, timeout=60) as resp:
                    domain_payload = json.loads(resp.read().decode() or "{}")
                domains = domain_payload.get("domains") or []
                if domains and domains[0].get("name"):
                    candidate = f"https://{domains[0]['name']}"
                    if _http_ok(candidate):
                        final_url = candidate
            if not final_url:
                candidate = _extract_vercel_url(json.dumps(deploy_payload))
                if _http_ok(candidate):
                    final_url = candidate
        except Exception as exc:
            reasons.append(f"agent-api failed: {exc}")

    if not final_url:
        command = ["npx", "vercel", "deploy", "--prod", "--yes"]
        if vercel_token:
            command.extend(["--token", vercel_token])
        rc_cli, cli_out = _run_command(command, cwd=str(target), timeout=900)
        if rc_cli == 0:
            candidate = _extract_vercel_url(cli_out)
            if _http_ok(candidate):
                final_url = candidate
            elif candidate:
                reasons.append(f"vercel url did not verify: {candidate}")
            else:
                reasons.append("vercel cli returned no vercel.app url")
        else:
            reasons.append(cli_out or "vercel cli deploy failed")

    if not final_url:
        return f"[deploy blocked: {'; '.join(reason for reason in reasons if reason) or 'no verified deploy url'}]"

    repo_slug = f"{repo_owner}/{project_name}"
    rc_edit, edit_out = _run_command(["gh", "repo", "edit", repo_slug, "--homepage", final_url], cwd=str(target), timeout=60)
    if rc_edit != 0:
        return f"[deploy_static_site error: gh repo edit failed] {edit_out}"
    return final_url


def dispatch_tool(name: str, args: dict) -> str:
    if name == "bash":
        return tool_bash(args.get("command", ""))
    if name == "write_file":
        return tool_write_file(args.get("path", ""), args.get("content", ""))
    if name == "read_file":
        return tool_read_file(args.get("path", ""))
    if name == "append_task_row":
        return tool_append_task_row(
            args.get("path", ""),
            args.get("task", ""),
            args.get("notes", ""),
            args.get("timestamp", ""),
        )
    if name == "git_publish":
        return tool_git_publish(
            args.get("project_dir", ""),
            args.get("repo_owner", ""),
            args.get("project_name", ""),
            args.get("visibility", "public"),
        )
    if name == "deploy_static_site":
        return tool_deploy_static_site(
            args.get("project_dir", ""),
            args.get("repo_owner", ""),
            args.get("project_name", ""),
            args.get("repo_url", ""),
            args.get("token_file", ""),
            args.get("deploy_api_url", ""),
            args.get("deploy_api_token", ""),
        )
    if name == "done":
        return args.get("summary", "Done.")
    return f"[unknown tool: {name}]"


def ollama_chat(messages: list, model: str, url: str, timeout: int) -> dict:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "stream": False,
        }
    ).encode()

    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def extract_tool_calls_from_text(content: str) -> list[dict]:
    """Recover tool calls when the model prints JSON instead of using tool_calls."""
    recovered: list[dict] = []
    candidates = re.findall(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
    candidates.extend(re.findall(r'(\{[\s\S]*?"name"\s*:\s*".+?"[\s\S]*?\})', content, re.DOTALL))

    seen = set()
    for candidate in candidates:
        candidate = candidate.strip()
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if "name" not in parsed:
            continue
        args = parsed.get("parameters", parsed.get("arguments", {}))
        recovered.append({"function": {"name": parsed["name"], "arguments": args}})

    for name, body in re.findall(r"<function=([A-Za-z0-9_]+)>\s*([\s\S]*?)</function>", content, re.DOTALL):
        args = {}
        for param_name, value in re.findall(r"<parameter=([A-Za-z0-9_]+)>\s*([\s\S]*?)\s*</parameter>", body, re.DOTALL):
            args[param_name] = value.strip()
        recovered.append({"function": {"name": name, "arguments": args}})

    return recovered


def run_agent(
    prompt: str,
    model: str = "gemma4",
    url: str = "http://localhost:11434",
    timeout: int = 120,
    max_iters: int = 40,
) -> str:
    messages = [
        {
            "role": "system",
            "content": (
            "You are an autonomous build agent. You have access to bash, write_file, "
            "read_file, append_task_row, git_publish, deploy_static_site, and done tools. "
            "Complete the task fully, create all files, run all git and deployment commands, "
            "and call done() with a summary when finished. "
            "Never stop early. If a command fails, adapt and retry. "
            "Do not describe tool calls in prose. Call tools directly. "
            "Prefer append_task_row instead of shell echo for heartbeat logs. "
            "Prefer git_publish for PUSH steps and deploy_static_site for DEPLOY steps. "
            "The requested GitHub owner in the prompt is authoritative."
        ),
    },
        {"role": "user", "content": prompt},
    ]

    for iteration in range(max_iters):
        try:
            response = ollama_chat(messages, model, url, timeout)
        except Exception as exc:
            return f"[ollama error on iteration {iteration}: {exc}]"

        msg = response.get("message", {})
        tool_calls = msg.get("tool_calls", [])
        content = msg.get("content", "")

        messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})

        if not tool_calls and content:
            tool_calls = extract_tool_calls_from_text(content)

        if not tool_calls:
            return content or f"(agent finished with no output. raw msg: {msg})"

        tool_results = []
        for call in tool_calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}

            result = dispatch_tool(name, args)
            print(f"  [tool:{name}] {str(args)[:80]} -> {result[:120]}", file=sys.stderr)
            tool_results.append({"role": "tool", "content": result})

            if name == "done":
                return result

        messages.extend(tool_results)

    return f"[agent hit max iterations ({max_iters}) without calling done()]"


def main():
    parser = argparse.ArgumentParser(description="Ollama agentic executor")
    parser.add_argument("prompt", nargs="?", default="", help="Task prompt")
    parser.add_argument("--model", default="gemma4", help="Ollama model")
    parser.add_argument("--url", default="http://localhost:11434", help="Ollama base URL")
    parser.add_argument("--timeout", type=int, default=120, help="Seconds per LLM call")
    parser.add_argument("--max-iters", type=int, default=40, help="Max tool-use iterations")
    args = parser.parse_args()

    prompt = args.prompt or sys.stdin.read().strip()
    if not prompt:
        print("Error: no prompt provided", file=sys.stderr)
        sys.exit(1)

    result = run_agent(
        prompt,
        model=args.model,
        url=args.url,
        timeout=args.timeout,
        max_iters=args.max_iters,
    )
    print(result)


if __name__ == "__main__":
    main()
