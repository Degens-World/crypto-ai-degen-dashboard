#!/usr/bin/env python3
"""
Agent Heartbeat MCP server.

Registers recurring pulses that gather optional context, build a prompt,
and hand that prompt to a configured executor such as Claude, Codex, or Ollama.
"""

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone

from mcp.server.fastmcp import FastMCP


mcp = FastMCP(
    "heartbeat",
    instructions=(
        "Agent Heartbeat keeps an AI agent alive and self-directed.\n\n"
        "Typical flow:\n"
        "1. heartbeat_register(name, interval_secs, prompt)\n"
        "2. heartbeat_list()\n"
        "3. heartbeat_peek(heartbeat_id)\n"
        "4. heartbeat_stop(heartbeat_id)\n\n"
        "Each pulse can gather shell context, optionally plan a bounded workflow step, "
        "then hand the resulting prompt to Claude, Codex, Ollama, or a custom command."
    ),
)


SERVER_DIR = pathlib.Path(__file__).parent.resolve()
LOG_FILE = SERVER_DIR / "heartbeat_log.jsonl"
STATE_FILE = SERVER_DIR / "heartbeat_state.json"
LOCAL_TZ = datetime.now().astimezone().tzinfo or timezone.utc

DEFAULT_TASKS_FILE = pathlib.Path(r"C:\agent-domains\heartbeat_tasks.md")
DEFAULT_PROJECT_ROOT = pathlib.Path(r"C:\agent-domains")
DEFAULT_REPO_OWNER = "Degens-World"

_heartbeats: dict[str, dict] = {}
_threads: dict[str, threading.Thread] = {}
_stop_flags: dict[str, threading.Event] = {}
_lock = threading.Lock()


def _load_state():
    if not STATE_FILE.exists():
        return

    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return

    for hid, hb in data.items():
        if hb.get("status") == "running":
            _heartbeats[hid] = hb
            stop_event = threading.Event()
            _stop_flags[hid] = stop_event
            thread = threading.Thread(
                target=_heartbeat_loop,
                args=(hid, stop_event),
                daemon=True,
                name=f"heartbeat-{hid}",
            )
            _threads[hid] = thread
            thread.start()
        else:
            hb["status"] = "stopped"
            _heartbeats[hid] = hb


def _save_state():
    STATE_FILE.write_text(json.dumps(_heartbeats, indent=2, default=str), encoding="utf-8")


def _log(heartbeat_id: str, context: str, prompt_sent: str, result: str):
    entry = {
        "ts": int(time.time()),
        "heartbeat_id": heartbeat_id,
        "context": context[:500] if context else "",
        "prompt": prompt_sent[:300],
        "result": result[:1000],
    }
    with open(LOG_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def _read_text_file(path_str: str) -> str:
    path = pathlib.Path(path_str)
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except Exception:
            continue
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _parse_task_rows(markdown: str) -> list[dict]:
    rows: list[dict] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if "|" not in stripped:
            continue

        for match in re.finditer(r"\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", stripped):
            timestamp, task, notes = [group.strip().strip('"') for group in match.groups()]
            if timestamp in {"Timestamp", "----------"}:
                continue
            rows.append(
                {
                    "timestamp": timestamp,
                    "task": task,
                    "notes": notes,
                    "raw": match.group(0).strip(),
                }
            )
    return rows


def _extract_repo_name(repo_url: str) -> str:
    return repo_url.rstrip("/").split("/")[-1]


def _extract_repo_owner(repo_url: str) -> str:
    parts = repo_url.rstrip("/").split("/")
    return parts[-2] if len(parts) >= 2 else DEFAULT_REPO_OWNER


def _clean_vercel_url(url: str) -> str:
    match = re.match(r"^(https://.+-\d+)-[a-z0-9]+(\.vercel\.app/?(?:\S*)?)$", url.strip(), re.IGNORECASE)
    if not match:
        return url.strip()
    return f"{match.group(1)}{match.group(2)}"


def _is_malformed_vercel_url(url: str) -> bool:
    return _clean_vercel_url(url) != url.strip()


def _extract_first_regex(pattern: str, text: str) -> str:
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _parse_iso_timestamp(value: str) -> datetime | None:
    if not value:
        return None

    candidate = value.strip().strip("[]")
    if not candidate:
        return None

    try:
        dt = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
    except ValueError:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=LOCAL_TZ)

    return dt.astimezone(timezone.utc)


def _timestamp_at_or_after(timestamp: str, start_ts: str) -> bool:
    if not start_ts:
        return True
    if not timestamp:
        return False

    timestamp_dt = _parse_iso_timestamp(timestamp)
    start_dt = _parse_iso_timestamp(start_ts)
    if timestamp_dt and start_dt:
        return timestamp_dt >= start_dt

    return timestamp.strip() >= start_ts.strip()


def _project_state_from_rows(rows: list[dict]) -> tuple[dict[str, dict], list[str]]:
    projects: dict[str, dict] = {}
    order: list[str] = []

    def ensure(name: str) -> dict:
        if name not in projects:
            projects[name] = {
                "name": name,
                "idea": None,
                "build": None,
                "push": None,
                "deploy": None,
                "deploy_blocked": None,
                "url_fixed": None,
                "description": "",
                "repo_url": "",
                "repo_owner": DEFAULT_REPO_OWNER,
                "deploy_url": "",
            }
            order.append(name)
        return projects[name]

    for idx, row in enumerate(rows):
        task = row["task"]
        notes = row["notes"]
        tagged = dict(row)
        tagged["index"] = idx

        if task.startswith("IDEA: "):
            name = task.split(":", 1)[1].strip()
            info = ensure(name)
            info["idea"] = tagged
            info["description"] = notes
        elif task.startswith("BUILD_COMPLETE: "):
            name = task.split(":", 1)[1].strip()
            ensure(name)["build"] = tagged
        elif task.startswith("PUSHED: "):
            repo_url = task.split(":", 1)[1].strip()
            name = _extract_repo_name(repo_url)
            info = ensure(name)
            info["push"] = tagged
            info["repo_url"] = repo_url
            info["repo_owner"] = _extract_repo_owner(repo_url)
        elif task.startswith("DEPLOYED: "):
            name = task.split(":", 1)[1].strip()
            info = ensure(name)
            info["deploy"] = tagged
            info["deploy_url"] = notes.strip()
        elif task.startswith("DEPLOY_BLOCKED: "):
            name = task.split(":", 1)[1].strip()
            ensure(name)["deploy_blocked"] = tagged
        elif task.startswith("URL_FIXED: "):
            name = task.split(":", 1)[1].strip()
            info = ensure(name)
            info["url_fixed"] = tagged
            if notes.strip().startswith("http"):
                info["deploy_url"] = notes.strip().split()[0]

    return projects, order


def _plan_agent_domains_step(hb: dict, context: str) -> dict:
    tasks_file = hb.get("workflow_file") or str(DEFAULT_TASKS_FILE)
    project_root = hb.get("project_root") or str(DEFAULT_PROJECT_ROOT)
    repo_owner = hb.get("repo_owner") or DEFAULT_REPO_OWNER
    workflow_start_ts = hb.get("workflow_start_ts", "").strip()
    prompt_text = hb.get("prompt", "")

    deploy_api_url = hb.get("deploy_api_url") or _extract_first_regex(r"(https://[^\s`'\"]+/agent-api)", prompt_text)
    deploy_api_token = hb.get("deploy_api_token") or _extract_first_regex(r"Bearer\s+([A-Za-z0-9_\-]+)", prompt_text)
    vercel_token_file = hb.get("vercel_token_file") or str(pathlib.Path(project_root) / "token.txt")

    source_text = context or _read_text_file(tasks_file)
    rows = [
        row
        for row in _parse_task_rows(source_text)
        if _timestamp_at_or_after(row.get("timestamp", ""), workflow_start_ts)
    ]
    projects, order = _project_state_from_rows(rows)

    for name in order:
        info = projects[name]
        push_valid = False
        if info["push"]:
            push_valid = _github_repo_exists(info["repo_owner"] or repo_owner, name, project_root)
        if info["idea"] and not info["build"]:
            return {
                "kind": "build",
                "project": name,
                "description": info["description"],
                "project_root": project_root,
                "tasks_file": tasks_file,
            }
        if info["build"] and not push_valid:
            return {
                "kind": "push",
                "project": name,
                "description": info["description"],
                "project_root": project_root,
                "tasks_file": tasks_file,
                "repo_owner": info["repo_owner"] or repo_owner,
                "repo_url": info["repo_url"] or f"https://github.com/{repo_owner}/{name}",
            }
        if push_valid and not info["deploy"]:
            return {
                "kind": "deploy",
                "project": name,
                "description": info["description"],
                "project_root": project_root,
                "tasks_file": tasks_file,
                "repo_owner": info["repo_owner"] or repo_owner,
                "repo_url": info["repo_url"] or f"https://github.com/{repo_owner}/{name}",
                "deploy_api_url": deploy_api_url,
                "deploy_api_token": deploy_api_token,
                "vercel_token_file": vercel_token_file,
            }

    for name in reversed(order):
        info = projects[name]
        deploy_row = info["deploy"]
        if not deploy_row:
            continue
        deploy_url = (info["deploy_url"] or "").strip()
        if not deploy_url or not _is_malformed_vercel_url(deploy_url):
            continue
        url_fixed = info["url_fixed"]
        if url_fixed and url_fixed.get("index", -1) > deploy_row.get("index", -1):
            continue
        return {
            "kind": "fix_url",
            "project": name,
            "project_root": project_root,
            "tasks_file": tasks_file,
            "repo_owner": info["repo_owner"] or repo_owner,
            "repo_url": info["repo_url"] or f"https://github.com/{repo_owner}/{name}",
            "deploy_url": deploy_url,
            "clean_url": _clean_vercel_url(deploy_url),
        }

    recent_names = ", ".join(order[-20:]) if order else "(none yet)"
    return {
        "kind": "idea",
        "project_root": project_root,
        "tasks_file": tasks_file,
        "repo_owner": repo_owner,
        "recent_names": recent_names,
    }


def _render_agent_domains_prompt(step: dict, now_str: str) -> str:
    shared_header = (
        f"[Heartbeat pulse - {now_str}]\n\n"
        "You are Danny, the AgentDomains worker. Execute exactly one bounded workflow step and then stop.\n"
        "Do not infer a different task. Do not start a second stage in the same pulse.\n"
        "When the step is complete, print a short plain-English summary.\n"
    )

    if step["kind"] == "idea":
        return (
            shared_header
            + f"\nCurrent step: IDEA\n"
            + f"Project root: {step['project_root']}\n"
            + f"Task log: {step['tasks_file']}\n"
            + f"Recent project names to avoid reusing: {step['recent_names']}\n\n"
            + "Required output for this pulse:\n"
            + "- Invent one new crypto, AI, or degen static-site idea.\n"
            + "- Choose a unique kebab-case project name.\n"
            + "- Append exactly one raw markdown table row and nothing else to the task log:\n"
            + "  | [ISO timestamp] | IDEA: [project-name] | [one-sentence description] |\n"
            + "- Do not wrap the row in quotes, code fences, labels, or extra prose.\n"
            + "- Do not build files, push git, or deploy anything this pulse.\n"
        )

    if step["kind"] == "build":
        project_dir = pathlib.Path(step["project_root"]) / step["project"]
        return (
            shared_header
            + f"\nCurrent step: BUILD\n"
            + f"Project: {step['project']}\n"
            + f"Description: {step['description']}\n"
            + f"Project directory: {project_dir}\n"
            + f"Task log: {step['tasks_file']}\n\n"
            + "Required output for this pulse:\n"
            + "- Work only inside the project directory above.\n"
            + "- If the directory does not exist yet, create it first.\n"
            + "- Never write project files into the workspace root.\n"
            + "- Every created file path must be inside the project directory above.\n"
            + "- Create or update these files: index.html, style.css, app.js, README.md, vercel.json.\n"
            + "- Keep it a pure static HTML/CSS/JS site with no build step.\n"
            + "- Append exactly one raw markdown table row:\n"
            + f"  | [ISO timestamp] | BUILD_COMPLETE: {step['project']} | index.html, style.css, app.js, README.md, vercel.json |\n"
            + "- Do not wrap the row in quotes, code fences, labels, or extra prose.\n"
            + "- Do not push or deploy this pulse.\n"
        )

    if step["kind"] == "push":
        project_dir = pathlib.Path(step["project_root"]) / step["project"]
        repo_url = step["repo_url"]
        return (
            shared_header
            + f"\nCurrent step: PUSH\n"
            + f"Project: {step['project']}\n"
            + f"Project directory: {project_dir}\n"
            + f"GitHub repo: {repo_url}\n"
            + f"Task log: {step['tasks_file']}\n\n"
            + "Required output for this pulse:\n"
            + "- Work only inside the project directory above. Never run git in the workspace root.\n"
            + "- Ensure the project directory is a standalone git repo. If `.git` is missing, initialize it there with the main branch.\n"
            + "- If an `origin` remote exists in that project directory and does not match the target repo, replace it.\n"
            + "- Never reuse remotes or history from a parent repository.\n"
            + f"- The only valid target owner for this pulse is `{step['repo_owner']}`. Any other owner is failure.\n"
            + "- Commit the current files if needed and use the main branch.\n"
            + f"- Create or push the repo with: gh repo create {step['repo_owner']}/{step['project']} --public --source=\"{project_dir}\" --push\n"
            + f"- Before logging success, verify `gh repo view {step['repo_owner']}/{step['project']} --json name` succeeds.\n"
            + "- If the repo already exists, adapt and push without failing the pulse.\n"
            + "- Append exactly one raw markdown table row:\n"
            + f"  | [ISO timestamp] | PUSHED: {repo_url} | success |\n"
            + "- Do not wrap the row in quotes, code fences, labels, or extra prose.\n"
            + "- Do not deploy this pulse.\n"
        )

    if step["kind"] == "deploy":
        deploy_api_url = step.get("deploy_api_url", "")
        deploy_api_token = step.get("deploy_api_token", "")
        project_dir = pathlib.Path(step["project_root"]) / step["project"]
        deploy_guidance = ""
        if deploy_api_url and deploy_api_token:
            deploy_guidance = (
                f"- Deploy with the AgentDomains API:\n"
                f"  curl -s -X POST {deploy_api_url} -H \"Authorization: Bearer {deploy_api_token}\" -H \"Content-Type: application/json\" -d '{{\"action\":\"deploy-repo\",\"repoUrl\":\"{step['repo_url']}\"}}'\n"
            )
        return (
            shared_header
            + f"\nCurrent step: DEPLOY\n"
            + f"Project: {step['project']}\n"
            + f"Project directory: {project_dir}\n"
            + f"Repo URL: {step['repo_url']}\n"
            + f"Task log: {step['tasks_file']}\n"
            + f"Vercel token file: {step['vercel_token_file']}\n\n"
            + "Required output for this pulse:\n"
            + deploy_guidance
            + "- If the deploy response includes a Vercel projectId and the token file exists, query the Vercel domains API and use the real production domain.\n"
            + "- Otherwise, if the deploy response contains a malformed Vercel URL with an extra suffix after the timestamp, strip only the final random suffix.\n"
            + "- If the AgentDomains API does not yield a verified production URL, fall back to a local Vercel CLI deploy from the project directory.\n"
            + "- Read the Vercel token from the last line in the token file that starts with `vcp_`.\n"
            + "- If no `vcp_` token exists in the token file, only use local Vercel CLI if the machine is already logged in; otherwise treat that as a blocker.\n"
            + "- If `vercel` is not installed globally, use `npx vercel`.\n"
            + "- Local fallback flow:\n"
            + f"  1. Change into `{project_dir}`.\n"
            + f"  2. Set `VERCEL_TOKEN` from `{step['vercel_token_file']}` only if a valid `vcp_` token was found.\n"
            + f"  3. Run a production deploy with `npx vercel deploy --prod --yes --token $VERCEL_TOKEN` (or the equivalent with `vercel` if installed). If there is no valid token but the CLI is already logged in, run the same command without `--token`.\n"
            + "- Treat the resulting production URL as authoritative if it resolves successfully.\n"
            + f"- On success, set the repo homepage with: gh repo edit {step['repo_owner']}/{step['project']} --homepage \"[final-url]\"\n"
            + "- Append exactly one row:\n"
            + f"  | [ISO timestamp] | DEPLOYED: {step['project']} | [final-url] |\n"
            + f"  | [ISO timestamp] | DEPLOY_BLOCKED: {step['project']} | [short reason] |\n"
            + "- Use DEPLOY_BLOCKED only if both the AgentDomains API path and the local Vercel CLI fallback fail, if no valid `vcp_` token is available and there is no local Vercel login, or if no final URL can be verified.\n"
            + "- Do not start another project this pulse.\n"
        )

    if step["kind"] == "fix_url":
        return (
            shared_header
            + f"\nCurrent step: FIX_URL\n"
            + f"Project: {step['project']}\n"
            + f"Repo URL: {step['repo_url']}\n"
            + f"Old URL: {step['deploy_url']}\n"
            + f"Clean URL to use: {step['clean_url']}\n"
            + f"Task log: {step['tasks_file']}\n\n"
            + "Required output for this pulse:\n"
            + f"- Set the GitHub homepage with: gh repo edit {step['repo_owner']}/{step['project']} --homepage \"{step['clean_url']}\"\n"
            + "- Append exactly one row:\n"
            + f"  | [ISO timestamp] | URL_FIXED: {step['project']} | {step['clean_url']} |\n"
            + "- Do not build, push, or deploy a different project this pulse.\n"
        )

    return shared_header + "\nNo workflow step could be planned."


def _build_prompt_for_heartbeat(hb: dict, context: str, now_str: str) -> tuple[str, str]:
    workflow_mode = hb.get("workflow_mode", "").strip().lower()
    if workflow_mode == "agent_domains":
        step = _plan_agent_domains_step(hb, context)
        step_label = f"{step.get('kind', 'unknown')}:{step.get('project', '')}".rstrip(":")
        return _render_agent_domains_prompt(step, now_str), step_label

    base_prompt = hb.get("prompt", "Is there anything worth doing right now?")
    parts = [f"[Heartbeat pulse - {now_str}]"]
    if context:
        parts.append(f"Context:\n{context}")
    parts.append(base_prompt)
    return "\n\n".join(parts), ""


def _gather_context(context_cmd: str) -> str:
    if not context_cmd:
        return ""
    try:
        result = subprocess.run(
            context_cmd,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
        return (result.stdout or "").strip()
    except Exception as exc:
        return f"[context error: {exc}]"


def _run_shell_check(command: str, cwd: str = "", timeout: int = 60) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=cwd or None,
            stdin=subprocess.DEVNULL,
        )
        output = ((proc.stdout or "") + (proc.stderr or "")).strip()
        return proc.returncode, output
    except subprocess.TimeoutExpired:
        return 124, "[command timed out]"
    except Exception as exc:
        return 1, f"[command error: {exc}]"


def _github_repo_exists(repo_owner: str, project: str, cwd: str = "") -> bool:
    if not repo_owner or not project:
        return False
    rc, _ = _run_shell_check(
        f'gh repo view "{repo_owner}/{project}" --json name',
        cwd=cwd or str(DEFAULT_PROJECT_ROOT),
        timeout=60,
    )
    return rc == 0


def _http_status_ok(url: str, timeout: int = 20) -> bool:
    if not url or not url.lower().startswith("http"):
        return False
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "agent-heartbeat/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= int(resp.status) < 400
    except Exception:
        return False


def _latest_matching_row(rows: list[dict], predicate) -> dict | None:
    for row in reversed(rows):
        try:
            if predicate(row):
                return row
        except Exception:
            continue
    return None


def _append_markdown_row(tasks_file: str, row_text: str) -> None:
    target = pathlib.Path(tasks_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_text_file(str(target)) if target.exists() else ""
    if row_text in existing:
        return
    if existing and not existing.endswith("\n"):
        existing += "\n"
    target.write_text(existing + row_text + "\n", encoding="utf-8")


def _uses_ollama_executor(hb: dict) -> bool:
    executor = (hb.get("executor", "") or "").strip().lower()
    if executor in {"codex", "claude", "command"}:
        return False
    return bool((hb.get("ollama_model", "") or "").strip())


def _repair_push_for_ollama(hb: dict, project: str) -> str:
    project_root = hb.get("project_root") or str(DEFAULT_PROJECT_ROOT)
    repo_owner = hb.get("repo_owner") or DEFAULT_REPO_OWNER
    tasks_file = hb.get("workflow_file") or str(DEFAULT_TASKS_FILE)
    project_dir = pathlib.Path(project_root) / project
    repo_slug = f"{repo_owner}/{project}"
    repo_url = f"https://github.com/{repo_slug}"
    remote_url = repo_url + ".git"
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")

    if not project_dir.exists():
        return ""

    if not (project_dir / ".git").exists():
        rc, out = _run_shell_check('git init -b main', cwd=str(project_dir), timeout=120)
        if rc != 0:
            return f"[validation failed: push:{project}] auto-repair could not init git: {out[:240]}"

    _run_shell_check('git checkout -B main', cwd=str(project_dir), timeout=120)
    rc, _ = _run_shell_check('git remote get-url origin', cwd=str(project_dir), timeout=60)
    if rc == 0:
        rc, out = _run_shell_check(f'git remote set-url origin "{remote_url}"', cwd=str(project_dir), timeout=60)
    else:
        rc, out = _run_shell_check(f'git remote add origin "{remote_url}"', cwd=str(project_dir), timeout=60)
    if rc != 0:
        return f"[validation failed: push:{project}] auto-repair could not set origin: {out[:240]}"

    _run_shell_check('git add -A', cwd=str(project_dir), timeout=180)
    rc_head, _ = _run_shell_check('git rev-parse --verify HEAD', cwd=str(project_dir), timeout=60)
    rc_status, status_out = _run_shell_check('git status --porcelain', cwd=str(project_dir), timeout=60)
    if rc_status != 0:
        return f"[validation failed: push:{project}] auto-repair could not inspect git status: {status_out[:240]}"

    if status_out.strip() or rc_head != 0:
        rc_commit, commit_out = _run_shell_check('git commit -m "Autonomous update"', cwd=str(project_dir), timeout=180)
        if rc_commit != 0 and "nothing to commit" not in commit_out.lower():
            return f"[validation failed: push:{project}] auto-repair could not commit: {commit_out[:240]}"

    rc_view, _ = _run_shell_check(f'gh repo view "{repo_slug}" --json name', cwd=str(project_dir), timeout=60)
    if rc_view != 0:
        rc_create, create_out = _run_shell_check(
            f'gh repo create "{repo_slug}" --public',
            cwd=str(project_dir),
            timeout=300,
        )
        if rc_create != 0 and "already exists" not in create_out.lower():
            return f"[validation failed: push:{project}] auto-repair could not create repo: {create_out[:320]}"
    rc_push, push_out = _run_shell_check('git push -u origin main', cwd=str(project_dir), timeout=300)
    if rc_push != 0:
        return f"[validation failed: push:{project}] auto-repair could not push: {push_out[:320]}"

    rc_verify, _ = _run_shell_check(f'gh repo view "{repo_slug}" --json name', cwd=str(project_dir), timeout=60)
    if rc_verify != 0:
        return ""

    row = f"| {now_iso} | PUSHED: {repo_url} | success |"
    _append_markdown_row(tasks_file, row)
    return f"Validated PUSH for `{project}` to `{repo_url}` after deterministic repair and confirmed the `PUSHED` row."


def _read_last_prefixed_line(path: str, prefix: str) -> str:
    if not path:
        return ""
    lines = _read_text_file(path).splitlines()
    for line in reversed(lines):
        candidate = line.strip()
        if candidate.startswith(prefix):
            return candidate
    return ""


def _extract_first_vercel_url(text: str) -> str:
    matches = re.findall(r"https://[A-Za-z0-9._-]+\.vercel\.app", text or "", re.IGNORECASE)
    return matches[-1].strip() if matches else ""


def _repair_deploy_for_ollama(hb: dict, project: str) -> str:
    project_root = hb.get("project_root") or str(DEFAULT_PROJECT_ROOT)
    repo_owner = hb.get("repo_owner") or DEFAULT_REPO_OWNER
    tasks_file = hb.get("workflow_file") or str(DEFAULT_TASKS_FILE)
    token_file = hb.get("vercel_token_file") or str(pathlib.Path(project_root) / "token.txt")
    project_dir = pathlib.Path(project_root) / project
    repo_slug = f"{repo_owner}/{project}"
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")

    if not project_dir.exists():
        return ""

    vercel_token = _read_last_prefixed_line(token_file, "vcp_")
    deploy_cmd = "npx vercel deploy --prod --yes"
    if vercel_token:
        deploy_cmd += f' --token "{vercel_token}"'

    rc, out = _run_shell_check(deploy_cmd, cwd=str(project_dir), timeout=900)
    deploy_url = _extract_first_vercel_url(out)
    if rc == 0 and deploy_url and _http_status_ok(deploy_url):
        rc_edit, edit_out = _run_shell_check(
            f'gh repo edit "{repo_slug}" --homepage "{deploy_url}"',
            cwd=str(project_dir),
            timeout=60,
        )
        if rc_edit == 0:
            row = f"| {now_iso} | DEPLOYED: {project} | {deploy_url} |"
            _append_markdown_row(tasks_file, row)
            return f"Validated DEPLOY for `{project}` at `{deploy_url}` after deterministic repair and confirmed the `DEPLOYED` row."
        out = f"{out}\n{edit_out}".strip()

    reason = out.strip() or "local vercel deploy failed"
    row = f"| {now_iso} | DEPLOY_BLOCKED: {project} | {reason[:220]} |"
    _append_markdown_row(tasks_file, row)
    return f"Validated DEPLOY_BLOCKED for `{project}`: {reason[:220]}"


def _extract_project_name_from_text(text: str) -> str:
    patterns = [
        r"project name (?:is|=)\s*[\"'`]?([a-z0-9][a-z0-9-]{2,})[\"'`]?",
        r"idea called\s*[\"'`]?([a-z0-9][a-z0-9-]{2,})[\"'`]?",
        r"called\s*[\"'`]?([a-z0-9][a-z0-9-]{2,})[\"'`]?",
        r"`([a-z0-9][a-z0-9-]{2,})`",
        r"\"([a-z0-9][a-z0-9-]{2,})\"",
        r"'([a-z0-9][a-z0-9-]{2,})'",
    ]
    lowered = text.lower()
    for pattern in patterns:
        match = re.search(pattern, lowered, re.IGNORECASE)
        if match:
            return match.group(1).strip().lower()
    return ""


def _extract_description_from_text(text: str) -> str:
    compact = " ".join(text.strip().split())
    if not compact:
        return ""

    for separator in [" - ", " — ", ": "]:
        if separator in compact:
            right = compact.split(separator, 1)[1].strip()
            if len(right) >= 20:
                return right.rstrip(".")

    sentences = re.split(r"(?<=[.!?])\s+", compact)
    for sentence in sentences:
        if len(sentence) >= 30:
            return sentence.rstrip(".")
    return compact[:220].rstrip(".")


def _infer_row_from_result(hb: dict, step_label: str, result: str) -> str:
    if not step_label or not result:
        return ""

    tasks_file = hb.get("workflow_file") or str(DEFAULT_TASKS_FILE)
    kind, _, project = step_label.partition(":")
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    project_root = hb.get("project_root") or str(DEFAULT_PROJECT_ROOT)
    repo_owner = hb.get("repo_owner") or DEFAULT_REPO_OWNER
    lowered = result.lower()

    if kind == "idea":
        name = _extract_project_name_from_text(result)
        if not name:
            return ""
        description = _extract_description_from_text(result)
        row = f"| {now_iso} | IDEA: {name} | {description or 'AI/crypto/degen static-site concept.'} |"
        _append_markdown_row(tasks_file, row)
        return f"Inferred and appended IDEA row from executor prose: {row}"

    if kind == "build":
        project_dir = pathlib.Path(project_root) / project
        required = ["index.html", "style.css", "app.js", "README.md", "vercel.json"]
        if all((project_dir / name).exists() for name in required):
            row = f"| {now_iso} | BUILD_COMPLETE: {project} | index.html, style.css, app.js, README.md, vercel.json |"
            _append_markdown_row(tasks_file, row)
            return f"Inferred and appended BUILD_COMPLETE row from executor prose: {row}"
        return ""

    if kind == "push":
        if _github_repo_exists(repo_owner, project, project_root):
            row = f"| {now_iso} | PUSHED: https://github.com/{repo_owner}/{project} | success |"
            _append_markdown_row(tasks_file, row)
            return f"Inferred and appended PUSHED row from executor prose: {row}"
        return ""

    if kind == "deploy":
        url_match = re.search(r"(https://[a-z0-9.-]+\.vercel\.app/?[^\s`]*)", result, re.IGNORECASE)
        if url_match and _http_status_ok(url_match.group(1).strip()):
            row = f"| {now_iso} | DEPLOYED: {project} | {url_match.group(1).strip()} |"
            _append_markdown_row(tasks_file, row)
            return f"Inferred and appended DEPLOYED row from executor prose: {row}"
        if any(keyword in lowered for keyword in ["blocked", "failed", "invalid", "unavailable", "missing", "error"]):
            reason = _extract_description_from_text(result) or "deploy blocked"
            row = f"| {now_iso} | DEPLOY_BLOCKED: {project} | {reason} |"
            _append_markdown_row(tasks_file, row)
            return f"Inferred and appended DEPLOY_BLOCKED row from executor prose: {row}"
        return ""

    if kind == "fix_url":
        url_match = re.search(r"(https://[a-z0-9.-]+\.vercel\.app/?[^\s`]*)", result, re.IGNORECASE)
        if url_match:
            row = f"| {now_iso} | URL_FIXED: {project} | {url_match.group(1).strip()} |"
            _append_markdown_row(tasks_file, row)
            return f"Inferred and appended URL_FIXED row from executor prose: {row}"
        return ""

    return ""


def _recover_agent_domains_row(hb: dict, step_label: str, result: str) -> str:
    if not step_label or not result:
        return result

    kind, _, project = step_label.partition(":")
    rows = _parse_task_rows(result)
    if not rows:
        return result

    tasks_file = hb.get("workflow_file") or str(DEFAULT_TASKS_FILE)
    repo_owner = hb.get("repo_owner") or DEFAULT_REPO_OWNER
    project_root = hb.get("project_root") or str(DEFAULT_PROJECT_ROOT)

    for row in rows:
        task = row.get("task", "")
        raw = row.get("raw", "")
        if not raw:
            continue

        if kind == "idea" and task.startswith("IDEA: "):
            _append_markdown_row(tasks_file, raw)
            return f"Recovered and appended IDEA row from executor output: {raw}"

        if kind == "build" and task == f"BUILD_COMPLETE: {project}":
            project_dir = pathlib.Path(project_root) / project
            required = ["index.html", "style.css", "app.js", "README.md", "vercel.json"]
            if all((project_dir / name).exists() for name in required):
                _append_markdown_row(tasks_file, raw)
                return f"Recovered and appended BUILD_COMPLETE row from executor output: {raw}"

        if kind == "push" and task.startswith("PUSHED: "):
            repo_url = task.split(":", 1)[1].strip()
            if (
                _extract_repo_name(repo_url) == project
                and _extract_repo_owner(repo_url) == repo_owner
                and _github_repo_exists(repo_owner, project, project_root)
            ):
                _append_markdown_row(tasks_file, raw)
                return f"Recovered and appended PUSHED row from executor output: {raw}"

        if kind == "deploy":
            if task == f"DEPLOYED: {project}" and _http_status_ok(row.get("notes", "").strip()):
                _append_markdown_row(tasks_file, raw)
                return f"Recovered and appended DEPLOYED row from executor output: {raw}"
            if task == f"DEPLOY_BLOCKED: {project}":
                _append_markdown_row(tasks_file, raw)
                return f"Recovered and appended DEPLOY_BLOCKED row from executor output: {raw}"

        if kind == "fix_url" and task == f"URL_FIXED: {project}":
            _append_markdown_row(tasks_file, raw)
            return f"Recovered and appended URL_FIXED row from executor output: {raw}"

    inferred = _infer_row_from_result(hb, step_label, result)
    return inferred or result


def _validate_agent_domains_result(hb: dict, step_label: str, result: str) -> str:
    if not step_label:
        return result

    kind, _, project = step_label.partition(":")
    if kind == "idea" or not kind:
        return result

    tasks_file = hb.get("workflow_file") or str(DEFAULT_TASKS_FILE)
    project_root = hb.get("project_root") or str(DEFAULT_PROJECT_ROOT)
    repo_owner = hb.get("repo_owner") or DEFAULT_REPO_OWNER
    workflow_start_ts = hb.get("workflow_start_ts", "").strip()
    rows = [
        row
        for row in _parse_task_rows(_read_text_file(tasks_file))
        if _timestamp_at_or_after(row.get("timestamp", ""), workflow_start_ts)
    ]

    if kind == "build":
        project_dir = pathlib.Path(project_root) / project
        required = ["index.html", "style.css", "app.js", "README.md", "vercel.json"]
        missing = [name for name in required if not (project_dir / name).exists()]
        row = _latest_matching_row(rows, lambda r: r.get("task") == f"BUILD_COMPLETE: {project}")
        if row and not missing:
            return (
                f"Validated BUILD for `{project}` in `{project_dir}` and confirmed "
                f"{', '.join(required)} plus the `BUILD_COMPLETE` row."
            )
        return (
            f"[validation failed: build:{project}] Missing files={missing or 'none'}; "
            f"BUILD_COMPLETE row found={'yes' if row else 'no'}. Raw result: {result[:400]}"
        )

    if kind == "push":
        owner = repo_owner
        row = _latest_matching_row(
            rows,
            lambda r: r.get("task", "").startswith("PUSHED: ")
            and _extract_repo_name(r["task"].split(":", 1)[1].strip()) == project
            and _extract_repo_owner(r["task"].split(":", 1)[1].strip()) == owner,
        )
        repo_slug = f"{owner}/{project}"
        rc, _ = _run_shell_check(f'gh repo view "{repo_slug}" --json name', cwd=project_root, timeout=60)
        if row and rc == 0:
            return f"Validated PUSH for `{project}` to `https://github.com/{repo_slug}` and confirmed the `PUSHED` row."
        if _uses_ollama_executor(hb):
            repaired = _repair_push_for_ollama(hb, project)
            if repaired:
                return repaired
        return (
            f"[validation failed: push:{project}] Repo check rc={rc}; "
            f"PUSHED row found={'yes' if row else 'no'}. Raw result: {result[:400]}"
        )

    if kind == "deploy":
        deployed = _latest_matching_row(rows, lambda r: r.get("task") == f"DEPLOYED: {project}")
        if deployed:
            deploy_url = deployed.get("notes", "").strip()
            if _http_status_ok(deploy_url):
                return f"Validated DEPLOY for `{project}` at `{deploy_url}` and confirmed the `DEPLOYED` row."
            return (
                f"[validation failed: deploy:{project}] DEPLOYED row exists but URL did not verify: `{deploy_url}`. "
                f"Raw result: {result[:400]}"
            )
        if _uses_ollama_executor(hb):
            repaired = _repair_deploy_for_ollama(hb, project)
            if repaired:
                return repaired

        blocked = _latest_matching_row(rows, lambda r: r.get("task") == f"DEPLOY_BLOCKED: {project}")
        if blocked:
            return f"Validated DEPLOY_BLOCKED for `{project}`: {blocked.get('notes', '').strip()}"

        return f"[validation failed: deploy:{project}] No DEPLOYED or DEPLOY_BLOCKED row found. Raw result: {result[:400]}"

    if kind == "fix_url":
        row = _latest_matching_row(rows, lambda r: r.get("task") == f"URL_FIXED: {project}")
        if row:
            return f"Validated URL fix for `{project}`: {row.get('notes', '').strip()}"
        return f"[validation failed: fix_url:{project}] No URL_FIXED row found. Raw result: {result[:400]}"

    return result


def _call_ollama(model: str, prompt: str, ollama_url: str, timeout: int) -> str:
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
            return data.get("response", "").strip()
    except Exception as exc:
        return f"[ollama error: {exc}]"


def _call_claude(claude_bin: str, prompt: str, timeout: int) -> str:
    try:
        proc = subprocess.run(
            [claude_bin, "--dangerously-skip-permissions", "-p", prompt],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        return (proc.stdout or "").strip() or proc.stderr.strip() or "(no output)"
    except FileNotFoundError:
        return "[claude not found - ensure `claude` is on PATH or set claude_bin]"
    except subprocess.TimeoutExpired:
        return "[claude timed out]"
    except Exception as exc:
        return f"[error: {exc}]"


def _call_codex(
    codex_bin: str,
    prompt: str,
    timeout: int,
    workdir: str = "",
    model: str = "",
    reasoning_effort: str = "",
) -> str:
    output_path = None
    try:
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt", encoding="utf-8") as handle:
            output_path = handle.name

        cmd = [
            codex_bin,
            "exec",
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "-o",
            output_path,
            "-",
        ]
        if workdir:
            cmd[2:2] = ["-C", workdir]
        if model:
            cmd[2:2] = ["-m", model]
        if reasoning_effort:
            cmd[2:2] = ["-c", f'model_reasoning_effort="{reasoning_effort}"']

        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

        if output_path and pathlib.Path(output_path).exists():
            final_output = pathlib.Path(output_path).read_text(encoding="utf-8").strip()
            if final_output:
                return final_output

        return (proc.stdout or "").strip() or proc.stderr.strip() or "(no output)"
    except FileNotFoundError:
        return "[codex not found - ensure `codex` is on PATH or set codex_bin]"
    except subprocess.TimeoutExpired:
        return "[codex timed out]"
    except Exception as exc:
        return f"[codex error: {exc}]"
    finally:
        if output_path:
            try:
                pathlib.Path(output_path).unlink(missing_ok=True)
            except Exception:
                pass


def _call_executor_cmd(executor_cmd: str, prompt: str, timeout: int, workdir: str = "") -> str:
    try:
        proc = subprocess.run(
            executor_cmd,
            input=prompt,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=workdir or None,
        )
        return (proc.stdout or "").strip() or proc.stderr.strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return "[executor command timed out]"
    except Exception as exc:
        return f"[executor command error: {exc}]"


def _run_with_ollama(hb: dict, prompt: str, context: str, now_str: str) -> str:
    ollama_model = hb.get("ollama_model", "")
    ollama_url = hb.get("ollama_url", "http://localhost:11434")
    ollama_timeout = int(hb.get("ollama_timeout_secs", 60))
    ollama_mode = hb.get("ollama_mode", "gatekeeper")
    claude_bin = hb.get("claude_bin", "claude")

    if ollama_mode == "builder":
        agent_script = str(SERVER_DIR / "ollama_agent.py")
        builder_timeout = int(hb.get("ollama_agent_timeout_secs", hb.get("executor_timeout_secs", hb.get("claude_timeout_secs", 300))))
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    agent_script,
                    prompt,
                    "--model",
                    ollama_model,
                    "--url",
                    ollama_url,
                    "--timeout",
                    str(ollama_timeout),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=builder_timeout,
                stdin=subprocess.DEVNULL,
            )
            result = (proc.stdout or "").strip() or proc.stderr.strip() or "(no output)"
            return f"[ollama-builder:{ollama_model}] {result}"
        except subprocess.TimeoutExpired:
            return f"[ollama-builder:{ollama_model}] timed out"
        except Exception as exc:
            return f"[ollama-builder:{ollama_model}] error: {exc}"

    decision_prompt = (
        prompt + "\n\n"
        "Based on the above context and task, decide:\n"
        "- If there is nothing useful to do right now, reply with exactly: IDLE\n"
        "- If action is needed, reply with: ACTION: <concise description of what to do>\n"
        "Reply with IDLE or ACTION only. No other text."
    )
    ollama_reply = _call_ollama(ollama_model, decision_prompt, ollama_url, ollama_timeout)

    if ollama_reply.upper().startswith("ACTION:"):
        task = ollama_reply[len("ACTION:"):].strip()
        claude_prompt = (
            f"[Heartbeat pulse - {now_str}]\n\n"
            f"Ollama ({ollama_model}) determined the following action is needed:\n{task}\n\n"
            f"Original context:\n{context}\n\n"
            "Please carry out the task now."
        )
        claude_result = _call_claude(claude_bin, claude_prompt, int(hb.get("claude_timeout_secs", 120)))
        return f"[ollama->claude] {ollama_reply}\n\nClaude: {claude_result}"

    return f"[ollama:{ollama_model}] {ollama_reply or 'IDLE'}"


def _run_executor(hb: dict, prompt: str, context: str, now_str: str) -> str:
    executor = hb.get("executor", "").strip().lower()
    timeout = int(hb.get("executor_timeout_secs", hb.get("claude_timeout_secs", 120)))
    workdir = hb.get("executor_workdir", "")

    if executor == "command" and hb.get("executor_cmd", "").strip():
        return _call_executor_cmd(hb["executor_cmd"], prompt, timeout, workdir)

    if executor == "codex":
        return _call_codex(
            hb.get("codex_bin", "codex"),
            prompt,
            timeout,
            workdir or str(DEFAULT_PROJECT_ROOT),
            hb.get("codex_model", ""),
            hb.get("codex_reasoning_effort", ""),
        )

    if executor == "claude":
        return _call_claude(hb.get("claude_bin", "claude"), prompt, timeout)

    if hb.get("ollama_model", "").strip():
        return _run_with_ollama(hb, prompt, context, now_str)

    return _call_claude(hb.get("claude_bin", "claude"), prompt, timeout)


def _fire_pulse(heartbeat_id: str):
    with _lock:
        if heartbeat_id not in _heartbeats:
            return
        hb = _heartbeats[heartbeat_id]

    context = _gather_context(hb.get("context_cmd", ""))
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    full_prompt, step_label = _build_prompt_for_heartbeat(hb, context, now_str)

    with _lock:
        if heartbeat_id in _heartbeats:
            _heartbeats[heartbeat_id]["last_planned_step"] = step_label
            _save_state()

    result = _run_executor(hb, full_prompt, context, now_str)
    if hb.get("workflow_mode", "").strip().lower() == "agent_domains":
        result = _recover_agent_domains_row(hb, step_label, result)
        result = _validate_agent_domains_result(hb, step_label, result)
    _log(heartbeat_id, context, full_prompt, result)

    with _lock:
        if heartbeat_id in _heartbeats:
            _heartbeats[heartbeat_id]["last_fired_at"] = int(time.time())
            _heartbeats[heartbeat_id]["last_result"] = result[:500]
            _heartbeats[heartbeat_id]["pulse_count"] = hb.get("pulse_count", 0) + 1
            _save_state()

    print(f"[heartbeat:{heartbeat_id}] pulse #{hb.get('pulse_count', 0) + 1} fired - {result[:80]}...")


def _heartbeat_loop(heartbeat_id: str, stop_event: threading.Event):
    with _lock:
        hb = _heartbeats.get(heartbeat_id, {})
    interval = int(hb.get("interval_secs", 60))

    if hb.get("fire_on_start", False):
        threading.Thread(target=_fire_pulse, args=(heartbeat_id,), daemon=True).start()

    while not stop_event.wait(timeout=interval):
        with _lock:
            if heartbeat_id not in _heartbeats:
                break
            status = _heartbeats[heartbeat_id].get("status")
        if status != "running":
            break
        _fire_pulse(heartbeat_id)

    with _lock:
        if heartbeat_id in _heartbeats:
            _heartbeats[heartbeat_id]["status"] = "stopped"
            _save_state()
    print(f"[heartbeat:{heartbeat_id}] stopped")


@mcp.tool()
def heartbeat_register(
    name: str,
    interval_secs: int = 60,
    prompt: str = "Is there anything worth doing right now?",
    context_cmd: str = "",
    fire_on_start: bool = False,
    claude_bin: str = "claude",
    claude_timeout_secs: int = 120,
    ollama_model: str = "",
    ollama_url: str = "http://localhost:11434",
    ollama_timeout_secs: int = 60,
    ollama_mode: str = "gatekeeper",
    executor: str = "",
    executor_cmd: str = "",
    executor_timeout_secs: int = 0,
    executor_workdir: str = "",
    codex_bin: str = "codex",
    codex_model: str = "",
    codex_reasoning_effort: str = "",
    workflow_mode: str = "",
    workflow_file: str = "",
    workflow_start_ts: str = "",
    project_root: str = "",
    repo_owner: str = "",
    deploy_api_url: str = "",
    deploy_api_token: str = "",
    vercel_token_file: str = "",
) -> dict:
    heartbeat_id = str(uuid.uuid4())[:8]

    with _lock:
        _heartbeats[heartbeat_id] = {
            "id": heartbeat_id,
            "name": name,
            "interval_secs": interval_secs,
            "prompt": prompt,
            "context_cmd": context_cmd,
            "fire_on_start": fire_on_start,
            "claude_bin": claude_bin,
            "claude_timeout_secs": claude_timeout_secs,
            "ollama_model": ollama_model,
            "ollama_url": ollama_url,
            "ollama_timeout_secs": ollama_timeout_secs,
            "ollama_mode": ollama_mode,
            "executor": executor,
            "executor_cmd": executor_cmd,
            "executor_timeout_secs": executor_timeout_secs or claude_timeout_secs,
            "executor_workdir": executor_workdir,
            "codex_bin": codex_bin,
            "codex_model": codex_model,
            "codex_reasoning_effort": codex_reasoning_effort,
            "workflow_mode": workflow_mode,
            "workflow_file": workflow_file,
            "workflow_start_ts": workflow_start_ts,
            "project_root": project_root,
            "repo_owner": repo_owner,
            "deploy_api_url": deploy_api_url,
            "deploy_api_token": deploy_api_token,
            "vercel_token_file": vercel_token_file,
            "status": "running",
            "registered_at": int(time.time()),
            "last_fired_at": None,
            "last_result": None,
            "last_planned_step": "",
            "pulse_count": 0,
        }
        _save_state()

    stop_event = threading.Event()
    _stop_flags[heartbeat_id] = stop_event
    thread = threading.Thread(
        target=_heartbeat_loop,
        args=(heartbeat_id, stop_event),
        daemon=True,
        name=f"heartbeat-{heartbeat_id}",
    )
    _threads[heartbeat_id] = thread
    thread.start()

    print(f"[heartbeat:{heartbeat_id}] registered '{name}' - every {interval_secs}s")

    return {
        "heartbeat_id": heartbeat_id,
        "name": name,
        "interval_secs": interval_secs,
        "status": "running",
        "next_pulse_in": f"{interval_secs}s" if not fire_on_start else "firing now",
        "tip": f"Call heartbeat_peek('{heartbeat_id}') to read last pulse result.",
    }


@mcp.tool()
def heartbeat_list() -> list[dict]:
    with _lock:
        return [
            {
                "heartbeat_id": hid,
                "name": hb.get("name"),
                "status": hb.get("status"),
                "interval_secs": hb.get("interval_secs"),
                "pulse_count": hb.get("pulse_count", 0),
                "executor": hb.get("executor") or ("ollama" if hb.get("ollama_model") else "claude"),
                "workflow_mode": hb.get("workflow_mode", ""),
                "last_planned_step": hb.get("last_planned_step", ""),
                "last_fired_at": hb.get("last_fired_at"),
                "next_fire_in": (
                    max(0, hb["interval_secs"] - (int(time.time()) - hb["last_fired_at"]))
                    if hb.get("last_fired_at")
                    else hb.get("interval_secs")
                ),
            }
            for hid, hb in _heartbeats.items()
        ]


@mcp.tool()
def heartbeat_peek(heartbeat_id: str) -> dict:
    with _lock:
        hb = _heartbeats.get(heartbeat_id)
    if not hb:
        return {"error": f"Unknown heartbeat_id: {heartbeat_id}"}

    last_fired = hb.get("last_fired_at")
    return {
        "heartbeat_id": heartbeat_id,
        "name": hb.get("name"),
        "status": hb.get("status"),
        "pulse_count": hb.get("pulse_count", 0),
        "executor": hb.get("executor") or ("ollama" if hb.get("ollama_model") else "claude"),
        "workflow_mode": hb.get("workflow_mode", ""),
        "last_planned_step": hb.get("last_planned_step", ""),
        "last_fired_at": last_fired,
        "seconds_ago": int(time.time()) - last_fired if last_fired else None,
        "last_result": hb.get("last_result") or "(no pulses fired yet)",
    }


@mcp.tool()
def heartbeat_fire_now(heartbeat_id: str) -> dict:
    with _lock:
        if heartbeat_id not in _heartbeats:
            return {"error": f"Unknown heartbeat_id: {heartbeat_id}"}

    threading.Thread(target=_fire_pulse, args=(heartbeat_id,), daemon=True).start()
    return {"status": "firing", "heartbeat_id": heartbeat_id}


@mcp.tool()
def heartbeat_update(
    heartbeat_id: str,
    interval_secs: int = 0,
    prompt: str = "",
    context_cmd: str = "",
    ollama_model: str = "",
    ollama_mode: str = "",
    executor: str = "",
    executor_cmd: str = "",
    executor_timeout_secs: int = 0,
    executor_workdir: str = "",
    codex_bin: str = "",
    codex_model: str = "",
    codex_reasoning_effort: str = "",
    workflow_mode: str = "",
    workflow_file: str = "",
    workflow_start_ts: str = "",
    project_root: str = "",
    repo_owner: str = "",
    deploy_api_url: str = "",
    deploy_api_token: str = "",
    vercel_token_file: str = "",
) -> dict:
    with _lock:
        if heartbeat_id not in _heartbeats:
            return {"error": f"Unknown heartbeat_id: {heartbeat_id}"}

        hb = _heartbeats[heartbeat_id]
        if interval_secs > 0:
            hb["interval_secs"] = interval_secs
        if prompt:
            hb["prompt"] = prompt
        if context_cmd != "":
            hb["context_cmd"] = context_cmd
        if ollama_model != "":
            hb["ollama_model"] = ollama_model
        if ollama_mode != "":
            hb["ollama_mode"] = ollama_mode
        if executor != "":
            hb["executor"] = executor
        if executor_cmd != "":
            hb["executor_cmd"] = executor_cmd
        if executor_timeout_secs > 0:
            hb["executor_timeout_secs"] = executor_timeout_secs
        if executor_workdir != "":
            hb["executor_workdir"] = executor_workdir
        if codex_bin != "":
            hb["codex_bin"] = codex_bin
        if codex_model != "":
            hb["codex_model"] = codex_model
        if codex_reasoning_effort != "":
            hb["codex_reasoning_effort"] = codex_reasoning_effort
        if workflow_mode != "":
            hb["workflow_mode"] = workflow_mode
        if workflow_file != "":
            hb["workflow_file"] = workflow_file
        if workflow_start_ts != "":
            hb["workflow_start_ts"] = workflow_start_ts
        if project_root != "":
            hb["project_root"] = project_root
        if repo_owner != "":
            hb["repo_owner"] = repo_owner
        if deploy_api_url != "":
            hb["deploy_api_url"] = deploy_api_url
        if deploy_api_token != "":
            hb["deploy_api_token"] = deploy_api_token
        if vercel_token_file != "":
            hb["vercel_token_file"] = vercel_token_file
        _save_state()
        return {"status": "updated", "heartbeat_id": heartbeat_id, "config": hb}


@mcp.tool()
def heartbeat_stop(heartbeat_id: str) -> dict:
    with _lock:
        if heartbeat_id not in _heartbeats:
            return {"error": f"Unknown heartbeat_id: {heartbeat_id}"}
        _heartbeats[heartbeat_id]["status"] = "stopped"
        _save_state()

    stop_event = _stop_flags.get(heartbeat_id)
    if stop_event:
        stop_event.set()

    return {"status": "stopped", "heartbeat_id": heartbeat_id}


@mcp.tool()
def heartbeat_log(heartbeat_id: str = "", last_n: int = 20) -> list[dict]:
    if not LOG_FILE.exists():
        return []

    entries = []
    try:
        lines = LOG_FILE.read_text(encoding="utf-8").strip().splitlines()
        for line in reversed(lines):
            try:
                entry = json.loads(line)
            except Exception:
                continue
            if heartbeat_id and entry.get("heartbeat_id") != heartbeat_id:
                continue
            entries.append(entry)
            if len(entries) >= last_n:
                break
    except Exception:
        return []

    return entries


@mcp.tool()
def heartbeat_delete(heartbeat_id: str) -> dict:
    heartbeat_stop(heartbeat_id)
    with _lock:
        _heartbeats.pop(heartbeat_id, None)
        _stop_flags.pop(heartbeat_id, None)
        _threads.pop(heartbeat_id, None)
        _save_state()
    return {"status": "deleted", "heartbeat_id": heartbeat_id}


_load_state()

if __name__ == "__main__":
    mcp.run()
