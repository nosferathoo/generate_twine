#!/usr/bin/env python3
"""
walk_narrative.py — DFS walk of every link in a Twee story, checking each
traversal step for narrative consistency via a local LLM (Ollama).

The LLM maintains a rolling summary of the story so far. Each check sends:
  - current summary
  - current passage + chosen link
  - the passage the link leads to

The LLM responds with OK or ISSUE and updates the summary.
Only passages reachable from StoryStart are visited. Each link (edge) is
followed at most once globally.
"""

import argparse
import json
import re
import sys

import requests

sys.setrecursionlimit(5000)

PASSAGE_HEADER_RE = re.compile(r"^::\s*([^\n\[]+)", re.MULTILINE)
LINK_RE = re.compile(r"\[\[(.+?)\]\]")
LINK_STRIP_RE = re.compile(r"\[\[.*?\]\]")
META_PASSAGES = {"StoryTitle", "StoryData", "StoryVocabulary"}


def parse_twee(text: str):
    """Return (bodies, outgoing) where:
    - bodies:    {name: body_text}
    - outgoing:  {name: [(display_text, target_name), ...]}
    """
    headers = list(PASSAGE_HEADER_RE.finditer(text))
    bodies = {}
    outgoing = {}

    for i, m in enumerate(headers):
        name = m.group(1).strip()
        if name in META_PASSAGES:
            continue
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        body = text[start:end].strip()
        bodies[name] = body

        passage_links = []
        for lm in LINK_RE.finditer(body):
            raw = lm.group(1)
            if "->" in raw:
                display, target = raw.split("->", 1)
            else:
                display = target = raw
            target = target.strip()
            if target not in META_PASSAGES:
                passage_links.append((display.strip(), target))
        outgoing[name] = passage_links

    return bodies, outgoing


def strip_links(body: str) -> str:
    return LINK_STRIP_RE.sub("", body).strip()


def build_check_prompt(summary: str, curr_name: str, curr_body: str,
                       link_text: str, next_name: str, next_body: str) -> str:
    if summary:
        summary_section = f"=== STORY SO FAR ===\n{summary}"
    else:
        summary_section = "=== STORY SO FAR ===\n(story just started)"

    return f"""You are a narrative consistency checker for interactive fiction.

Check the NEXT PASSAGE for consistency with the story so far.
The story so far includes everything in the summary AND everything in the current passage — the current passage is already part of the player's experience.

Flag ONLY these problems:
- A character treated as if the player already knows them — e.g. called by name as a familiar person, spoken to as a companion, sharing implied history — when that character has NOT appeared in the summary or the current passage. A character being introduced for the first time is NOT a problem.
- The player using or relying on a specific item that was not obtained anywhere in the summary or the current passage.
- A direct contradiction with a specific event that was narrated as happening to the player in the summary or the current passage.

Do NOT flag:
- A character appearing or being named for the first time (normal introduction).
- References to characters or items introduced in the current passage.
- NPC dialogue describing the NPC's own past experiences or observations.
- Background world details or rumours that any character might know.

RESPONSE FORMAT (strict, exactly two lines):
Line 1: Either exactly "OK" or "ISSUE: <one or two sentences describing the specific problem>"
Line 2: "SUMMARY: <updated one-paragraph summary of the story so far, including what just happened in the next passage>"

Do NOT add any other text. Do NOT explain consistency. Only report actual problems.

{summary_section}

=== CURRENT PASSAGE ===
:: {curr_name}
{curr_body}
→ player chose: "{link_text}"

=== NEXT PASSAGE ===
:: {next_name}
{next_body}"""


def parse_response(response: str) -> tuple[str, str]:
    """Return (verdict, new_summary).

    verdict is the raw first non-empty line (starts with OK or ISSUE:).
    new_summary is the text after the first SUMMARY: label found, or "" if absent.
    """
    lines = [l.strip() for l in response.splitlines() if l.strip()]
    verdict = lines[0] if lines else ""

    new_summary = ""
    for line in lines:
        if line.upper().startswith("SUMMARY:"):
            new_summary = line[len("SUMMARY:"):].strip()
            break

    return verdict, new_summary


def llm_request(model: str, prompt: str, print_prompt: bool, print_response: bool) -> str:
    if print_prompt:
        print(prompt, flush=True)

    url = "http://localhost:11434/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": True}

    try:
        r = requests.post(url, json=payload, stream=True, timeout=600)
    except Exception as e:
        print(f"ERROR contacting Ollama: {e}", file=sys.stderr)
        return ""

    if r.status_code != 200:
        print(f"LLM ERROR {r.status_code}: {r.text}", file=sys.stderr)
        return ""

    chunks = []
    try:
        for line in r.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except Exception:
                continue
            if "error" in data:
                print(f"LLM ERROR: {data['error']}", file=sys.stderr)
                return ""
            chunk = data.get("response", "")
            chunks.append(chunk)
            if print_response:
                print(chunk, end="", flush=True)
            if data.get("done"):
                break
    except Exception as e:
        print(f"ERROR reading stream: {e}", file=sys.stderr)
        return ""

    if print_response:
        print()
    return "".join(chunks)


def write_report(output_path: str, issues: list):
    """Write all collected issues to the report file.

    issues: list of (route_snapshot, issue_text)
    """
    try:
        with open(output_path, "w", encoding="utf8") as f:
            f.write(f"NARRATIVE ISSUES FOUND: {len(issues)}\n")
            f.write("=" * 60 + "\n\n")
            for idx, (route, issue_text) in enumerate(issues, 1):
                issue_passage = route[-1][0] if route else "unknown"
                f.write(f"ISSUE {idx}: {issue_passage}\n")
                f.write("-" * 60 + "\n")
                f.write(f"{issue_text}\n\n")
                f.write("Route:\n")
                for i, (name, body, link_used) in enumerate(route, 1):
                    if link_used:
                        f.write(f'  → chose: "{link_used}"\n\n')
                    f.write(f"  [{i}] :: {name}\n{body}\n\n")
                f.write("=" * 60 + "\n\n")
        print(f"Report written to: {output_path}", file=sys.stderr)
    except Exception as e:
        print(f"WARNING: could not write report: {e}", file=sys.stderr)


def dfs(start, bodies, outgoing, model, print_prompt, print_response,
        output_path, collect_all):
    visited_edges = set()
    # route entries: (passage_name, body, link_used_to_arrive)
    route = [(start, bodies.get(start, ""), None)]
    checks = [0]
    issues = []

    def recurse(current, summary):
        for display_text, target in outgoing.get(current, []):
            edge = (current, target)
            if edge in visited_edges:
                continue
            if target not in bodies:
                print(f"  WARNING: undefined target '{target}' skipped", file=sys.stderr)
                continue

            visited_edges.add(edge)
            print(f"  {current} → [{display_text}] → {target}", file=sys.stderr)

            route.append((target, bodies[target], display_text))
            checks[0] += 1

            curr_body = strip_links(bodies.get(current, ""))
            next_body = strip_links(bodies[target])
            prompt = build_check_prompt(summary, current, curr_body,
                                        display_text, target, next_body)
            response = llm_request(model, prompt, print_prompt, print_response)

            if not response:
                print("Empty LLM response — aborting.", file=sys.stderr)
                write_report(output_path, issues)
                sys.exit(1)

            verdict, new_summary = parse_response(response)

            if not new_summary:
                # LLM didn't provide a summary; keep the old one
                new_summary = summary

            if verdict.upper().startswith("ISSUE:"):
                print(f"\nNARRATIVE ISSUE at: {target}", file=sys.stderr)
                print(f"Issue: {verdict}", file=sys.stderr)
                issues.append((list(route), verdict))
                if not collect_all:
                    write_report(output_path, issues)
                    sys.exit(1)

            if not target.startswith("Ending-"):
                recurse(target, new_summary)

            route.pop()

    recurse(start, "")
    return checks[0], issues


def main():
    p = argparse.ArgumentParser(
        description="Walk every link in a Twee story and check narrative consistency via LLM."
    )
    p.add_argument("model", help="Ollama model name")
    p.add_argument("twee_file", help="Path to the .twee file")
    p.add_argument(
        "--print-prompt",
        action="store_true",
        help="Print each prompt to stdout before sending.",
    )
    p.add_argument(
        "--print-response",
        action="store_true",
        help="Print each raw LLM response to stdout.",
    )
    p.add_argument(
        "--output",
        default="narrative_issues.txt",
        metavar="FILE",
        help="File to write the issue report to (default: narrative_issues.txt).",
    )
    p.add_argument(
        "--collect-all",
        action="store_true",
        help="Collect all narrative issues instead of stopping at the first one.",
    )

    args = p.parse_args()

    try:
        text = open(args.twee_file, encoding="utf8").read()
    except Exception as e:
        print(f"Cannot read twee file: {e}", file=sys.stderr)
        sys.exit(1)

    bodies, outgoing = parse_twee(text)

    start = next((n for n in bodies if n == "StoryStart" or n.startswith("StoryStart-")), None)
    if start is None:
        print("ERROR: StoryStart passage not found.", file=sys.stderr)
        sys.exit(1)
    if start != "StoryStart":
        print(f"Note: StoryStart passage is named '{start}'", file=sys.stderr)

    total_edges = sum(len(v) for v in outgoing.values())
    print(f"Loaded {len(bodies)} passages, {total_edges} links.", file=sys.stderr)
    print("Walking from StoryStart...\n", file=sys.stderr)

    checked, issues = dfs(
        start, bodies, outgoing, args.model,
        args.print_prompt, args.print_response, args.output,
        args.collect_all,
    )

    if issues:
        print(f"\nDone. {checked} links checked. {len(issues)} issue(s) found.", file=sys.stderr)
        write_report(args.output, issues)
        sys.exit(1)
    else:
        print(f"\nDone. {checked} links checked. No narrative issues found.", file=sys.stderr)


if __name__ == "__main__":
    main()
