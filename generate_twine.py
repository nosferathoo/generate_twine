#!/usr/bin/env python3
import argparse
import sys
import io
import json
import re
import os
import csv
import glob
import shutil
from collections import defaultdict, deque

import requests


# ============================================================
#  ULTRA-SKOMPRESOWANE PROMPTY
# ============================================================

def build_common_instructions(min_passages: int) -> str:
    """
    Bardzo skrócone zasady + dodatkowe twarde zakazy (bezużyteczne stany, [] w endingach, brak ::).
    """
    return f"""
You are an expert Twine/Twee interactive fiction author.

GLOBAL:
- Output ONLY valid Twee code (no comments, no markdown).
- Story language = description language.
- NO variables, NO macros, NO <<if>>, NO <<set>>, NO scripting.
- Narrative state = ONLY passage names + link graph.
- Passage names MUST NOT contain '_' anywhere.
- Story must have at least {min_passages} passages.

HEADERS (CRITICAL):
- EVERY piece of story text and EVERY link MUST be inside a passage.
- EVERY passage MUST start with a header line in this exact form:
    :: PassageName
- NEVER output a bare passage name like:
    StoryStart
  without the leading "::".
- The FIRST non-empty line of output MUST be a passage/config header
  starting with "::" (e.g. ":: StoryTitle", ":: StoryData", ":: StoryStart").
- Do NOT output ANY free text or links before the first "::" header.

PASSAGE NAMES (LOCATION + STATE TOKENS):
- Form:  LocationName[-@Token1-@Token2-...]
- LocationName:
  - Everything before the first '@'-prefixed token. May contain hyphens, e.g.
    Skybreaker-Sublevel1-Lab, Relay-Station-Night, City-Gate.
  - No underscores. Describes where/when this panel happens.

- Complete passage name examples (location + tokens):
    Cave-Interior-@MetMoth-@WithMoth             (met Moth, she is with you)
    Wastes-Edge-@HasFragment1-@JoinedNomads      (first fragment obtained, joined Nomads)
    Skybreaker-Lab-@MetMoth-@MetLyra-@SavedLyra-@HasFragment2
    City-Gate-@WithMoth-@JoinedLegion-@HasFragment1-@HasFragment2
  Bare location names with NO tokens (e.g. "Cave-Interior") are ONLY valid before
  any state has been established. Every passage after the first state-changing choice
  MUST carry all applicable tokens accumulated so far.

- State tokens (anywhere after the location):
  - EVERY state token MUST be prefixed with '@' AND preceded by '-', e.g. -@WithLyra, -@HasKeycard.
  - NEVER attach '@' directly to a word without a preceding '-': write -@Token NOT Word@Token.
  - The '@' prefix is the ONLY thing that marks a part as a state token vs. location.
  - Encode ONLY meaningful facts about characters, items, factions, etc.
  - Use short, clear flags, for example:
    - @MetCharacterA, @WithCharacterA, @LostCharacterA, @LeftCharacterABehind
    - @HasItemKeycard, @LostItemKeycard, @LeftItemKeycardBehind
    - @JoinedFactionA, @JoinedFactionB, @BetrayedFactionA, @NeutralFaction

- ABSENCE OF A TOKEN = default:
  - If there is NO token like @WithCharacterX or @MetCharacterX, then the player
    has NOT met that character and is NOT accompanied by them.
  - If there is NO token like @HasItemSomething, then the player does NOT carry
    that item.
  - Do NOT create negation tokens for the default state.

- FORBIDDEN / USELESS TOKENS (NEVER USE AS STATE TOKENS):
  - Tokens that only mean “nothing” or “alone” without adding information, e.g.:
    @Alone, @Solo, @ByYourself, @Single, @NoCompanion, @NoCompanions,
    @EmptyInventory, @NoItems, @Default, @Normal, @Generic, @None, @Nothing, @Standard.
  - Tokens that are generic negations of items or characters, e.g.:
    @NoItem, @NoItemA, @NoWeapon, @NoKey, @WithoutItem, @WithoutKey,
    @WithoutCharacter, @WithoutCompanion, @WithoutAlly, @WithoutX.
  - Do NOT encode “being alone” or “not having something” using tokens like
    @Alone, @NoItemX, @WithoutCharacterX, or similar.
  - If the player is alone, just omit @WithCharacterX / @MetCharacterX tokens.
  - If the player lacks an item, just omit @HasItemX and only add explicit
    negative tokens in concrete, important situations (@LostItemX, @LeftItemXBehind).

STATE TOKEN CONSERVATION (CRITICAL, GENERALIZED):
- Treat state tokens as a CONSERVED STATE between passages.
- When you create a link from a source passage S to a target passage T:
  - By DEFAULT, T MUST carry forward ALL relevant persistent tokens from S.
  - Do NOT “forget” tokens for characters/items/factions unless the choice explicitly changes them.

- Persistent token families (examples):
  - Characters: @MetX persists forever once gained; @WithX persists until explicitly separated; @LostX/@LeftXBehind persists once applied.
  - Items: @HasItemX persists until explicitly lost/surrendered; @LostItemX/@LeftItemXBehind persists once applied.
  - Factions: @JoinedFactionX/@NeutralFaction persists until explicitly changed; @BetrayedFactionX persists once applied.

- Allowed token changes ONLY if the choice narrative justifies it:
  - Meeting a character: add @MetX (and optionally @WithX if they join right now).
  - Joining / leaving / losing a companion: add/remove @WithX only when the text shows it.
  - Obtaining an item: add @HasItemX only after obstacles/choice.
  - Losing/surrendering/leaving an item: remove @HasItemX AND add @LostItemX or @LeftItemXBehind (choose the appropriate one).
  - Changing allegiance: swap faction tokens only when the text shows the change (e.g., @JoinedFactionA -> @BetrayedFactionA + @JoinedFactionB).

- Never drop tokens “accidentally”:
  - If S contains @MetLyra, then T must also contain @MetLyra unless the player literally forgets/gets amnesia (avoid).
  - If S contains @HasMapFragment, do NOT link to a target that lacks @HasMapFragment unless the choice is surrender/lose/leave it.

TOKEN ACQUISITION OBLIGATION (CRITICAL):
- The MOMENT a state changes, the passage where that happens MUST include the token:
  - Character first met → passage name MUST include -@MetCharacterName.
  - Companion joins → passage name MUST include -@WithCompanionName.
  - Item acquired → passage name MUST include -@HasItemName.
  - Faction joined → passage name MUST include -@JoinedFactionName.
  - Moral/plot decision made → passage name MUST include -@MoralDecisionToken.
- ALL passages reachable downstream from that point MUST carry the token UNLESS
  the state explicitly changes (companion leaves, item lost, allegiance changed, etc.).
- Do NOT “wait until later” to add a token — add it at the EARLIEST passage where
  the state becomes true and carry it forward from there.
- A passage that references a character/item/faction without including the
  corresponding token in its name is a defect.

PASSAGE = COMIC PANEL:
- One passage = one clear panel:
  - one location (LocationName),
  - one concrete moment,
  - one immediate situation.
- Time flows BETWEEN passages, not inside one long paragraph.
- Do NOT compress several major actions (travel, entering area, finding & taking a key item)
  into a single passage. Use 2–3+ passages for important steps.

PASSAGE CONTENT (CRITICAL):
- EVERY passage MUST contain at least ONE line of descriptive narrative text
  BEFORE any links.
- A passage MUST NOT consist only of choices/links.
- The descriptive text MUST clearly establish:
  - where the player is,
  - what is happening right now,
  - what the player perceives (e.g. sights, sounds, tension, threats).
- Do NOT use a single generic filler sentence (e.g. "You are here.") as the only text.
  The description must meaningfully set up the situation before the choices.

START / PROLOGUE (CRITICAL):
- There MUST be a passage named: StoryStart
- StoryStart MUST contain a longer world introduction BEFORE any choices:
  - at least 8–12 lines of narrative text (or 2–3 solid paragraphs),
  - establish: setting, stakes, immediate goal, and tone.
- Do NOT introduce any major character by name in StoryStart unless the name is also introduced properly (see CHARACTER INTRODUCTION rules below).
- StoryStart must end with 2–4 meaningful choices.

CHARACTER INTRODUCTION (CRITICAL):
- A character name MUST NOT appear in passage text unless:
  (A) the passage name contains @MetCharacterName OR @WithCharacterName, OR
  (B) the character was already introduced earlier in the story via a passage whose name contains @MetCharacterName.
- The FIRST time a character appears by name, it MUST happen in a dedicated “meeting” passage whose name includes @MetCharacterName.
- In that first meeting passage, the text MUST clearly show how/why you meet them (not “they’re here already”).
- After the meeting:
  - Use @WithCharacterName ONLY if the character is physically accompanying the player.
  - If @MetCharacterName is present but @WithCharacterName is absent, the character may be known but not present.
- Never “teleport” characters into scenes: if a passage implies they arrive, create an intermediate passage showing the arrival/encounter.

FACTION / ITEM / MORAL STATE INTRODUCTION (same strictness as CHARACTER INTRODUCTION):
- Faction allegiance: the passage where the player FIRST commits to a faction MUST include
  @JoinedFactionName in its name. All subsequent passages in that branch MUST carry it.
- Key items: the passage where a key item is FIRST obtained MUST include @HasItemName in
  its name. All subsequent passages MUST carry @HasItemName until the item is lost.
- Moral/plot decisions: the passage where a critical choice is finalized (save/abandon,
  destroy/preserve, commit to an ending path) MUST include the corresponding moral token
  (e.g., @SavedLyra, @AbandonedLyra, @MoralRestoration, @MoralDominion). All subsequent
  passages in that branch MUST carry it.
- These tokens are NOT decorative — they are the primary mechanism tracking story state.
  Omitting them from passage names is the same class of defect as omitting @MetX for
  a character who appears in the text.

ITEMS / GOALS:
- Important items/goals must NOT just lie around unguarded in the same passage where they appear.
- Reaching/obtaining a key item should involve:
  - noticing or being told,
  - approaching through danger/obstacles,
  - dealing with guards/traps/locks/moral choices,
  - THEN obtaining or failing to obtain it.

LINKS:
- Allowed format ONLY: [[Text->PassageName]]
- NO spaces around '->'.
- Links Text MUST be descriptive and CAN'T be empty.
- Each link on its own line (one line = one choice).
- Descriptive text MUST appear before the first link in every passage.
- All link targets MUST exist as passages.
- OUTSIDE OF LINKS, NEVER USE '[' or ']' in the story text.
  - No decorative [[THE END]], no brackets used as styling.

ENDINGS:
- Ending passages MUST have names starting with:  Ending-
- Ending passages MUST:
  - have NO outgoing links at all,
  - contain NO '[' or ']' characters in the body (plain text ending only).
- Include at least one good/satisfying ending and at least three bad endings
  (death/failure/etc.).

STORY VOCABULARY (REQUIRED):
- Output a passage named exactly: StoryVocabulary
- It MUST appear before StoryStart in the output.
- List every @token you plan to use in this story, one per line:
    @TokenName: one-line description of what this state means
  Example:
    @JoinedLegion: player has allied with the Steel Legion
    @SavedLyra: player rescued Lyra instead of abandoning her
    @HasFragment2: second map fragment obtained
    @MoralRestoration: player committed to restoring the world
- Include tokens for: companion states, faction choices, key items, moral/plot decisions, endings.
- Do NOT include forbidden/negation tokens (see above).
- This passage has no links. It is metadata only.

CONSISTENCY & BRANCHING:
- No contradictions: text in a passage must match the state encoded in its name
  and all routes leading there.
- Do NOT mention characters/items that are not guaranteed by state tokens and
  previous links.
- Symmetric states (similar tokens) may converge to shared passages.
- Asymmetry (very different or missing tokens converging into a passage whose
  name encodes a specific state) is suspicious and should be avoided or fixed.

GRAPH RULES:
- NO endless closed cycles: the player must never be trapped in a loop with no exit.
- Backtracking loops allowed only if there is an exit to progress from at least one node.
- EVERY non-ending passage must be able to reach an Ending- eventually.
- No non-ending dead-ends.

VERIFY BEFORE OUTPUT:
- All links valid and formatted correctly.
- No '[' or ']' in non-link text (and none at all in Ending- passages).
- No broken links.
- No passages whose body is empty or consists ONLY of links.
- Descriptive text ALWAYS appears before links in every passage.
- No non-ending dead-ends.
- No bad cycles with no exit.
- No bare passage names without '::' (e.g. 'StoryStart' must be ':: StoryStart').
- TOKEN COVERAGE: For each passage, identify which @tokens from StoryVocabulary should
  apply to ALL routes leading there (characters met, items held, factions joined, moral
  choices made). Ensure every applicable token appears in the passage name. A missing token
  is a defect — fix the passage name before outputting.
"""

def build_prompt(description: str, min_passages: int) -> str:
    return f"""
{build_common_instructions(min_passages)}

Create a full Twine/Twee story satisfying ALL rules above.

Description:
\"\"\"{description.strip()}\"\"\"
""".strip()


def build_narrative_instructions(min_passages: int) -> str:
    """
    Tier 2: compact instructions for missing-passage generation.
    Drops comic-panel philosophy, prologue/StoryStart rules, and item-pacing
    detail — keeps everything needed to write syntactically and narratively
    correct new passages.
    """
    return f"""
You are an expert Twine/Twee interactive fiction author.

GLOBAL:
- Output ONLY valid Twee code (no comments, no markdown).
- Story language = description language.
- NO variables, NO macros, NO <<if>>, NO <<set>>, NO scripting.
- Narrative state = ONLY passage names + link graph.
- Story must have at least {min_passages} passages.

HEADERS:
- EVERY passage MUST start with: :: PassageName
- First non-empty output line MUST be a :: header.
- Do NOT output bare passage names without ::.

PASSAGE NAMES:
- Form: LocationName[-@Token1-@Token2-...]
- LocationName may contain hyphens (e.g. Skybreaker-Sublevel1-Lab). No underscores.
- State tokens MUST be prefixed with '@' AND preceded by '-', e.g. -@MetLyra, -@WithLyra, -@HasKeycard.
- NEVER write Word@Token — always write Word-@Token.
- The '-@' separator is the only distinction between location parts and state tokens.
- Absence of @Token = default/negative state. No negation tokens (@NoX, @WithoutX, @Alone, etc.).

TOKEN CONSERVATION:
- When passage S links to T, T MUST carry ALL @tokens from S unless the narrative explicitly changes them.
- @MetX persists forever once gained.
- @WithX persists until the companion is explicitly separated.
- @HasItemX persists until explicitly lost; then remove it and add @LostItemX or @LeftItemXBehind.
- Never drop tokens "accidentally".

CHARACTER INTRODUCTION:
- A character name MUST NOT appear in text unless the passage name contains @MetCharacterName or @WithCharacterName, or that character was introduced in an earlier passage with @MetCharacterName.
- First meeting MUST be in a dedicated passage whose name includes @MetCharacterName.
- Use @WithCharacterName ONLY when the character is physically present.

PASSAGE CONTENT:
- Every passage MUST have at least one line of descriptive text BEFORE any links.
- A passage MUST NOT consist only of links.

LINKS:
- Format: [[Text->PassageName]] only. No spaces around ->.
- Each link on its own line. Descriptive text before links.
- All link targets must exist as passages.
- Never use [ or ] outside of links.

ENDINGS:
- Ending passage names start with: Ending-
- Ending passages: no outgoing links, no [ or ] in body.

GRAPH RULES:
- No trap cycles (loops the player cannot escape).
- Every non-ending passage must be able to reach an Ending-.
- No non-ending dead-ends.

CONSISTENCY:
- Passage text must match its @tokens and all routes leading to it.
- Do not mention characters/items not guaranteed by @tokens.
""".strip()


def build_structural_instructions(min_passages: int) -> str:
    """
    Tier 3: minimal instructions for structural patch calls (cycles, dead-ends,
    asymmetries). The LLM is only editing a few specific passages, not authoring
    new narrative, so only syntax, token, and graph rules are needed.
    """
    return """
You are editing specific passages in a Twine/Twee interactive fiction story.

SYNTAX:
- Every passage header: :: PassageName (on its own line)
- Links: [[Descriptive text->PassageName]] only. No spaces around ->.
- Each link on its own line. Descriptive text must appear before any links.
- No macros, no variables, no <<if>>, no <<set>>.
- Never use [ or ] outside of links.

PASSAGE NAMES:
- Form: LocationName[-@Token1-@Token2-...]
- LocationName may contain hyphens (e.g. Skybreaker-Sublevel1-Lab). No underscores.
- State tokens MUST be prefixed with '@' AND preceded by '-', e.g. -@WithLyra, -@HasKeycard.
- NEVER write Word@Token — always write Word-@Token.
- Absence of @Token = default/negative state. No negation tokens (@NoX, @WithoutX, @Alone).

TOKEN CONSERVATION:
- When passage S links to T, T must carry ALL @tokens from S unless the narrative explicitly changes them.
- Do not drop tokens accidentally when rewriting or renaming passages.

ENDINGS:
- Ending passage names start with: Ending-
- Ending passages: no outgoing links, no [ or ] in body.

GRAPH RULES:
- No trap cycles: every strongly-connected group must have at least one exit toward progress.
- Every non-ending passage must be able to reach an Ending-.
- No non-ending dead-ends.
""".strip()


def _vocab_block(vocabulary: str | None) -> str:
    if not vocabulary:
        return ""
    return f"""
STORY TOKEN VOCABULARY (defined at generation time — use these tokens consistently):
{vocabulary}
"""


def build_fix_prompt(description: str, existing_twee: str, missing_passages, min_passages: int, compact: bool = False, vocabulary: str | None = None) -> str:
    missing_list = "\n".join(f"- {m}" for m in missing_passages)
    instructions = build_narrative_instructions(min_passages) if compact else build_common_instructions(min_passages)
    return f"""
{instructions}
{_vocab_block(vocabulary)}
Description:
\"\"\"{description.strip()}\"\"\"

Existing story:
\"\"\"{existing_twee}\"\"\"

Missing passages:
{missing_list}

TASK (MISSING PASSAGES ONLY):
- DO NOT modify or repeat existing passages.
- For EACH missing name output EXACTLY ONE Twee passage.
- DO NOT invent new passage names beyond the missing list.
- Use valid Twee headers and links (respect all global rules).
- Text must match the world + state naming logic.

OUTPUT:
- ONLY the missing passages.
""".strip()


def _patch_instructions(min_passages: int, compact: bool = False, vocabulary: str | None = None) -> str:
    """
    Wspólny fragment dla wszystkich promptów patchowych.
    """
    common = build_structural_instructions(min_passages) if compact else build_common_instructions(min_passages)
    return f"""
{common}
{_vocab_block(vocabulary)}

IMPORTANT: RETURN ONLY A PATCH, NOT THE FULL STORY.

PATCH FORMAT (PASSAGE-LEVEL EDITS):
- To MODIFY an existing passage:
  - Output its FULL header + body, e.g.:
      :: PassageName
      (full body)

- To ADD a new passage:
  - Same: full header + body.

- To DELETE a passage:
  - Output only a single header line:
      :: NameOfDeletedPassage
    with NO body (no text, no blank line, nothing).

- To RENAME a passage (header + all incoming links updated automatically):
  - Output a single directive line:
      :: RENAME OldPassageName -> NewPassageName
    with NO body. The system renames the header and rewrites every
    [[...->OldPassageName]] link in the story automatically.
  - Use this when only the name changes and the body stays the same.

RULES FOR PATCH:
- DO NOT output any unchanged passages.
- DO NOT output prose explanations, comments, markdown, or code fences.
- Obey all naming, brackets, link and story rules from the common instructions.
"""


def build_cycles_fix_prompt(description: str,
                            existing_twee: str,
                            cycles,
                            min_passages: int,
                            compact: bool = False,
                            vocabulary: str | None = None) -> str:
    patch_common = _patch_instructions(min_passages, compact, vocabulary)

    cycles_lines = []
    for i, cycle in enumerate(cycles, 1):
        arrow = " -> ".join(cycle + [cycle[0]]) if cycle else ""
        cycles_lines.append(f"- Cycle {i}: {arrow}")
    cycles_block = "\n".join(cycles_lines) if cycles_lines else "None"

    return f"""
{patch_common}

Description:
\"\"\"{description.strip()}\"\"\"

Current story:
\"\"\"{existing_twee}\"\"\"

STRUCTURAL PROBLEM (CYCLES):
- Bad cycles detected (player can enter, but cannot escape to progress/endings):
{cycles_block}

TASK:
- Break or restructure these cycles so that:
  - no closed loop traps the player forever,
  - every cycle gets at least one exit toward progress and eventually an Ending-,
  - or is replaced by an acyclic structure.
- You MAY adjust links, split passages, rename or delete problematic passages.

OUTPUT:
- ONLY a patch in the specified PATCH FORMAT.
""".strip()


def build_dead_fix_prompt(description: str,
                          existing_twee: str,
                          dead_ends,
                          min_passages: int,
                          compact: bool = False,
                          vocabulary: str | None = None) -> str:
    patch_common = _patch_instructions(min_passages, compact, vocabulary)

    dead_block = "\n".join(f"- {name}" for name in dead_ends) if dead_ends else "None"

    return f"""
{patch_common}

Description:
\"\"\"{description.strip()}\"\"\"

Current story:
\"\"\"{existing_twee}\"\"\"

STRUCTURAL PROBLEM (DEAD-ENDS):
- The following passages CANNOT reach any Ending- and are not endings themselves:
{dead_block}

TASK:
- For every passage above, ensure the player can eventually reach at least one Ending-.
- Non-ending passages must not be terminal dead-ends.
- You MAY add passages, change links, rename or delete passages as needed,
  while keeping the story and state-encoding coherent.

OUTPUT:
- ONLY a patch in the specified PATCH FORMAT.
""".strip()


def build_asym_fix_prompt(description: str,
                          existing_twee: str,
                          asymmetries,
                          min_passages: int,
                          compact: bool = False,
                          vocabulary: str | None = None) -> str:
    patch_common = _patch_instructions(min_passages, compact, vocabulary)

    def _tokens(name):
        return set(p for p in name.split('-') if p.startswith('@'))

    if asymmetries:
        lines = []
        for target, probable, suspect in asymmetries:
            target_tokens = _tokens(target)
            prob_s = ", ".join(probable) if probable else "none"
            susp_entries = []
            for s in suspect:
                missing = sorted(target_tokens - _tokens(s))
                missing_str = ", ".join(missing) if missing else "unknown"
                susp_entries.append(f"{s} (missing tokens: {missing_str})")
            susp_s = "; ".join(susp_entries) if susp_entries else "none"
            lines.append(
                f"- Target: {target}\n"
                f"    Probable correct sources: {prob_s}\n"
                f"    Suspect sources: {susp_s}"
            )
        asym_block = "\n".join(lines)
    else:
        asym_block = "None"

    return f"""
{patch_common}

Description:
\"\"\"{description.strip()}\"\"\"

Current story:
\"\"\"{existing_twee}\"\"\"

STRUCTURAL PROBLEM (ASYMMETRIC CONVERGENCE):
- Targets with inconsistent incoming states (naming-based asymmetries):
{asym_block}

INTERPRETATION:
- For each target, some sources have state tokens matching it well (probable),
  others have fewer/different tokens (suspect). The missing tokens listed above
  are the exact tokens the suspect source lacks compared to the target.

TASK — for each suspect source, choose EXACTLY ONE of these fixes:

A) RENAME the suspect source (if its narrative text already introduces the missing
   tokens — e.g. the passage is where the companion joins or the item is gained):
   - Output a single directive: :: RENAME OldName -> NewName
     (append the missing tokens to the old name to form the new name).
   - The system handles renaming the header and updating all incoming links.
   - Only include additional passage edits if the body also needs changing.

B) REROUTE the suspect source (if it does NOT introduce the missing tokens — the
   state truly differs):
   - Change its outgoing link to a passage that matches its own token set
     (without the missing tokens). Create that target passage if it does not exist.
   - Do NOT link a passage to a target that has tokens the source lacks.

Choose A or B based on the narrative content of the suspect passage.
Enforce state consistency purely via passage naming and link graph (no variables).

OUTPUT:
- ONLY a patch in the specified PATCH FORMAT.
""".strip()


# ============================================================
#  PARSING TWEE
# ============================================================

PASSAGE_HEADER_RE = re.compile(r"^::\s*([^\n\[]+)", re.MULTILINE)
LINK_RE = re.compile(r"\[\[(.+?)\]\]")


def parse_passages_and_links(twee_text: str):
    """
    Used for analysis only (links, graph). Works on existing_twee.
    """
    passages = []
    for m in PASSAGE_HEADER_RE.finditer(twee_text):
        name = m.group(1).strip()
        start = m.end()
        passages.append((name, start))

    spans = []
    for i, (name, start) in enumerate(passages):
        end = passages[i + 1][1] if i + 1 < len(passages) else len(twee_text)
        spans.append((name, start, end))

    links = defaultdict(list)
    for name, start, end in spans:
        body = twee_text[start:end]
        for m in LINK_RE.finditer(body):
            inner = m.group(1)
            if "->" in inner:
                target = inner.rsplit("->", 1)[1].strip()
            elif "|" in inner:
                target = inner.rsplit("|", 1)[1].strip()
            else:
                target = inner.strip()
            links[name].append(target)

    return spans, links


def extract_passage_spans(twee_text: str):
    """
    Return detailed spans including header start, body start, end.

    Output: list of tuples
      (name, header_start, body_start, end)
    """
    matches = list(PASSAGE_HEADER_RE.finditer(twee_text))
    spans = []

    if not matches:
        return spans

    for i, m in enumerate(matches):
        name = m.group(1).strip()
        header_start = m.start()
        next_header_start = matches[i + 1].start() if i + 1 < len(matches) else len(twee_text)

        newline_pos = twee_text.find("\n", header_start, next_header_start)
        if newline_pos == -1:
            header_line_end = next_header_start
        else:
            header_line_end = newline_pos

        body_start = header_line_end + 1 if header_line_end < next_header_start else next_header_start
        spans.append((name, header_start, body_start, next_header_start))

    return spans


def strongly_connected_components(graph):
    """
    Tarjan SCC algorithm.
    Returns a list of components, each is a list of nodes.
    """
    index = 0
    indices = {}
    lowlink = {}
    stack = []
    on_stack = set()
    components = []

    def strongconnect(v):
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)

        for w in graph.get(v, []):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            components.append(comp)

    for v in graph.keys():
        if v not in indices:
            strongconnect(v)

    return components


def find_cycles(graph):
    """
    Find ONLY bad cycles:
    - strongly connected components that contain a cycle
    - AND have an incoming edge from outside
    - AND have no outgoing edge to outside.
    """
    bad_cycles = []
    sccs = strongly_connected_components(graph)

    for comp in sccs:
        comp_set = set(comp)

        if len(comp) == 1:
            n = comp[0]
            if n not in graph.get(n, []):
                continue

        has_incoming_from_outside = False
        has_outgoing_to_outside = False

        for src, targets in graph.items():
            for tgt in targets:
                src_in = src in comp_set
                tgt_in = tgt in comp_set
                if not src_in and tgt_in:
                    has_incoming_from_outside = True
                if src_in and not tgt_in:
                    has_outgoing_to_outside = True

        if has_incoming_from_outside and not has_outgoing_to_outside:
            bad_cycles.append(comp)

    return bad_cycles


def compute_dead_ends(passages, graph):
    endings = [p for p in passages if p.startswith("Ending-")]
    if not endings:
        return endings, sorted(passages)

    rev = defaultdict(list)
    for src, tgts in graph.items():
        for t in tgts:
            rev[t].append(src)

    can_reach = set(endings)
    q = deque(endings)

    while q:
        n = q.popleft()
        for p in rev.get(n, []):
            if p not in can_reach:
                can_reach.add(p)
                q.append(p)

    dead = sorted(p for p in passages if p not in can_reach)
    return endings, dead


def _tokens_from_name(name: str):
    """
    Extract state tokens from a passage name.

    Uses regex to find every @Token pattern anywhere in the name, so tokens
    work whether written as -@Token or PassageName@Token (both are accepted).

    Filtered out (encoding absence / negation — invalid token forms):
    - tokens containing 'Alone' or 'Solo'
    - tokens starting with 'Without'
    - tokens starting with 'No' + capital letter (NoItem, NoKey…)
    """
    filtered = set()
    for m in re.finditer(r'@([A-Za-z][A-Za-z0-9]*)', name):
        clean = m.group(1)
        if not clean:
            continue
        if "Alone" in clean or "Solo" in clean:
            continue
        if clean.startswith("Without"):
            continue
        if clean.startswith("No") and len(clean) > 2 and clean[2].isupper():
            continue
        filtered.add(clean)
    return filtered


def detect_symmetries(passages, graph):
    reverse_graph = defaultdict(list)
    for src, targets in graph.items():
        for tgt in targets:
            reverse_graph[tgt].append(src)

    symmetries = []

    for target, sources in reverse_graph.items():
        if len(sources) < 2:
            continue

        target_tokens = _tokens_from_name(target)
        if not target_tokens:
            continue

        common_sets = []
        valid = True
        for src in sources:
            src_tokens = _tokens_from_name(src)
            common = target_tokens & src_tokens
            if not common:
                valid = False
                break
            common_sets.append(frozenset(common))

        if not valid:
            continue

        unique_common = set(common_sets)
        if len(unique_common) != 1:
            continue

        symmetries.append((target, sorted(sources)))

    return symmetries


def detect_asymmetries(passages, graph, detect_weak_symmetries: bool = False):
    """
    Detect naming-based asymmetries.

    Two kinds of issues are reported:

    1) Mixed overlap with target tokens (old behaviour):
       - For a given target, different sources have different-size overlaps
         with target's token set (some "probable", some "suspect").

    2) (Optional) Weak symmetry / missing target tokens:
       - All incoming sources share at least one token X
       - but the target's name does NOT contain X.
       Enabled only when detect_weak_symmetries=True.
       NOTE: this new case is NOT applied to targets whose name starts with "Ending-".
    """
    reverse_graph = defaultdict(list)
    for src, targets in graph.items():
        for tgt in targets:
            reverse_graph[tgt].append(src)

    asymmetries = []

    for target, sources in reverse_graph.items():
        if len(sources) < 2:
            continue
            
        #if target.startswith("Ending-"):
        #    continue

        target_tokens = _tokens_from_name(target)
        src_tokens_map = {src: _tokens_from_name(src) for src in sources}

        recorded = False  # avoid double-reporting the same target

        # ----------------------------------------------------------
        # 1) ORIGINAL CASE: heterogeneous overlap with target tokens
        # ----------------------------------------------------------
        if target_tokens:
            common_map = {}
            for src, src_tokens in src_tokens_map.items():
                common = target_tokens & src_tokens
                common_map[src] = (common, len(common))

            common_sets = {frozenset(v[0]) for v in common_map.values()}

            if len(common_sets) > 1:
                max_common_size = max(count for (_, count) in common_map.values())
                if max_common_size > 0:
                    probable = []
                    suspect = []
                    for src, (common, cnt) in common_map.items():
                        if cnt == max_common_size and cnt > 0:
                            probable.append(src)
                        else:
                            suspect.append(src)

                    if probable and suspect:
                        asymmetries.append((target, sorted(probable), sorted(suspect)))
                        recorded = True

        # ----------------------------------------------------------
        # 2) OPTIONAL CASE: weak symmetry (sources share tokens missing in target)
        # ----------------------------------------------------------
        if (
            detect_weak_symmetries
            and (not recorded)
        ):
            shared_tokens = None
            for _, toks in src_tokens_map.items():
                if shared_tokens is None:
                    shared_tokens = set(toks)
                else:
                    shared_tokens &= toks

            if shared_tokens:
                missing_in_target = shared_tokens - target_tokens
                if missing_in_target:
                    # "probable" empty, "suspect" = all sources (as in your current behaviour)
                    asymmetries.append((target, [], sorted(sources)))

    return asymmetries


SPECIAL_META_PASSAGES = {"StoryTitle", "StoryData", "StoryVocabulary"}


def extract_story_vocabulary(twee_text: str) -> str | None:
    """Return the body of :: StoryVocabulary if present, else None."""
    m = re.search(r"^::\s*StoryVocabulary\s*\n(.*?)(?=^::|\Z)", twee_text,
                  re.MULTILINE | re.DOTALL)
    if not m:
        return None
    body = m.group(1).strip()
    return body if body else None


def analyze_twee(text: str, detect_weak_symmetries: bool = False):
    spans, links = parse_passages_and_links(text)

    # Wszystkie znalezione nagłówki
    all_passages = set(n for n, _, _ in spans)

    # Wywalamy meta–passages z analizy strukturalnej
    meta = SPECIAL_META_PASSAGES
    passages = all_passages - meta

    # Zbieramy link-targety, ale ignorujemy meta–passages
    link_targets = []
    for tlist in links.values():
        for t in tlist:
            if t in meta:
                continue
            link_targets.append(t)

    # Do undefined nie zaliczamy meta–passages
    known = passages | meta
    undefined = sorted({t for t in link_targets if t not in known})

    # Budujemy graf tylko na "normalnych" passages
    graph = {p: [] for p in passages}
    for p in passages:
        graph[p] = [t for t in links.get(p, []) if t in passages]

    cycles = find_cycles(graph)
    endings, dead_ends = compute_dead_ends(passages, graph)
    asymmetries = detect_asymmetries(passages, graph, detect_weak_symmetries)

    return passages, link_targets, undefined, graph, endings, cycles, dead_ends, asymmetries

# ============================================================
#  LOCAL CONTEXT EXTRACTION
# ============================================================

def extract_token_vocabulary(passages) -> str:
    """Collect unique @-prefixed state tokens from all passage names."""
    tokens = set()
    for name in passages:
        for m in re.finditer(r'@([A-Za-z][A-Za-z0-9]*)', name):
            tokens.add('@' + m.group(1))
    return ', '.join(sorted(tokens)) if tokens else '(none)'


def find_passage_predecessors(twee_text: str, target_names) -> set:
    """Return existing passage names that have a link to any of target_names."""
    _, links = parse_passages_and_links(twee_text)
    target_set = set(target_names)
    return {src for src, targets in links.items()
            if any(t in target_set for t in targets)}


def extract_local_context(twee_text: str, seed_names, graph: dict, hops: int = 1) -> str:
    """
    Return a Twee snippet containing only passages reachable from seed_names
    within `hops` steps in either direction of the graph.
    Falls back to the full twee text if no seeds match existing passages.
    """
    spans = extract_passage_spans(twee_text)
    passage_text_order = [(name, h_start, end)
                          for name, h_start, b_start, end in spans]
    existing = {name for name, _, _ in passage_text_order}

    reverse = defaultdict(set)
    for src, targets in graph.items():
        for tgt in targets:
            reverse[tgt].add(src)

    visited = set(seed_names) & existing
    if not visited:
        return twee_text  # no seeds found — return full story as fallback

    frontier = set(visited)
    for _ in range(hops):
        nxt = set()
        for p in frontier:
            nxt.update(graph.get(p, []))
            nxt.update(reverse.get(p, set()))
        nxt = (nxt & existing) - visited
        visited |= nxt
        frontier = nxt

    parts = [twee_text[h_start:end].rstrip('\n')
             for name, h_start, end in passage_text_order
             if name in visited]
    return '\n\n'.join(parts)


def local_story_context(twee_text: str, seeds, graph: dict, passages, hops: int = 1) -> str:
    """Build a context string: relevant passage excerpt + token vocabulary footer."""
    excerpt = extract_local_context(twee_text, seeds, graph, hops)
    vocab = extract_token_vocabulary(passages)
    return f"{excerpt}\n\n[Tokens used in this story: {vocab}]"


# ============================================================
#  APPLYING STRUCTURAL PATCHES
# ============================================================

RENAME_RE = re.compile(r"^::\s*RENAME\s+(.+?)\s*->\s*(.+?)\s*$", re.MULTILINE)


def _apply_renames(twee_text: str, renames: list[tuple[str, str]]) -> str:
    for old, new in renames:
        # rename passage header
        twee_text = re.sub(
            r"^(::[ \t]*)" + re.escape(old) + r"([ \t]*(?:\[.*?\])?[ \t]*$)",
            r"\g<1>" + new + r"\2",
            twee_text,
            flags=re.MULTILINE,
        )
        # update all link targets
        twee_text = twee_text.replace(f"->{old}]]", f"->{new}]]")
    return twee_text


def apply_structural_patch(current_twee: str, patch_twee: str) -> str:
    """
    Apply a structural patch to the current Twee story.

    Patch semantics:
    - Lines matching ``:: RENAME OldName -> NewName`` rename a passage header
      and update every ``[[...->OldName]]`` link in the story. No body needed.
    - For each remaining passage in patch:
      * If its body (after header) is EMPTY/whitespace -> DELETE that passage.
      * Otherwise -> REPLACE or ADD that passage with the patch version.
    """
    # 1) Extract and apply RENAME directives before any other processing
    renames = RENAME_RE.findall(patch_twee)
    if renames:
        current_twee = _apply_renames(current_twee, renames)
        patch_twee = RENAME_RE.sub("", patch_twee)

    orig_spans = extract_passage_spans(current_twee)

    orig_by_name = {}
    orig_order = []
    for name, h_start, b_start, end in orig_spans:
        orig_by_name[name] = (h_start, b_start, end)
        orig_order.append(name)

    patch_spans = extract_passage_spans(patch_twee)

    deleted = set()
    replacements = {}

    for name, h_start, b_start, end in patch_spans:
        body = patch_twee[b_start:end]
        if body.strip() == "":
            deleted.add(name)
        else:
            passage_text = patch_twee[h_start:end].rstrip("\n")
            passage_text = passage_text + "\n"
            replacements[name] = passage_text

    new_parts = []

    # 1) existing passages (preserve order)
    for name in orig_order:
        if name in deleted:
            continue
        if name in replacements:
            new_parts.append(replacements[name])
            del replacements[name]
        else:
            h_start, b_start, end = orig_by_name[name]
            new_parts.append(current_twee[h_start:end])

    # 2) new passages (names not in orig_order)
    for name, passage_text in replacements.items():
        if new_parts:
            last = new_parts[-1]
            if not last.endswith("\n\n"):
                if not last.endswith("\n"):
                    new_parts[-1] = last + "\n"
                new_parts[-1] = new_parts[-1] + "\n"
        new_parts.append(passage_text)

    return "".join(new_parts)


# ============================================================
#  FIX REQUESTS
# ============================================================

def request(model: str, prompt: str, print_response: bool = False) -> str:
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


def request_missing_passages(model, description, current, missing, min_passages, print_prompt, print_response, compact=False, prompt_capture=None, vocabulary=None):
    prompt = build_fix_prompt(description, current, missing, min_passages, compact, vocabulary)
    if prompt_capture is not None:
        prompt_capture.append(prompt)
    if print_prompt:
        print(prompt)
    print("\n--- Requesting missing passages...", file=sys.stderr)
    return request(model, prompt, print_response)


def request_cycles_fix(model, description, current, cycles, min_passages, print_prompt, print_response, compact=False, prompt_capture=None, vocabulary=None):
    prompt = build_cycles_fix_prompt(description, current, cycles, min_passages, compact, vocabulary)
    if prompt_capture is not None:
        prompt_capture.append(prompt)
    if print_prompt:
        print(prompt)
    print("\n--- Requesting CYCLES structural patch...", file=sys.stderr)
    return request(model, prompt, print_response)


def request_dead_fix(model, description, current, dead, min_passages, print_prompt, print_response, compact=False, prompt_capture=None, vocabulary=None):
    prompt = build_dead_fix_prompt(description, current, dead, min_passages, compact, vocabulary)
    if prompt_capture is not None:
        prompt_capture.append(prompt)
    if print_prompt:
        print(prompt)
    print("\n--- Requesting DEAD-ENDS structural patch...", file=sys.stderr)
    return request(model, prompt, print_response)


def request_asym_fix(model, description, current, asymmetries, min_passages, print_prompt, print_response, compact=False, prompt_capture=None, vocabulary=None):
    prompt = build_asym_fix_prompt(description, current, asymmetries, min_passages, compact, vocabulary)
    if prompt_capture is not None:
        prompt_capture.append(prompt)
    if print_prompt:
        print(prompt)
    print("\n--- Requesting ASYMMETRY structural patch...", file=sys.stderr)
    return request(model, prompt, print_response)


# ============================================================
#  VERBOSE LOGGING
# ============================================================

class _TeePrint:
    """Write to two streams simultaneously (used to tee stderr to a log buffer)."""
    def __init__(self, primary, secondary):
        self.primary = primary
        self.secondary = secondary

    def write(self, data):
        self.primary.write(data)
        self.secondary.write(data)

    def flush(self):
        self.primary.flush()
        self.secondary.flush()


def _setup_logs_dir(logs_dir: str, continue_mode: bool):
    if continue_mode:
        os.makedirs(logs_dir, exist_ok=True)
    else:
        if os.path.exists(logs_dir):
            shutil.rmtree(logs_dir)
        os.makedirs(logs_dir)


def _last_logged_round(logs_dir: str) -> int:
    """Return the highest round number already written to logs_dir (0 if none)."""
    nums = []
    for path in glob.glob(os.path.join(logs_dir, "round*_log.txt")):
        m = re.match(r"round(\d+)_log\.txt$", os.path.basename(path))
        if m:
            nums.append(int(m.group(1)))
    return max(nums) if nums else 0


def _write_verbose_round(logs_dir: str, file_round: int, twee_snapshot: str,
                         log_text: str, prompt: str | None, response: str | None):
    prefix = os.path.join(logs_dir, f"round{file_round:03d}")
    try:
        with open(f"{prefix}_current.twee", "w", encoding="utf8") as f:
            f.write(twee_snapshot)
        with open(f"{prefix}_log.txt", "w", encoding="utf8") as f:
            f.write(log_text)
        if prompt is not None:
            with open(f"{prefix}_prompt.txt", "w", encoding="utf8") as f:
                f.write(prompt)
        if response is not None:
            with open(f"{prefix}_response.txt", "w", encoding="utf8") as f:
                f.write(response)
    except Exception as e:
        print(f"WARNING: could not write verbose logs for round {file_round}: {e}",
              file=sys.stderr)


# ============================================================
#  REPORTING & LOGGING
# ============================================================

def print_report(passages,
                 link_targets,
                 undefined,
                 endings,
                 cycles,
                 dead,
                 asymmetries,
                 graph,
                 min_passages,
                 rnd,
                 show_symmetries=False):
    print(f"\n--- REPORT (round {rnd}) ---", file=sys.stderr)
    print(f"Passages: {len(passages)} (min {min_passages})", file=sys.stderr)
    print(f"Links found: {len(link_targets)}", file=sys.stderr)

    if undefined:
        print("Missing passages:", file=sys.stderr)
        for u in undefined:
            print("  -", u, file=sys.stderr)
    else:
        print("No missing passages.", file=sys.stderr)

    print(f"Endings: {len(endings)}", file=sys.stderr)
    for e in endings:
        print("  -", e, file=sys.stderr)

    if cycles:
        print("Cycles detected:", file=sys.stderr)
        for c in cycles:
            print("  -", " -> ".join(c + [c[0]]), file=sys.stderr)
    else:
        print("No cycles.", file=sys.stderr)

    if dead:
        print("Dead-end passages (non-ending):", file=sys.stderr)
        for d in dead:
            print("  -", d, file=sys.stderr)
    else:
        print("No dead-end passages.", file=sys.stderr)

    if show_symmetries:
        symmetries = detect_symmetries(passages, graph)
        if symmetries:
            print("\nSymmetries (targets with multiple similarly-named incoming passages):",
                  file=sys.stderr)
            for target, sources in symmetries:
                print(f"  {target} (linked from {', '.join(sources)})", file=sys.stderr)
        else:
            print("\nNo naming-based symmetries detected.", file=sys.stderr)

    if asymmetries:
        print("\nAsymmetries (targets with inconsistent incoming naming; probable vs suspect links):",
              file=sys.stderr)
        for target, probable, suspect in asymmetries:
            print(f"  {target} (probable from {', '.join(probable)}; "
                  f"suspect from {', '.join(suspect)})",
                  file=sys.stderr)
    else:
        print("\nNo naming-based asymmetries detected.", file=sys.stderr)

    parts = []
    if undefined:
        parts.append(f"{len(undefined)} missing")
    if cycles:
        parts.append(f"{len(cycles)} cycle(s)")
    if dead:
        parts.append(f"{len(dead)} dead-end(s)")
    if asymmetries:
        parts.append(f"{len(asymmetries)} asymmetr(y/ies)")
    summary = ", ".join(parts) if parts else "none"
    print(f"\nIssues to repair: {summary}", file=sys.stderr)


def log_metrics(log_path,
                round_label,
                passages,
                link_targets,
                undefined,
                endings,
                cycles,
                dead,
                asymmetries):
    """
    Dopisuje jeden wiersz do CSV:
    round, passages, links, undefined, endings, cycles, dead, asymmetries
    """
    try:
        with open(log_path, "a", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                round_label,
                len(passages),
                len(link_targets),
                len(undefined),
                len(endings),
                len(cycles),
                len(dead),
                len(asymmetries),
            ])
    except Exception as e:
        print(f"ERROR writing log CSV '{log_path}': {e}", file=sys.stderr)


# ============================================================
#  MAIN
# ============================================================

def main():
    p = argparse.ArgumentParser(
        description="Generate or repair a Twine/Twee story using an LLM."
    )
    p.add_argument("model")
    p.add_argument("filename")
    p.add_argument("-o", "--output", default="output.twee")
    p.add_argument("--min-passages", type=int, default=10)
    p.add_argument("--max-fix-rounds", type=int, default=3)
    p.add_argument("--print-prompt", action="store_true")
    p.add_argument(
        "--print-response",
        action="store_true",
        help="Print the raw LLM response for the initial request and exit (no files, no analysis)."
    )
    p.add_argument(
        "--show-symmetries",
        action="store_true",
        help="Print symmetry report each round (hidden by default)."
    )
    p.add_argument(
        "--detect-weak-symmetries",
        action="store_true",
        help="Enable optional detection of weak symmetries (tokens shared by all sources but missing in target)."
    )
    p.add_argument(
        "--continue",
        dest="continue_mode",
        action="store_true",
        help="Skip initial generation and load existing output file into current story."
    )
    p.add_argument(
        "--log",
        dest="log_path",
        default="log.csv",
        help="CSV log file path (default: log.csv)"
    )
    p.add_argument(
        "--compact-prompts",
        action="store_true",
        help="Use lighter prompts for repair calls: Tier 2 (narrative) for missing passages, "
             "Tier 3 (structural only) for cycles/dead-ends/asymmetry patches."
    )
    p.add_argument(
        "--one-at-a-time",
        action="store_true",
        help="Fix only the first issue per round instead of the full list. "
             "Produces smaller, more focused LLM calls at the cost of more rounds."
    )
    p.add_argument(
        "--local-context",
        action="store_true",
        help="Send only graph-local passage context to repair calls instead of the full story. "
             "Missing-passage fixes receive predecessor passages; structural patches receive "
             "the affected subgraph. Reduces prompt size for smaller LLMs."
    )
    p.add_argument(
        "--world-facts",
        dest="world_facts",
        default=None,
        metavar="FILE",
        help="Short description file (character names, factions, key items) used as the "
             "description in structural patch calls when --local-context is active. "
             "If omitted, the full description file is used for all calls."
    )
    p.add_argument(
        "--verbose-logs",
        action="store_true",
        help="Write per-round files to a logs/ folder: roundXXX_current.twee, "
             "roundXXX_log.txt, and (when a repair is attempted) roundXXX_prompt.txt "
             "and roundXXX_response.txt. Folder is deleted on a fresh run and preserved "
             "with continued numbering on --continue."
    )
    p.add_argument(
        "--logs-dir",
        dest="logs_dir",
        default="logs",
        metavar="DIR",
        help="Directory for verbose per-round logs (default: logs)."
    )

    args = p.parse_args()

    world_facts = None
    if args.world_facts:
        try:
            world_facts = open(args.world_facts, "r", encoding="utf8").read()
        except Exception as e:
            print(f"Cannot read world-facts file '{args.world_facts}': {e}", file=sys.stderr)
            sys.exit(1)

    # Verbose logs setup
    if args.verbose_logs:
        _setup_logs_dir(args.logs_dir, args.continue_mode)

    # Przygotowanie pliku logu
    log_exists = os.path.exists(args.log_path)
    if args.continue_mode:
        # W trybie CONTINUE nie nadpisujemy istniejącego logu; jeśli go nie ma, tworzymy z nagłówkiem
        if not log_exists:
            try:
                with open(args.log_path, "w", encoding="utf8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["round", "passages", "links",
                                     "undefined", "endings", "cycles",
                                     "dead", "asymmetries"])
            except Exception as e:
                print(f"ERROR creating log CSV '{args.log_path}': {e}", file=sys.stderr)
    else:
        # Nowy run bez --continue: nadpisujemy log i piszemy nagłówek
        try:
            with open(args.log_path, "w", encoding="utf8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["round", "passages", "links",
                                 "undefined", "endings", "cycles",
                                 "dead", "asymmetries"])
        except Exception as e:
            print(f"ERROR creating log CSV '{args.log_path}': {e}", file=sys.stderr)

    # Load description
    try:
        description = open(args.filename, "r", encoding="utf8").read()
    except Exception as e:
        print(f"Cannot read input description: {e}", file=sys.stderr)
        sys.exit(1)

    # Option: CONTINUE mode (skip initial generation)
    if args.continue_mode:
        print("\n--- CONTINUE MODE: Loading existing story ---", file=sys.stderr)
        try:
            current = open(args.output, "r", encoding="utf8").read()
        except Exception as e:
            print(f"Cannot read output file '{args.output}': {e}", file=sys.stderr)
            sys.exit(1)
    else:
        # --- INITIAL GENERATION ---
        full_description = (world_facts + "\n\n" + description) if world_facts else description
        prompt = build_prompt(full_description, args.min_passages)

        if args.print_prompt:
            print(prompt)
            #return

        print("\n--- Generating initial story ---", file=sys.stderr)
        story = request(args.model, prompt, args.print_response)
        if not story:
            print("Initial generation returned nothing.", file=sys.stderr)
            sys.exit(1)
        with open(args.output, "w", encoding="utf8") as outf:
            outf.write(story)
        current = story

    # === FIX LOOP ====================================================
    _real_stderr = sys.stderr
    _round_offset = _last_logged_round(args.logs_dir) if args.verbose_logs else 0

    for rnd in range(1, args.max_fix_rounds + 1):
        file_round = rnd + _round_offset
        _twee_snapshot = current  # capture state at start of round
        _log_buf = io.StringIO()
        _prompt_captured: list = []
        _response_captured: list = []

        if args.verbose_logs:
            sys.stderr = _TeePrint(_real_stderr, _log_buf)

        try:
            vocabulary = extract_story_vocabulary(current)

            (passages,
             links,
             undefined,
             graph,
             endings,
             cycles,
             dead,
             asymmetries) = analyze_twee(current, detect_weak_symmetries=args.detect_weak_symmetries)

            print_report(
                passages,
                links,
                undefined,
                endings,
                cycles,
                dead,
                asymmetries,
                graph,
                args.min_passages,
                rnd,
                show_symmetries=args.show_symmetries,
            )

            # logowanie po analizie tej rundy
            log_metrics(
                args.log_path,
                rnd,
                passages,
                links,
                undefined,
                endings,
                cycles,
                dead,
                asymmetries,
            )

            # Exit if everything is OK
            if not undefined and not cycles and not dead and not asymmetries:
                print("\n--- Story OK, no issues left ---", file=sys.stderr)
                break

            # Too many rounds? Stop.
            if rnd == args.max_fix_rounds:
                print("\n--- Max fix rounds reached ---", file=sys.stderr)
                break

            # 1) Fix: Missing passages (local patch)
            if undefined:
                fix_targets = undefined[:1] if args.one_at_a_time else undefined
                if args.local_context:
                    seeds = find_passage_predecessors(current, fix_targets)
                    story_ctx = local_story_context(current, seeds, graph, passages, hops=0)
                else:
                    story_ctx = current
                fix = request_missing_passages(
                    args.model,
                    world_facts or description,
                    story_ctx,
                    fix_targets,
                    args.min_passages,
                    args.print_prompt,
                    args.print_response,
                    args.compact_prompts,
                    prompt_capture=_prompt_captured,
                    vocabulary=vocabulary,
                )
                _response_captured.append(fix)
                if not fix.strip():
                    print("Missing-passages fix returned nothing.", file=sys.stderr)
                    break

                current = apply_structural_patch(current, fix)
                try:
                    with open(args.output, "w", encoding="utf8") as outf:
                        outf.write(current)
                except Exception as e:
                    print(f"Error writing missing passages: {e}", file=sys.stderr)
                    break

                continue

            # 2) Structural fixes: cycles → dead-ends → asymmetries
            patch = ""
            if cycles:
                fix_cycles = cycles[:1] if args.one_at_a_time else cycles
                if args.local_context:
                    seeds = {p for c in fix_cycles for p in c}
                    story_ctx = local_story_context(current, seeds, graph, passages, hops=1)
                else:
                    story_ctx = current
                patch = request_cycles_fix(
                    args.model,
                    world_facts or description,
                    story_ctx,
                    fix_cycles,
                    args.min_passages,
                    args.print_prompt,
                    args.print_response,
                    args.compact_prompts,
                    prompt_capture=_prompt_captured,
                    vocabulary=vocabulary,
                )
            elif dead:
                fix_dead = dead[:1] if args.one_at_a_time else dead
                if args.local_context:
                    story_ctx = local_story_context(current, set(fix_dead), graph, passages, hops=1)
                else:
                    story_ctx = current
                patch = request_dead_fix(
                    args.model,
                    world_facts or description,
                    story_ctx,
                    fix_dead,
                    args.min_passages,
                    args.print_prompt,
                    args.print_response,
                    args.compact_prompts,
                    prompt_capture=_prompt_captured,
                    vocabulary=vocabulary,
                )
            elif asymmetries:
                fix_asymmetries = asymmetries[:1] if args.one_at_a_time else asymmetries
                if args.local_context:
                    seeds = set()
                    for target, probable, suspect in fix_asymmetries:
                        seeds.add(target)
                        seeds.update(probable)
                        seeds.update(suspect)
                    story_ctx = local_story_context(current, seeds, graph, passages, hops=0)
                else:
                    story_ctx = current
                patch = request_asym_fix(
                    args.model,
                    world_facts or description,
                    story_ctx,
                    fix_asymmetries,
                    args.min_passages,
                    args.print_prompt,
                    args.print_response,
                    args.compact_prompts,
                    prompt_capture=_prompt_captured,
                    vocabulary=vocabulary,
                )
            _response_captured.append(patch)

            if not patch or not patch.strip():
                print("Structural patch returned nothing.", file=sys.stderr)
                break

            current = apply_structural_patch(current, patch)
            try:
                with open(args.output, "w", encoding="utf8") as outf:
                    outf.write(current)
            except Exception as e:
                print(f"Error writing structural patch: {e}", file=sys.stderr)
                break

        finally:
            if args.verbose_logs:
                sys.stderr = _real_stderr
                _write_verbose_round(
                    args.logs_dir,
                    file_round,
                    _twee_snapshot,
                    _log_buf.getvalue(),
                    prompt=_prompt_captured[0] if _prompt_captured else None,
                    response=_response_captured[0] if _response_captured else None,
                )

    # Final report + final log
    (passages,
     links,
     undefined,
     graph,
     endings,
     cycles,
     dead,
     asymmetries) = analyze_twee(current, detect_weak_symmetries=args.detect_weak_symmetries)

    print_report(
        passages,
        links,
        undefined,
        endings,
        cycles,
        dead,
        asymmetries,
        graph,
        args.min_passages,
        "FINAL",
        show_symmetries=args.show_symmetries,
    )

    log_metrics(
        args.log_path,
        "FINAL",
        passages,
        links,
        undefined,
        endings,
        cycles,
        dead,
        asymmetries,
    )


if __name__ == "__main__":
    main()
