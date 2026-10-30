"""
Shared core for the Batch ADetailer / Batch Hires-Fix tabs.

Both tabs work the same refine pipeline over commission/request sets:
    NrM.png -> NrM-hires.png -> NrM-hires-adetailer.png
and share everything that isn't stage-specific: set scanning, revision picking,
dragged-file resolution, default script args, LoRA repair, infotext
inheritance, original-name saving, and batch cancelling. The stage differences
(what counts as an input, what marks it done, which settings prefix) live in
the two Stage records below.

Lives at the extension root: modules/scripts.py adds every extension basedir
to sys.path, so `import batch_adetailer_shared` works from scripts/*.py.
Unlike the scripts (re-executed by load_scripts on every in-process Reload
UI), this module stays cached in sys.modules — the scripts importlib.reload()
it so code edits still land, and the script-args cache below is keyed on the
runner's identity for the same reason.
"""
import base64
import filecmp
import io
import json
import os
import re
import sys
import tempfile
import urllib.request
import weakref

import gradio as gr
from PIL import Image

from modules import images, shared
from modules.infotext_utils import parse_generation_parameters

# A forge link slot (FORGELINK_SLOT is set in its environment) renders the UI and nothing
# else: each image is sent to the owner's Forge (the endpoints under API, in the two tab
# scripts) through forge link's prompt check and GPU queue, and the result is saved here.
# Nothing in a slot may touch the owner's folders: no scan roots, no folder listing, no saving
# beside a source, no export. Those are refused below and hidden in the tabs.
SLOT = os.environ.get("FORGELINK_SLOT", "")
HOST = os.environ.get("FORGELINK_HOST", "http://127.0.0.1:7860")
API = "/batch-processing/v1"

def _patch_select_check():
    """Forge serves an image it already saved straight from disk (modules/ui_tempdir registers
    the file) instead of copying it into Gradio's cache. Clicking that image in a gallery whose
    .select takes gr.SelectData then fails Gradio's check that event files are in its cache:
    "File ...\\NrM-hires.png is not in the cache folder and cannot be accessed" (a result this
    session wrote, shown again in a source gallery). Files Forge registered pass; anything else
    is checked as before. Idempotent: this module is importlib.reload()ed."""
    from gradio import processing_utils
    from gradio_client import utils as client_utils
    from modules import ui_tempdir

    original = getattr(processing_utils.check_all_files_in_cache, "__wrapped__", processing_utils.check_all_files_in_cache)

    def served(d):
        path = d.get("path") or ""
        if path and shared.demo is not None and ui_tempdir.check_tmp_file(shared.demo, path.rsplit("?", 1)[0]):
            return {**d, "path": ""}
        return d

    def check(data):
        original(client_utils.traverse(data, served, client_utils.is_file_obj))

    check.__wrapped__ = original
    processing_utils.check_all_files_in_cache = check


_patch_select_check()

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".jxl", ".avif", ".heif")
_VARIANT_TOKENS = ("-adetailer", "-hires", "-edited", "-base")
# `<image>r<revision>` with any pipeline suffix: 1r1, 10r13, 20r3-hires-adetailer.
# Digits-only prefix on purpose — a looser match would swallow names like flower2.png.
REVISION_RE = re.compile(r"^(\d+)r(\d+)(?:-.+)?$", re.IGNORECASE)


class Stage:
    """One pipeline stage's knobs — everything else in this module is shared."""

    def __init__(self, name, opt_prefix, is_input, done_suffixes,
                 pending_label, empty_label):
        self.name = name                    # settings-section name, used in messages
        self.opt_prefix = opt_prefix        # settings keys: <prefix>_scan_roots, ...
        self.is_input = is_input            # stem -> is one of this stage's inputs
        self.done_suffixes = done_suffixes  # any <stem><suffix> sibling = done
        self.pending_label = pending_label  # folder panel label while work is pending
        self.empty_label = empty_label      # ... when nothing is; .format(roots=...)


# Hires-fix runs FIRST (on the plain bases), ADetailer second (on the -hires
# results): NrM.png -> NrM-hires.png -> NrM-hires-adetailer.png.
HIRES_STAGE = Stage(
    name="Batch Hires-Fix",
    opt_prefix="batch_hires_fix",
    # Pipeline outputs (-adetailer, -hires, -edited, and the -base twins older
    # runs saved) and their collision copies are not bases.
    is_input=lambda stem: not any(tok in stem.lower() for tok in _VARIANT_TOKENS),
    # A base with a plain -adetailer sibling went through the old adetailer-first
    # chain and is left alone; an -edited one was finished by hand.
    done_suffixes=("-hires", "-adetailer", "-edited"),
    pending_label=("Sets with base images that have no -hires version yet — "
                   "results save back into the set's folder"),
    empty_label=(
        "Nothing pending — every set under {roots} already has -hires "
        "results. Load a folder by path below, or widen the roots in "
        "Settings → Batch Hires-Fix. (A set is a folder with a Tests "
        "subfolder or NrM images in it, or any folder inside a Requests folder.)"
    ),
)

ADETAILER_STAGE = Stage(
    name="Batch ADetailer",
    opt_prefix="batch_adetailer",
    # The endswith test also excludes this stage's own outputs (-hires-adetailer)
    # and collision copies (-hires-1).
    is_input=lambda stem: stem.endswith("-hires"),
    # One that's been hand-edited past this stage counts as done too.
    done_suffixes=("-adetailer", "-edited"),
    pending_label=("Sets with -hires images that have no -adetailer version yet — "
                   "results save back into the set's folder"),
    empty_label=(
        "Nothing pending — every -hires image under {roots} already has "
        "an -adetailer version. Load a folder by path below, or widen the roots "
        "in Settings → Batch ADetailer. (A set is a folder with a Tests "
        "subfolder or NrM images in it, or any folder inside a Requests folder.)"
    ),
)

# ──────────────────────────────────────────────
# Test-folder scanning
#
# Commission/request sets keep work-in-progress test images in a Tests/
# subfolder. A stage's input is "pending" while it has no done-marker sibling.
# Compositional edits are new revisions (1r2), never suffixes.
# ──────────────────────────────────────────────
def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def display_name(path):
    """`<set>/file.png` for status lines. A Tests folder is collapsed away —
    every set has one, so it carries no information — but an image kept in the
    set folder itself still names its set rather than the folder above it."""
    parent = os.path.dirname(path)
    if os.path.basename(parent).lower() == "tests":
        parent = os.path.dirname(parent)
    return f"{os.path.basename(parent)}/{os.path.basename(path)}"


def export_key(path):
    """Key for a per-image export entry. `<set>/<file>`, not the bare filename:
    every set has a 1r1.png, and bare names made three sets' entries collapse
    into one that import then applied to all three."""
    return display_name(path)


def lookup_export(data, path):
    """The export entry for `path`: its `<set>/<file>` key, else the one entry
    with the same filename (moved folders, drag-drop temp copies, and exports
    written before keys carried the set). Ambiguous -> None, never a guess."""
    key = export_key(path)
    if key in data:
        return data[key]
    name = os.path.basename(path)
    hits = [v for k, v in data.items() if k.replace("\\", "/").rsplit("/", 1)[-1] == name]
    return hits[0] if len(hits) == 1 else None


def is_dragged_temp_copy(path):
    """True if `path` lives in gradio's upload cache (a drag-dropped file's temp
    copy) rather than a real on-disk source. Save-to-source must never write next
    to one of these — the folder is temporary and gets wiped."""
    root = os.environ.get("GRADIO_TEMP_DIR") or os.path.join(tempfile.gettempdir(), "gradio")
    try:
        return os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)
    except Exception:
        return False


def image_stems(folder):
    """{stem: filename} for every image in `folder`, in natural order."""
    if SLOT:
        return {}  # every folder listing comes through here: none in a slot
    try:
        files = sorted(os.listdir(folder), key=natural_key)
    except OSError:
        return {}
    return {os.path.splitext(f)[0]: f
            for f in files if os.path.splitext(f)[1].lower() in _IMAGE_EXTS}


def latest_revisions(paths, stems):
    """Only the `paths` that are the highest `<n>r<rev>` revision of their image
    number among `stems` — every image in the folder, not just this stage's
    inputs, so 1r2-hires drops out as soon as 1r3 exists, hires-fixed or not.
    Names outside that convention pass through untouched."""
    best: dict = {}
    for stem in stems:
        m = REVISION_RE.match(stem)
        if m:
            key = int(m.group(1))
            best[key] = max(best.get(key, 0), int(m.group(2)))
    keep = []
    for p in paths:
        m = REVISION_RE.match(os.path.splitext(os.path.basename(p))[0])
        if not m or int(m.group(2)) == best[int(m.group(1))]:
            keep.append(p)
    return keep


def stage_inputs(folder, stage):
    """Full paths of this stage's input images in `folder`; only the latest
    revision of each image number counts."""
    stems = image_stems(folder)
    return latest_revisions(
        [os.path.join(folder, f) for stem, f in stems.items() if stage.is_input(stem)],
        stems)


def pending_inputs(folder, stage):
    """This stage's inputs in `folder` that have no done-marker sibling yet, in
    natural order (2r1 before 10r1)."""
    stems = image_stems(folder)
    return [p for p in stage_inputs(folder, stage)
            if not any(f"{os.path.splitext(os.path.basename(p))[0]}{tok}" in stems
                       for tok in stage.done_suffixes)]


def scan_roots(stage):
    """Existing directories from the stage's scan-roots setting."""
    if SLOT:
        return []
    roots = getattr(shared.opts, f"{stage.opt_prefix}_scan_roots", "") or ""
    return [r for r in (r.strip() for r in roots.split(";")) if r and os.path.isdir(r)]


def walk_roots(stage, max_depth=3):
    """(dirpath, dirnames, filenames) under every scan root, no deeper than
    `max_depth` levels — sets live at more than one depth (<root>/<set>/Tests and
    <root>/Commissions/<set>/Tests both exist), so one fixed level isn't enough."""
    for root in scan_roots(stage):
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath[len(root):].count(os.sep) >= max_depth:
                dirnames[:] = []
            yield dirpath, dirnames, filenames


def set_folders(stage):
    """
    [(label, set_folder)] for every set under the scan roots.

    A *set* is a folder that has a Tests subfolder, or `<n>r<rev>` images
    directly in it (event sets like "2026 Halloween" keep their images there
    with no Tests folder). A Tests folder and anything below it (Finished
    archives) is never a set of its own — its parent covers it. Request sets
    are the other exception: anything inside a "Requests" folder is a set,
    whatever its images are named.
    """
    return [(os.path.basename(dirpath), dirpath)
            for dirpath, dirnames, files in walk_roots(stage)
            if any(d.lower() == "tests" for d in dirnames)
            or os.path.basename(os.path.dirname(dirpath)).lower() == "requests"
            or ("tests" not in dirpath.lower().split(os.sep)
                and any(os.path.splitext(f)[1].lower() in _IMAGE_EXTS
                        and REVISION_RE.match(os.path.splitext(f)[0]) for f in files))]


def set_scan_dirs(set_folder):
    """The folders one set entry covers: the set folder itself plus its Tests
    subfolder — images live in both, and one checkbox loads both."""
    try:
        subs = sorted(os.path.join(set_folder, d) for d in os.listdir(set_folder)
                      if d.lower() == "tests"
                      and os.path.isdir(os.path.join(set_folder, d)))
    except OSError:
        subs = []
    return [set_folder, *subs]


def scan_test_folders(stage):
    """[(label, set_folder)] for every set that still has pending inputs (in its
    own folder or its Tests folder) — the panel's to-do list."""
    choices = []
    for label, folder in set_folders(stage):
        n = sum(len(pending_inputs(d, stage)) for d in set_scan_dirs(folder))
        if n:
            choices.append((f"{label}  ({n} to do)", folder))
    return sorted(choices, key=lambda c: natural_key(c[0]))


def folder_choices(stage):
    """The Test Folders checkbox group, freshly scanned. An empty list is the
    normal state once everything is processed — say so in the label, otherwise
    the panel just renders blank and the load/run button looks broken."""
    choices = scan_test_folders(stage)
    label = stage.pending_label
    if not choices:
        roots = "; ".join(scan_roots(stage)) or "(none set)"
        label = stage.empty_label.format(roots=roots)
    return gr.CheckboxGroup(choices=choices, value=[], label=label)


def resolve_dropped_paths(paths, stage):
    """
    Drag-and-drop hands us gradio's upload cache copies: same filename and same
    bytes, but the original folder is lost, so "save into each image's own
    folder" has nowhere to go. Find the originals back under the scan roots —
    same name, same size, and byte-identical (`1r1.png` exists in every set, so
    the name alone is not an identity).

    -> (paths with the originals substituted in, notes)
    """
    dropped = [p for p in paths if is_dragged_temp_copy(p)]
    if not dropped:
        return paths, []

    wanted = {}
    for p in dropped:
        try:
            wanted[p] = (os.path.basename(p).lower(), os.path.getsize(p))
        except OSError:
            pass

    names = {name for name, _size in wanted.values()}
    candidates: dict = {}
    for dirpath, _dirnames, filenames in walk_roots(stage):
        for f in filenames:
            if f.lower() not in names:
                continue
            full = os.path.join(dirpath, f)
            if is_dragged_temp_copy(full):
                continue  # the upload cache itself sits under a scan root
            try:
                candidates.setdefault((f.lower(), os.path.getsize(full)), []).append(full)
            except OSError:
                pass

    resolved, notes, unresolved = [], [], 0
    for p in paths:
        key = wanted.get(p)
        matches = [m for m in candidates.get(key, []) if filecmp.cmp(m, p, shallow=False)] if key else []
        if len(matches) == 1:
            resolved.append(matches[0])
        else:
            resolved.append(p)
            if key:
                unresolved += 1
                if len(matches) > 1:
                    notes.append(f"`{os.path.basename(p)}` matches {len(matches)} files "
                                 f"under your scan roots — can't tell which folder it came from.")
    if unresolved:
        notes.append(f"{unresolved} dropped file(s) not found under your scan roots — those "
                     f"results go to the output dir. (Settings → {stage.name} → scan roots.)")
    return resolved, notes


# ──────────────────────────────────────────────
# Drop-zone helpers
# ──────────────────────────────────────────────
def file_paths(files):
    """gr.File values -> plain path list."""
    paths = [f if isinstance(f, str) else getattr(f, "name", None) for f in (files or [])]
    return [p for p in paths if p]


def filter_suffix(paths, suffix_filter):
    """Keep only paths whose stem ends with the filter (blank = keep everything).
    -> (kept, skipped_count)"""
    suffix = (suffix_filter or "").strip().lower()
    if not suffix:
        return paths, 0
    kept = [p for p in paths
            if os.path.splitext(os.path.basename(p))[0].lower().endswith(suffix)]
    return kept, len(paths) - len(kept)


# ──────────────────────────────────────────────
# Default script args — mirrors modules/api/api.py :: init_default_script_args
# ──────────────────────────────────────────────
_script_args_cache: dict = {}  # role -> (runner weakref, args)


def get_default_script_args(runner, role):
    """
    Build a script_args list of the exact length `runner` (the img2img or
    txt2img ScriptRunner) expects, with position 0 = 0 (no selectable script)
    and every alwayson script's slice filled with that script's own UI default
    values.

    This is the same technique Forge Neo's API uses (init_default_script_args)
    when there is no live UI to source args from. Passing placeholder Nones
    instead breaks alwayson scripts (adetailer, dynamic prompts, ...) that
    index into their args expecting real values.

    Known-fragile: this re-invokes .ui() on the runner's live script
    singletons. Harmless today (ScriptRunner.infotext_fields was already
    flattened at page build, and the throwaway Blocks context swallows the new
    components), but a script whose ui() carries side effects re-runs them here.
    """
    last_arg_index = 1
    for script in runner.scripts:
        if last_arg_index < script.args_to:
            last_arg_index = script.args_to

    # Keyed on the runner's identity, not just length: an in-process Reload UI
    # builds new ScriptRunners with new script instances, and a same-length
    # cache from the old UI would serve stale defaults. Weakref so a dead
    # runner isn't kept alive by its own cache entry.
    ref, args = _script_args_cache.get(role, (None, None))
    if ref is not None and ref() is runner and len(args) == last_arg_index:
        return args

    script_args = [None] * last_arg_index
    script_args[0] = 0

    with gr.Blocks():  # script.ui() creates gradio components; needs a Blocks context
        for script in runner.scripts:
            ui_elems = script.ui(script.is_img2img)
            if ui_elems:
                script_args[script.args_from : script.args_to] = [elem.value for elem in ui_elems]

    _script_args_cache[role] = (weakref.ref(runner), script_args)
    return script_args


# ──────────────────────────────────────────────
# LoRA name repair
#
# A prompt inherited from an old image can name a LoRA that no longer exists
# under that name — typically a training epoch (`mylora-000021`) that was later
# renamed to `mylora`. Forge resolves <lora:NAME:w> against the filename stems in
# `networks.available_networks` and the aliases in `available_network_aliases`
# (an alias is the file's own `ss_output_name` metadata, which for a renamed
# epoch is neither the old *nor* the new filename). When NAME matches neither,
# load_networks logs `Failed to load LoRA` and the pass simply renders without
# it — the missing-LoRA look, with no error on the UI side.
# ──────────────────────────────────────────────
_LORA_TOKEN_RE = re.compile(r"<lora:([^:>]+)((?::[^>]*)?)>", re.IGNORECASE)
_EPOCH_SUFFIX_RE = re.compile(r"-\d{4,6}$")


def lora_networks():
    """Forge's lora module (extensions-builtin/sd_forge_lora), or None."""
    nets = sys.modules.get("networks")
    return nets if hasattr(nets, "available_networks") else None


def resolve_lora_name(name: str, nets):
    """
    None  -> the name already resolves, leave it alone
    ""    -> no such LoRA anywhere, nothing we can do
    str   -> the filename stem it should be pointed at instead
    """
    avail = getattr(nets, "available_networks", None) or {}
    aliases = getattr(nets, "available_network_aliases", None) or {}

    if name in avail or name in aliases:
        return None

    by_stem = {k.lower(): v for k, v in avail.items()}
    by_alias = {k.lower(): v for k, v in aliases.items()}
    key = name.lower()
    # Tokens written by other tools can carry a subfolder and/or the file
    # extension — <lora:Misc\Dark_Slider_Anima.safetensors:0.8> — but Forge
    # indexes by bare filename stem, so strip both before any lookup.
    key = key.replace("\\", "/").rsplit("/", 1)[-1]
    key = re.sub(r"\.(safetensors|pt|ckpt)$", "", key)

    entry = by_stem.get(key) or by_alias.get(key)  # differs only in case
    if entry is None:
        # Epoch checkpoints: mylora-000021 -> mylora
        base = _EPOCH_SUFFIX_RE.sub("", key)
        entry = by_stem.get(base) or by_alias.get(base)
        if entry is None:
            # ...or the file kept an epoch number of its own: mylora-000023
            for stem, candidate in by_stem.items():
                if _EPOCH_SUFFIX_RE.sub("", stem) == base:
                    entry = candidate
                    break

    if entry is None:
        return ""
    return str(getattr(entry, "name", "") or "")


def fix_lora_names(text: str):
    """Re-point unresolvable <lora:...> names at the real file. -> (text, notes)
    One setting gates both tabs — the repair is about the Lora folder, not a stage."""
    if not text or not getattr(shared.opts, "batch_adetailer_fix_lora_names", True):
        return text, []

    nets = lora_networks()
    if nets is None:
        return text, []

    notes: list[str] = []

    def replace(match):
        name = match.group(1)
        resolved = resolve_lora_name(name, nets)

        if resolved is None:
            return match.group(0)
        if not resolved:
            notes.append(f"LoRA `{name}` isn't in your Lora folder — this pass runs without it.")
            return match.group(0)

        notes.append(f"LoRA `{name}` → `{resolved}`.")
        return f"<lora:{resolved}{match.group(2)}>"

    return _LORA_TOKEN_RE.sub(replace, text), notes


# ──────────────────────────────────────────────
# Prompt editing: [from:to:N] / [to:N] / [from::N]
#
# A later pass that re-samples from step 0 (ADetailer's inpaint) would replay
# the schedule and spend its first N steps on `from`. What the finished image
# actually shows is the state at its *last* step, so collapse each schedule to
# that. Uses Forge's own grammar, so [a|b] alternation and (emphasis) survive.
# The hires pass needs none of this: Forge offsets schedules by the first-pass
# steps there (prompt_parser, hires_steps), so it already lands on `to`.
# ──────────────────────────────────────────────
_EXTRA_NET_RE = re.compile(r"<\w+:[^>]+>")  # modules/extra_networks.py re_extra_net


def final_prompt(text: str, steps: int) -> str:
    """`text` with every [from:to:N] schedule resolved to its state at step `steps`."""
    if not text or "[" not in text:
        return text

    import lark
    from modules import prompt_parser

    class Final(lark.Transformer):
        def scheduled(self, args):
            before, after, _, when, _ = args
            s = str(when)
            n = int(float(s) * steps) if "." in s else int(float(s))
            # Same test Forge applies at the last step: `step <= when` keeps `from`.
            return (before or "") if n >= steps else (after or "")

        def alternate(self, args):
            return "[" + "|".join(a or "" for a in args) + "]"

        def __default__(self, data, children, meta):
            return "".join(str(c) for c in children if c is not None)

    # Forge pulls <lora:...> out before it schedules (extra_networks.parse_prompts),
    # so a LoRA in either branch was active the whole time — and its colons
    # would derail the grammar. Park them and put them back at the end.
    nets = _EXTRA_NET_RE.findall(text)
    body = _EXTRA_NET_RE.sub("", text)
    try:
        final = Final().transform(prompt_parser.schedule_parser.parse(body))
    except Exception:
        return text  # Forge falls back to the literal text on a parse error; so do we.
    if final == body:
        return text
    return ", ".join([final.strip(" ,")] + nets) if nets else final


# ──────────────────────────────────────────────
# Infotext extraction
# ──────────────────────────────────────────────
def image_prompt(path):
    """The whole positive prompt baked into the image at `path`, parsed the same
    way apply_source_image_parameters() parses it, or "" if there's nothing to
    read. Feeds the ADetailer right-click fill and the hires prompt editor."""
    try:
        with Image.open(path) as img:
            geninfo, _ = images.read_info_from_image(img)
    except Exception:
        return ""
    if not geninfo:
        return ""
    try:
        return (parse_generation_parameters(geninfo, []).get("Prompt", "") or "").strip()
    except Exception:
        # Malformed infotext: the raw first block is still the prompt.
        return geninfo.split("Negative prompt:")[0].strip()


# forge-stagehand's Character Prompts writes each character as a line under the main prompt
# ("Character 2 (Lan): girl, ..."); see its lib_stagehand/characters.py (_LABEL). The place
# is matched loosely: several places joined by " + " and a ", share N%" can follow it, and a
# line this missed was inpainted as a plain prompt (pure-noise faces).
_CHARACTER_LINE_RE = re.compile(r"^Character \d+(?: \(.*?\))?(?: at [^:\n]+)?(?:, share \d{1,3}%)?:", re.M)


def has_characters(prompt: str) -> bool:
    """Whether a prompt carries Stagehand characters."""
    return bool(_CHARACTER_LINE_RE.search(prompt or ""))


# Per-character prompt boxes (both tabs). Each starts as [PROMPT] -- her own prompt from the
# image, as ADetailer's [PROMPT] is the image's -- and "[PROMPT], crying" adds to it; a
# right-click on the thumbnail writes her prompt out to edit. The edits rewrite her
# "Character N" line in the prompt, which Stagehand then gives her region (hires) or her face
# (ADetailer). Reading and writing the lines is Stagehand's own (lib_stagehand), so the boxes
# only appear with Stagehand installed.
MAX_CHARACTERS = 10  # Stagehand's Character Prompts cards
CHARACTER_PROMPT = "[PROMPT]"


def _stagehand_lines():
    try:
        from lib_stagehand import characters
    except Exception:
        return None
    return characters


def image_characters(prompt: str) -> dict:
    """{number: {"name", "box", "share", "text"}} of a prompt's Stagehand characters."""
    lib = _stagehand_lines()
    if lib is None or not has_characters(prompt):
        return {}
    return lib.read(prompt)[1]


def character_text(edit, own: str) -> str:
    """A character box applied to her own prompt: blank or [PROMPT] is hers as it is."""
    edit = (edit or "").strip()
    return own if not edit else edit.replace(CHARACTER_PROMPT, own)


def apply_character_edits(prompt: str, edits) -> str:
    """The prompt with each character's line rewritten from her box (edits: one per card
    number, 1 first). Unchanged when every box is [PROMPT]."""
    lib = _stagehand_lines()
    chars = image_characters(prompt)
    edits = list(edits or [])
    new = {n: character_text(edits[n - 1] if n <= len(edits) else "", c["text"]) for n, c in chars.items()}
    if all(new[n] == c["text"] for n, c in chars.items()):
        return prompt
    base = lib.read(prompt)[0]
    return lib.show(base, [(n, c["name"], c["box"], new[n], c["share"]) for n, c in sorted(chars.items())])


def expanded_characters(prompt: str) -> list:
    """Every box written out: her prompt where she's in the image, [PROMPT] elsewhere."""
    chars = image_characters(prompt)
    return [chars[n]["text"] if n in chars else CHARACTER_PROMPT for n in range(1, MAX_CHARACTERS + 1)]


def character_boxes(elem_prefix: str, what: str) -> list:
    """The hidden per-character boxes; character_box_updates shows the image's. elem_prefix
    gives them tag autocomplete (it keys on ADetailer's / txt2img's prompt ids)."""
    return [gr.Textbox(value=CHARACTER_PROMPT, label=f"Character {n}: {what}", lines=2, max_lines=12, visible=False,
                       elem_id=f"{elem_prefix}{n}",
                       info=f"{CHARACTER_PROMPT} = her prompt in the image; '{CHARACTER_PROMPT}, crying' adds to it. "
                            "Right-click the thumbnail to write it out.")
            for n in range(1, MAX_CHARACTERS + 1)]


def character_box_updates(prompt: str, edits, what: str) -> list:
    """The boxes for one image: her name and box where she's in its prompt, hidden elsewhere."""
    chars = image_characters(prompt)
    edits = list(edits or [])
    updates = []
    for n in range(1, MAX_CHARACTERS + 1):
        c = chars.get(n)
        name = f" ({c['name']})" if c and c["name"] else ""
        value = edits[n - 1] if n <= len(edits) and edits[n - 1] is not None else CHARACTER_PROMPT
        updates.append(gr.update(visible=c is not None, label=f"Character {n}{name}: {what}", value=value))
    return updates


# ──────────────────────────────────────────────
# Running in a forge link slot
# ──────────────────────────────────────────────
def file_b64(path):
    """A file's bytes as base64: the PNG info travels with the image."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def image_from_b64(data):
    """(RGB image, its PNG info or None) from file_b64's text."""
    img = Image.open(io.BytesIO(base64.b64decode(data)))
    geninfo, _items = images.read_info_from_image(img)
    return img.convert("RGB"), geninfo


def image_to_b64(img, info=None):
    """A result as PNG base64, its infotext in it."""
    from PIL import PngImagePlugin
    meta = PngImagePlugin.PngInfo()
    if info:
        meta.add_text("parameters", info)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=meta)
    return base64.b64encode(buf.getvalue()).decode()


def host_get(route, timeout=30):
    with urllib.request.urlopen(f"{HOST}{API}{route}", timeout=timeout) as r:
        return json.load(r)


def run_remote(route, body, prompt, negative, width, height, cancelled=None, status=None):
    """One image on the owner's Forge, through forge link (its blocklist, size cap and GPU
    queue; `status` gets its queue lines). -> (images, infotexts, error or None, notes), like
    _process_single_image."""
    link = getattr(shared, "forgelink", None)
    if link is None:
        return [], [], "forge link's gate isn't loaded in this slot, so nothing can run. Tell amiiari.", []
    try:
        result = link.run_on_host(API + route, body, prompt, negative, width, height,
                                  cancelled=cancelled, status=status)
    except link.Refused as e:
        return [], [], str(e), []
    pics = [image_from_b64(b)[0] for b in result.get("images") or []]
    return pics, result.get("infotexts") or [""] * len(pics), result.get("error"), result.get("notes") or []


def live(show, fn, *args, **kwargs):
    """A slot's image on a batch tab: fn(*args, status=..., **kwargs) in a thread, yielding
    show(line) for each queue line forge link reports while it runs ("you're 3rd",
    "amiiari paused ...") -- otherwise a 15-minute wait reads as a hang. Use as
    `result = yield from live(...)`."""
    import queue
    import threading
    lines, out = queue.Queue(), {}

    def run():
        try:
            out["result"] = fn(*args, status=lines.put, **kwargs)
        except BaseException as e:
            out["error"] = e
        finally:
            lines.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (line := lines.get()) is not None:
        if line:
            yield show(line)
    if "error" in out:
        raise out["error"]
    return out["result"]


def save_in_slot(pics, infotexts, outdir, stem, suffix):
    """A slot's results: <stem><suffix>.png in its own outputs (-1, -2... on a clash), and
    forge link told which files they are (its gallery and keeper). -> the paths."""
    os.makedirs(outdir, exist_ok=True)
    written = []
    for i, img in enumerate(pics):
        base = f"{stem}{suffix}" if i == 0 else f"{stem}{suffix}-{i}"
        name, n = base, 1
        while os.path.exists(os.path.join(outdir, f"{name}.png")):
            name, n = f"{base}-{n}", n + 1
        path = os.path.join(outdir, f"{name}.png")
        with open(path, "wb") as f:
            f.write(base64.b64decode(image_to_b64(img, infotexts[i] if i < len(infotexts) else None)))
        written.append(path)
    link = getattr(shared, "forgelink", None)
    if link is not None and written:
        link.report_files(written)
    return written


def run_on_main(job, fn, *args):
    """fn(*args) on Forge's main thread, holding the queue lock as a generation does (the
    owner's endpoints). -> (fn's result, whether it was interrupted)."""
    from modules import call_queue
    from modules_forge import main_thread
    with call_queue.queue_lock:
        shared.state.begin(job=job)
        try:
            result = main_thread.run_and_wait_result(fn, *args)
        finally:
            stopped = shared.state.interrupted or shared.state.stopping_generation
            shared.state.end()
    return result, stopped


def replay_script_args(runner, script_args, params):
    """Let alwayson scripts that can rebuild their own args from an image's infotext do so
    (a script opts in with `args_from_infotext(params) -> list | None`); the rest keep their
    UI defaults. A failing script is reported and left at its defaults."""
    for script in runner.alwayson_scripts:
        build = getattr(script, "args_from_infotext", None)
        if build is None:
            continue
        try:
            args = build(params)
        except Exception as e:
            print(f"[batch] {script.title()}: couldn't restore its settings from the image: {e!r}")
            continue
        if args is not None and len(args) == script.args_to - script.args_from:
            script_args[script.args_from : script.args_to] = args


def apply_source_image_parameters(p, geninfo: str):
    """
    Apply the source image's generation parameters (prompt, seed, sampler, ...)
    to the processing object, so the pass is conditioned the same way the
    original generation was. Returns the parsed params dict for stage-specific
    extras (the hires tab reuses the source's shift).
    """
    params = parse_generation_parameters(geninfo, [])

    p.prompt = params.get("Prompt", "")
    p.negative_prompt = params.get("Negative prompt", "")
    # parse_generation_parameters *subtracts* any matching saved style's text from
    # the prompt it returns and hands back the style names instead (that's how the
    # paste button repopulates the styles dropdown). Leaving p.styles empty would
    # therefore silently drop whatever lives in those styles — LoRA tags included.
    # process_images folds them back into all_prompts via apply_styles_to_prompt.
    styles = params.get("Styles array") or []
    p.styles = list(styles) if isinstance(styles, (list, tuple)) else []
    p.seed = params.get("Seed", -1)
    p.subseed = params.get("Variation seed", -1)

    for attr, key, cast in (
        ("steps", "Steps", int),
        ("cfg_scale", "CFG scale", float),
        ("distilled_cfg_scale", "Distilled CFG Scale", float),
        # ADetailer's inpaint pass forwards these to its own processing object
        # (!adetailer.py i2i()), and the hires pass reads them directly.
        ("subseed_strength", "Variation seed strength", float),
        ("seed_resize_from_w", "Seed resize from-1", int),
        ("seed_resize_from_h", "Seed resize from-2", int),
    ):
        try:
            setattr(p, attr, cast(params[key]))
        except (KeyError, ValueError):
            pass

    # parse_generation_parameters always pops "Clip skip" (its skip-fields list
    # appends it unconditionally), so recover it from the raw infotext.
    m = re.search(r"\bClip skip: (\d+)", geninfo)
    if m:
        p.override_settings["CLIP_stop_at_last_layers"] = int(m.group(1))

    if params.get("Sampler"):
        # An image edited elsewhere (Krita, Comfy) carries that tool's sampler
        # name — "Alternative - Euler A" and friends aren't Forge samplers, and
        # sd_samplers.create_sampler() *asserts* on a name it can't resolve, so
        # passing one straight through would fail the image. Keep Forge's
        # default instead, and say so.
        from modules import sd_samplers
        if sd_samplers.find_sampler_config(params["Sampler"]) is not None:
            p.sampler_name = params["Sampler"]
        else:
            print(f"[batch] Unknown sampler {params['Sampler']!r} in the image's "
                  f"metadata — using {p.sampler_name!r}.")
    if params.get("Schedule type"):
        p.scheduler = params["Schedule type"]

    return params


# ──────────────────────────────────────────────
# Saving with the original filename + suffix
# ──────────────────────────────────────────────
def save_with_original_name(processed, p, save_opts: dict, fix_info=None):
    """
    Save result images as <original filename><suffix>.<ext> directly in the
    output directory (no dated subfolders, no [seed]-[prompt] naming pattern).
    Collisions get a -1, -2, ... counter instead of overwriting. `fix_info`
    (optional) rewrites each infotext before saving — the adetailer tab uses it
    to undo skip-img2img's cosmetic damage.
    """
    outdir = p.outpath_samples
    os.makedirs(outdir, exist_ok=True)
    extension = save_opts.get("format") or shared.opts.samples_format
    stem, suffix = save_opts["stem"], save_opts.get("suffix", "")

    for i, image in enumerate(processed.images):
        base = f"{stem}{suffix}" if i == 0 else f"{stem}{suffix}-{i}"
        name = base
        n = 1
        while os.path.exists(os.path.join(outdir, f"{name}.{extension}")):
            name = f"{base}-{n}"
            n += 1

        infotext = processed.infotexts[i] if i < len(processed.infotexts) else None
        if fix_info is not None:
            infotext = fix_info(infotext)

        images.save_image(
            image, outdir, "",
            info=infotext,
            forced_filename=name,
            extension=extension,
            save_to_dirs=False,
            p=p,
        )


# ──────────────────────────────────────────────
# Cancelling a running batch
#
# shared.state.interrupted can't carry the request on its own: state.begin() at
# the top of every image resets it, so a cancel that lands between two images
# would be wiped. A bare module flag was worse still — any new run start reset
# it, silently un-cancelling a concurrent run. Per-run tokens instead:
# start_run() hands each batch its own sequence number, cancel kills every run
# started so far, and a run started *after* the cancel is untouched.
#
# Counted per stage, not globally: both tabs' outer loops can be in flight at
# once (only the GPU work is serialized, on main_thread's single worker), and
# one global counter let the ADetailer tab's Cancel stop a Hires-Fix batch the
# user never touched.
#
# importlib.reload() re-executes this body but reuses the module __dict__, so
# carry the live counters over — a reload mid-batch must not renumber a token
# that a running loop still holds.
# ──────────────────────────────────────────────
_runs = globals().get("_runs", {})  # stage key -> [issued, cancelled_through]


def start_run(stage):
    """A new batch's cancel token."""
    counters = _runs.setdefault(stage.opt_prefix, [0, 0])
    counters[0] += 1
    return counters[0]


def cancel_requested(stage, token):
    return token <= _runs.get(stage.opt_prefix, (0, 0))[1]


def request_cancel(stage):
    """Cancel button: abort the image being sampled, then stop the batch."""
    counters = _runs.setdefault(stage.opt_prefix, [0, 0])
    counters[1] = counters[0]
    # Only abort the image if it's this tab's: the other tab's batch or a normal
    # generation may be what's sampling right now. The token still stops our loop.
    if shared.state.job == stage.opt_prefix:
        shared.state.interrupt()
    return "⏹️ Cancel requested — finishing the current image, then stopping."
