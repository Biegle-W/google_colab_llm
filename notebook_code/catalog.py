"""Model catalog: which models exist, which fit a given GPU, and with what context / resolution."""
import json
from pathlib import Path

BACKENDS = ("llama", "vllm", "sglang", "diffusers", "strata", "maya", "tensorfold", "comfyui", "sparsa",
            "hyperqwen", "ninfer", "basalt", "strata_nvfp4", "tela", "transformers")
CHAT_BACKENDS = ("llama", "vllm", "sglang", "strata", "maya", "tensorfold", "sparsa", "hyperqwen", "ninfer",
                 "basalt", "strata_nvfp4", "transformers")
IMAGE_BACKENDS = ("diffusers", "comfyui", "tela")
REQUIRED = ("id", "name", "backend", "repo", "files", "size_gb", "contexts")
DEFAULT_PATH = Path(__file__).with_name("catalog.json")


class CatalogError(ValueError):
    pass


def kind_for(entry):
    if entry.get("kind") in ("image", "video", "chat"):
        return entry["kind"]
    if entry["backend"] in IMAGE_BACKENDS:
        return "image"
    return "chat"


def validate(entries):
    seen = set()
    for e in entries:
        missing = [k for k in REQUIRED if k not in e]
        if missing:
            raise CatalogError(f"{e.get('id', '?')}: missing {missing}")
        if e["id"] in seen:
            raise CatalogError(f"duplicate model id {e['id']}")
        seen.add(e["id"])
        if e["backend"] not in BACKENDS:
            raise CatalogError(f"{e['id']}: unknown backend {e['backend']!r}")
        if e["backend"] in ("llama", "ninfer", "basalt", "tela") and "model_file" not in e:
            raise CatalogError(f"{e['id']}: {e['backend']} entries need model_file")
        if e["backend"] == "diffusers" and e.get("dtype", "float16") not in ("float16", "bfloat16", "float32"):
            raise CatalogError(f"{e['id']}: dtype must be float16, bfloat16 or float32")
        ctx = e["contexts"]
        # For chat backends the second column is context tokens; for diffusers it is max image edge (px).
        if not ctx or any(len(c) != 2 for c in ctx):
            raise CatalogError(f"{e['id']}: contexts must be [[min_vram_gb, tokens_or_max_edge], ...]")
        if [c[0] for c in ctx] != sorted(c[0] for c in ctx) or [c[1] for c in ctx] != sorted(c[1] for c in ctx):
            raise CatalogError(f"{e['id']}: contexts must increase in both columns")
        archs = e.get("gpu_arch")
        if archs is not None and (not isinstance(archs, list) or not all(str(a).isdigit() for a in archs)):
            raise CatalogError(f"{e['id']}: gpu_arch must be a list like [\"120\"] (compute capability without the dot)")
    return entries


def load(path=None):
    return validate(json.loads(Path(path or DEFAULT_PATH).read_text()))


def min_vram_gb(entry):
    return entry["contexts"][0][0]


DISK_HEADROOM_GB = 8     # matches ModelStore.min_free_gb: never fill the local disk completely
MEMORY_HEADROOM_GB = 8   # OS, Python, engine buffers on top of the weights


def streams_from_disk(entry):
    """True for models that read part of their weights from SSD during inference (more than VRAM + RAM
    hold: DeepSeek Engram tables, a llama.cpp GGUF larger than memory). Their streamed files are copied to
    the runtime's local disk every run; every other model is read straight from Google Drive."""
    return bool(entry.get("disk_stream")) or resident_gb(entry) < float(entry["size_gb"])


def local_disk_gb(entry):
    """Local (runtime) disk a model ends up using: the whole model, plus engine scratch (work_gb).

    Even a model read straight from Drive lands on local disk: Colab's Drive client caches what it reads
    there, and the cache has no size cap (measured on Colab: reading a 23.7 GB file left 22.6 GB cached).
    SSD-streamed files are copied explicitly; the cache covers the rest."""
    return float(entry["size_gb"]) + float(entry.get("work_gb", 0))


def resident_gb(entry):
    """GB that must sit in VRAM + system RAM. Defaults to the whole download; entries whose large tables are
    memory-mapped and read sparsely from disk (DeepSeek Engram) set `resident_gb` lower."""
    return float(entry.get("resident_gb", entry["size_gb"]))


def served_name(entry):
    """Model name the engine itself answers to (HyperQwen hard-codes one); the hub rewrites requests to it."""
    return entry.get("served_name", entry["id"])


def why_not(entry, vram_gb, ram_gb=None, disk_gb=None, arch=None):
    """None if the model can run here, else a short reason. RAM / disk / GPU arch are checked only when given."""
    archs = entry.get("gpu_arch")
    if arch is not None and archs and str(arch) not in [str(a) for a in archs]:
        return "needs GPU arch " + " or ".join(f"sm_{a}" for a in archs) + f" (this GPU is sm_{arch})"
    if vram_gb < min_vram_gb(entry):
        return f"needs {min_vram_gb(entry)} GB VRAM"
    # Drive-read files still fill local disk through the Drive client's cache, so count the whole model.
    need_disk = local_disk_gb(entry)
    if disk_gb is not None and need_disk and need_disk + DISK_HEADROOM_GB > disk_gb:
        return f"needs {need_disk + DISK_HEADROOM_GB:.0f} GB local disk, {disk_gb:.0f} available"
    # Offload entries spill weights from VRAM into system RAM, so the two together must hold them.
    if ram_gb is not None and entry.get("offload"):
        need = resident_gb(entry) + MEMORY_HEADROOM_GB
        if need > vram_gb + ram_gb:
            return f"needs ~{need:.0f} GB VRAM+RAM, {vram_gb + ram_gb:.0f} available"
    return None


def fits(entry, vram_gb, ram_gb=None, disk_gb=None, arch=None):
    return why_not(entry, vram_gb, ram_gb, disk_gb, arch) is None


def context_for(entry, vram_gb, override=None):
    """Largest listed context / max edge whose VRAM threshold the GPU meets (or the caller's override)."""
    if override:
        return int(override)
    if vram_gb < min_vram_gb(entry):
        raise CatalogError(f"{entry['id']} needs at least {min_vram_gb(entry)} GB of VRAM")
    best = entry["contexts"][0][1]
    for need, tokens in entry["contexts"]:
        if vram_gb >= need:
            best = tokens
    return best


def visible(entries, vram_gb, ram_gb=None, disk_gb=None, arch=None):
    return [e for e in entries if fits(e, vram_gb, ram_gb, disk_gb, arch)]


def by_id(entries):
    return {e["id"]: e for e in entries}


def for_engines(entries, engines):
    """Keep only models whose engine is installed (so the hub never advertises a model it cannot start)."""
    engines = set(engines)
    return [e for e in entries if e["backend"] in engines]


def chat_entries(entries):
    return [e for e in entries if e["backend"] in CHAT_BACKENDS]


def image_entries(entries):
    return [e for e in entries if e["backend"] in IMAGE_BACKENDS]


def only(entries, ids):
    """Keep just the named models (in catalog order); unknown ids are an error, not silently ignored."""
    wanted = [i.strip() for i in ids if i.strip()]
    known = {e["id"] for e in entries}
    missing = [i for i in wanted if i not in known]
    if missing:
        raise CatalogError(f"unknown model ids for these engines: {missing}")
    return [e for e in entries if e["id"] in set(wanted)]
