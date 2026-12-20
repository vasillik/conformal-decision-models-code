"""Build the GLiDE text runtime from the checked upstream checkpoint."""

import hashlib
from pathlib import Path

SOURCES = {
    "__init__.py": "7e807d7d94895d436c43c2b2add0521608e208c5dde7e0016549c5b8ee5d7192",
    "images.py": "4858f30b92819abe463d845886f3240145c532fd0dfc725f5a08586e7591c616",
    "model.py": "202b865933cd2c8282e9363e80e9e2d76a84a4f0247d886753d9fdd67a7dc5cd",
    "prompt.py": "e47149ac980fe12c3cb24ea0ee63822d5bcde71f32d4a5cc9f37499853948338",
    "recurrent.py": "5814edb8404f4b9199f12a65033dbe979054b3b7eec398cdc02e3aa376cc2d71",
}


def patch_recurrence(text: str) -> str:
    """Adapt the two cache spellings and the Transformers model output type."""
    return (
        text.replace(
            "    recurrence = None",
            '    recurrence = None\n    cache_kw = "past_key_values" if '
            'hasattr(QM, "Qwen3_5ModelOutputWithPast") else "cache"',
        )
        .replace("or use_cache:", 'or use_cache or kwargs.get("cache") is not None:')
        .replace('"past_key_values": None,', "self.cache_kw: None,")
        .replace(
            "past_key_values=None, use_cache=use_cache, **kwargs)",
            "use_cache=use_cache, **{self.cache_kw: None}, **kwargs)",
        )
        .replace(
            "QM.Qwen3_5ModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=None)",
            "QM.BaseModelOutputWithPast(last_hidden_state=hidden_states)",
        )
    )


def prepare(source: Path, folder: Path) -> None:
    """Verify each text module before import and keep the downloaded files unchanged."""
    package = folder / "glide"
    package.mkdir()
    for name, digest in SOURCES.items():
        raw = (source / "glide" / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected GLiDE source file: {name}")
        code = raw.decode()
        if name == "recurrent.py":
            code = patch_recurrence(code)
        (package / name).write_text(code)
