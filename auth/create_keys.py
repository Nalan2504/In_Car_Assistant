import os
import secrets
from pathlib import Path

from dotenv import dotenv_values

from auth.keys import READ_VAR, WRITE_VAR

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def add_missing_keys(path: Path) -> list[str]:
    existing = dotenv_values(path) if path.exists() else {}
    missing = [name for name in (READ_VAR, WRITE_VAR) if not existing.get(name)]
    if not missing:
        return []
    text = path.read_text() if path.exists() else ""
    if text and not text.endswith("\n"):
        text += "\n"
    text += "".join(f"{name}={secrets.token_urlsafe(32)}\n" for name in missing)
    path.touch(mode=0o600)
    os.chmod(path, 0o600)
    path.write_text(text)
    return missing


if __name__ == "__main__":
    added = add_missing_keys(ENV_FILE)
    print(f"added to .env: {', '.join(added)}" if added else "both keys already exist; nothing changed")
