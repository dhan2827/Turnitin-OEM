"""Resolve the SQLite path before allowing access to private storage."""

from pathlib import Path


from django.conf import settings


def resolve_snapshot_path(path, public_roots, databases):
    resolved = Path(path).resolve()
    for root in public_roots:
        if root and resolved.is_relative_to(Path(root).resolve()):
            raise ValueError("Snapshot harus berada di luar direktori publik.")
    for database in databases.values():
        name = database.get("NAME")
        if database.get("ENGINE") == "django.db.backends.sqlite3" and name:
            if resolved == Path(name).resolve():
                raise ValueError("Snapshot harus memakai berkas terpisah dari database aplikasi.")
    return resolved


def private_snapshot_path():
    return resolve_snapshot_path(
        settings.ACADEMIC_CANDIDATE_SNAPSHOT_PATH,
        (settings.STATIC_ROOT, settings.MEDIA_ROOT, *settings.ACADEMIC_PUBLIC_ROOTS),
        settings.DATABASES,
    )
