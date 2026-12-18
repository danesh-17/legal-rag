"""Access control: matter staffing, public material, and ethical walls.

Rules (checked in this order):
1. An ethical wall always wins: a user in `walled_users` never sees the document, admin or not.
2. Public documents (e.g. published case law) are visible to everyone.
3. Admins see all restricted documents.
4. Everyone else sees restricted documents only for matters they are staffed on.

NOTE: this ships with API-key authentication for the demo. In production, put the service behind
the firm's SSO (OIDC/SAML) and derive `User.matters` from the document management system.
"""

import hashlib
import hmac
import json
from pathlib import Path

from legal_rag.models import DocMeta, User


def can_access(user: User, doc: DocMeta) -> bool:
    if user.id in doc.walled_users:
        return False
    if doc.visibility == "public":
        return True
    if user.is_admin:
        return True
    return doc.matter_id is not None and doc.matter_id in user.matters


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def load_users(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text()).get("users", [])


def authenticate(api_key: str | None, users_file: str) -> User | None:
    """Return the matching user, comparing SHA-256 hashes in constant time."""
    if not api_key:
        return None
    digest = hash_key(api_key)
    found: dict | None = None
    for entry in load_users(users_file):
        if hmac.compare_digest(entry.get("key_sha256", ""), digest):
            found = entry
    if not found:
        return None
    return User(
        id=found["id"],
        name=found.get("name", ""),
        matters=found.get("matters", []),
        is_admin=bool(found.get("admin", False)),
    )


def get_user_by_id(user_id: str, users_file: str) -> User | None:
    for entry in load_users(users_file):
        if entry["id"] == user_id:
            return User(
                id=entry["id"],
                name=entry.get("name", ""),
                matters=entry.get("matters", []),
                is_admin=bool(entry.get("admin", False)),
            )
    return None
