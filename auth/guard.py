from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader

from auth.keys import KeyRing, get_key_ring

HEADER = "X-API-Key"
api_key_header = APIKeyHeader(name=HEADER, auto_error=False)


def require_api_key(
    request: Request,
    presented: str | None = Depends(api_key_header),
    key_ring: KeyRing = Depends(get_key_ring),
) -> None:
    scopes = key_ring.scopes_for(presented or "")
    if not scopes:
        raise HTTPException(status_code=401, detail="missing or invalid API key", headers={"WWW-Authenticate": "ApiKey"})
    needed = "read" if request.method == "GET" else "write"
    if needed not in scopes:
        raise HTTPException(status_code=403, detail=f"this API key does not have the {needed} scope")
