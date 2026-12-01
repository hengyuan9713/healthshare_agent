"""OIDC token verification and per-user policy for the remote MCP transport.

The MCP SDK protects Streamable HTTP requests with the TokenVerifier below. This
module does not issue tokens: an external OIDC provider signs users in and issues
access tokens with this MCP server as the audience.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
import uuid
from typing import Any

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from pydantic import AnyHttpUrl

try:
    from .service import ExecutionContext, HealthRAGError
except ImportError:  # pragma: no cover - supports running mcp_server.py directly
    from service import ExecutionContext, HealthRAGError


LOGGER = logging.getLogger(__name__)
MCP_BASE_SCOPE = "healthrag:mcp"
SERVICE_PERMISSIONS = frozenset({
    "records:read", "quality:read", "triage:prepare", "reports:write", "cohort:read",
})
TOOL_PERMISSIONS = {
    "healthrag.query_patient_records": "records:read",
    "healthrag.search_notes": "records:read",
    "healthrag.analyze_patient_trends": "records:read",
    "healthrag.get_patient_timeline": "records:read",
    "healthrag.get_source_version_history": "records:read",
    "healthrag.check_data_quality": "quality:read",
    "healthrag.prepare_triage_packet": "triage:prepare",
    "healthrag.generate_report_draft": "reports:write",
    "healthrag.summarize_cohort": "cohort:read",
}


@dataclass(frozen=True)
class PrincipalPolicy:
    patient_ids: frozenset[str]
    permissions: frozenset[str]


def parse_access_policy(value: str | dict[str, Any] | None) -> dict[str, PrincipalPolicy]:
    """Parse a deployment-owned subject -> patient/permission allowlist.

    There is deliberately no wildcard patient grant. Empty/missing configuration
    grants nobody access on the remote HTTP transport.
    """
    if value is None or value == "":
        return {}
    try:
        raw = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as exc:
        raise ValueError("HEALTHRAG_MCP_ACCESS_POLICY must be valid JSON.") from exc
    if not isinstance(raw, dict):
        raise ValueError("MCP access policy must be a JSON object keyed by OIDC subject.")

    policy: dict[str, PrincipalPolicy] = {}
    for subject, entry in raw.items():
        if not isinstance(subject, str) or not subject.strip() or not isinstance(entry, dict):
            raise ValueError("Each MCP policy entry needs a non-empty OIDC subject and an object value.")
        patient_ids = entry.get("patient_ids")
        permissions = entry.get("permissions")
        if (not isinstance(patient_ids, list) or not patient_ids
                or any(not isinstance(item, str) or not item.strip() or item == "*" for item in patient_ids)):
            raise ValueError(f"Policy for {subject!r} needs explicit patient_ids; wildcards are not supported.")
        if (not isinstance(permissions, list)
                or any(not isinstance(item, str) or item not in SERVICE_PERMISSIONS for item in permissions)):
            raise ValueError(f"Policy for {subject!r} contains an invalid permissions list.")
        policy[subject] = PrincipalPolicy(frozenset(patient_ids), frozenset(permissions))
    return policy


class OIDCAccessTokenVerifier(TokenVerifier):
    """Verify signed OIDC JWT access tokens against a configured JWKS endpoint."""

    ALLOWED_ALGORITHMS = frozenset({"RS256", "RS384", "PS256", "ES256", "ES384"})

    def __init__(self, issuer_url: str, jwks_url: str, resource_url: str,
                 algorithms: tuple[str, ...] = ("RS256",), jwks_client=None):
        try:
            import jwt
        except ImportError as exc:  # pragma: no cover - depends on the optional mcp-auth extra
            raise RuntimeError('Install the "mcp-auth" extra to enable remote MCP authentication.') from exc
        if not issuer_url or not jwks_url or not resource_url:
            raise ValueError("OIDC issuer, JWKS URL, and MCP resource URL are required.")
        if not algorithms or not set(algorithms) <= self.ALLOWED_ALGORITHMS:
            raise ValueError("OIDC algorithms must use an approved asymmetric signing algorithm.")
        self._jwt = jwt
        self.issuer_url = issuer_url
        self.jwks_url = jwks_url
        self.resource_url = resource_url
        self.algorithms = list(algorithms)
        self.jwks_client = jwks_client or jwt.PyJWKClient(jwks_url, timeout=5)

    async def verify_token(self, token: str) -> AccessToken | None:
        """Validate signature, issuer, audience, expiry, and required identity claims."""
        return await asyncio.to_thread(self._verify_token_sync, token)

    def _verify_token_sync(self, token: str) -> AccessToken | None:
        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(token).key
            claims = self._jwt.decode(
                token,
                signing_key,
                algorithms=self.algorithms,
                issuer=self.issuer_url,
                audience=self.resource_url,
                options={"require": ["exp", "iss", "sub", "aud"]},
            )
            subject = claims.get("sub")
            client_id = claims.get("client_id") or claims.get("azp") or claims.get("appid") or subject
            raw_scopes = claims.get("scope", claims.get("scp", []))
            if isinstance(raw_scopes, str):
                scopes = raw_scopes.split()
            elif isinstance(raw_scopes, list) and all(isinstance(item, str) for item in raw_scopes):
                scopes = raw_scopes
            else:
                return None
            if not isinstance(subject, str) or not subject or not isinstance(client_id, str) or not client_id:
                return None
            return AccessToken(
                token=token,
                client_id=client_id,
                scopes=sorted(set(scopes)),
                expires_at=int(claims["exp"]),
                resource=self.resource_url,
                subject=subject,
                claims=claims,
            )
        except Exception as exc:
            # Fail closed without logging the token or returning verifier internals.
            LOGGER.warning("OIDC access token rejected (%s).", type(exc).__name__)
            return None


def auth_settings_from_env() -> tuple[AuthSettings, OIDCAccessTokenVerifier]:
    issuer = os.getenv("HEALTHRAG_OIDC_ISSUER_URL", "").strip()
    jwks = os.getenv("HEALTHRAG_OIDC_JWKS_URL", "").strip()
    resource = os.getenv("HEALTHRAG_MCP_RESOURCE_URL", "").strip()
    if not (issuer and jwks and resource):
        raise RuntimeError(
            "Remote MCP needs HEALTHRAG_OIDC_ISSUER_URL, HEALTHRAG_OIDC_JWKS_URL, "
            "and HEALTHRAG_MCP_RESOURCE_URL."
        )
    algorithms = tuple(filter(None, (item.strip() for item in
                                      os.getenv("HEALTHRAG_OIDC_ALGORITHMS", "RS256").split(","))))
    verifier = OIDCAccessTokenVerifier(issuer, jwks, resource, algorithms)
    settings = AuthSettings(
        issuer_url=AnyHttpUrl(issuer),
        resource_server_url=AnyHttpUrl(resource),
        required_scopes=[MCP_BASE_SCOPE],
        validate_token_resource=True,
    )
    return settings, verifier


def build_execution_context(token: AccessToken | None, access_policy: dict[str, PrincipalPolicy],
                            patient_id: str, tool_name: str) -> ExecutionContext:
    """Authorize an authenticated MCP principal for one patient and one tool."""
    if token is None or not token.subject:
        raise HealthRAGError("authentication_required", "A valid authenticated MCP principal is required.")
    required_permission = TOOL_PERMISSIONS.get(tool_name)
    if required_permission is None:
        raise HealthRAGError("permission_denied", "This MCP tool is not in the access policy.")
    token_scopes = set(token.scopes)
    if MCP_BASE_SCOPE not in token_scopes:
        raise HealthRAGError("permission_denied", "The token lacks the required MCP access scope.")
    policy = access_policy.get(token.subject)
    if policy is None:
        raise HealthRAGError("permission_denied", "No HealthRAG access policy is configured for this user.")
    if patient_id not in policy.patient_ids:
        raise HealthRAGError("patient_forbidden", "This user is not authorized for the requested patient.")
    required_scope = f"healthrag:{required_permission}"
    if required_permission not in policy.permissions or required_scope not in token_scopes:
        raise HealthRAGError("permission_denied", "This user is not authorized for the requested tool.")

    effective_permissions = frozenset(
        permission for permission in policy.permissions
        if f"healthrag:{permission}" in token_scopes
    )
    issuer = (token.claims or {}).get("iss", "configured-issuer")
    return ExecutionContext(
        principal_id=f"{issuer}|{token.subject}",
        authorized_patient_ids=policy.patient_ids,
        permissions=effective_permissions,
        interface="mcp-http",
        request_id=f"mcp-{uuid.uuid4().hex}",
    )


def allowed_tool_names(token: AccessToken | None,
                       access_policy: dict[str, PrincipalPolicy]) -> frozenset[str]:
    """Return the tools discoverable by this principal's token and deployment ACL."""
    if token is None or not token.subject or MCP_BASE_SCOPE not in token.scopes:
        return frozenset()
    policy = access_policy.get(token.subject)
    if policy is None:
        return frozenset()
    scopes = set(token.scopes)
    return frozenset(
        identifier.removeprefix("healthrag.")
        for identifier, permission in TOOL_PERMISSIONS.items()
        if permission in policy.permissions and f"healthrag:{permission}" in scopes
    )
