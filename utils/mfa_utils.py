"""
MFA Utilities
=============
Handles Multi-Factor Authentication code retrieval and cleanup via the MAIR
GraphQL API during autonomous vision walks.

Flow
----
1. Before the browser session opens, delete_mfa_code() is called ONCE to
   pre-clear any stale code left from a PREVIOUS run (startup pre-clear).
2. After the agent submits login credentials, the site may display an MFA /
   OTP / access-code input.
3. The walk agent types the special token {MFA_CODE} into that field.
4. _resolve_tokens() intercepts {MFA_CODE} and uses a per-session fetch
   counter (_mfa_fetch_attempts) to decide what to do -- no URL pattern
   matching, works generically across all portals:
   a. First call (counter == 1): portal sent a fresh code when login was
      submitted; it is already in the API. Call fetch_mfa_code() immediately
      WITHOUT pre-clearing. Deleting here would remove the only valid code
      and the poll would hang forever (portal won't resend until the attempt
      succeeds or fails).
   b. Retry call (counter > 1): agent observed "invalid / incorrect code"
      and typed {MFA_CODE} again. Call delete_mfa_code() to remove the
      rejected code, then call fetch_mfa_code() -- the portal generates a
      new code after a failed verification so the poll picks it up.
5. The real code is typed into the MFA input field.
6. delete_mfa_code() is called after successful use so the code cannot be
   reused by a concurrent agent or a retry in the same session.

Configuration (per-scenario JSON config)
-----------------------------------------
Minimal — site_tag only (queries use sensible defaults):
    "mfa": {
        "site_tag": "conduent_nd"
    }

Full — override query strings if the API shape differs:
    "mfa": {
        "site_tag":     "conduent_nd",
        "fetch_query":  "query ... { getLatestAccessCode(siteTag: \\"conduent_nd\\", ...) { accessCode } }",
        "delete_query": "mutation ... { deleteLatestAccessCode(siteTag: \\"conduent_nd\\") }"
    }

What is dynamic vs static
--------------------------
  Static  : default query templates (same for every scenario)
  Dynamic : site_tag (one per scenario config), MFA_API_URL (from .env)
  Optional: fetch_query / delete_query overrides (only when query shape differs)
"""

import os
import time
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def _resolve_mfa_api_url(api_url: Optional[str] = None) -> str:
    """Resolve the MFA GraphQL endpoint from an override or MFA_API_URL env var."""
    resolved = (api_url or os.getenv("MFA_API_URL", "")).strip()
    if not resolved:
        raise EnvironmentError(
            "Missing MFA_API_URL. Set it in .env for MFA-enabled scenarios "
            "(see .env.example)."
        )
    return resolved

# Default query templates — {site_tag} is substituted at call time.
_DEFAULT_FETCH_QUERY = (
    'query MyQuery {{ getLatestAccessCode(siteTag: "{site_tag}", lookbackMinutes: 20)'
    ' {{ accessCode siteTag whenSent }} }}'
)
_DEFAULT_DELETE_QUERY = (
    'mutation MyMutation {{ deleteLatestAccessCode(siteTag: "{site_tag}") }}'
)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_mfa_code(
    site_tag: str,
    fetch_query: Optional[str] = None,
    api_url: Optional[str] = None,
    max_wait_seconds: int = 60,
    poll_interval_seconds: int = 5,
) -> Optional[str]:
    """
    Polls the MFA API until an access code is available for *site_tag*, or
    until *max_wait_seconds* elapses.

    The API returns null immediately after a login attempt because the MFA
    system takes a few seconds to generate and store the code.  We poll on a
    fixed interval and return as soon as a non-null accessCode appears.

    Parameters
    ----------
    site_tag             : Scenario identifier used by the MFA system
                           (e.g. "conduent_nd").  Substituted into the query.
    fetch_query          : Override the GraphQL query string.  If None the
                           default template is used with site_tag substituted.
    api_url              : GraphQL endpoint override. Defaults to MFA_API_URL from .env.
    max_wait_seconds     : Give up after this many seconds.  Default: 60.
    poll_interval_seconds: Seconds between poll attempts.  Default: 5.

    Returns
    -------
    str  — the access code (e.g. "504122")
    None — if no code was available within max_wait_seconds
    """
    resolved_api_url = _resolve_mfa_api_url(api_url)
    query = (fetch_query or _DEFAULT_FETCH_QUERY).format(site_tag=site_tag)
    payload = {"query": query}
    deadline = time.time() + max_wait_seconds
    attempt = 0

    print(f"  [mfa] Waiting for MFA code (site_tag='{site_tag}', max={max_wait_seconds}s) ...")

    while time.time() < deadline:
        attempt += 1
        try:
            resp = requests.post(resolved_api_url, json=payload, timeout=10)
            resp.raise_for_status()
            body = resp.json()
            code_data = (body.get("data") or {}).get("getLatestAccessCode")
            if code_data and code_data.get("accessCode"):
                code = str(code_data["accessCode"])
                print(
                    f"  [mfa] Code received after {attempt} attempt(s) "
                    f"(sent at {code_data.get('whenSent', 'unknown')})"
                )
                return code
            else:
                remaining = max(0, int(deadline - time.time()))
                print(
                    f"  [mfa] Attempt {attempt}: no code yet "
                    f"(retrying in {poll_interval_seconds}s, {remaining}s left) ..."
                )
        except requests.RequestException as exc:
            print(f"  [mfa] Attempt {attempt}: API error — {exc}")
        except Exception as exc:
            print(f"  [mfa] Attempt {attempt}: unexpected error — {exc}")

        time.sleep(poll_interval_seconds)

    print(
        f"  [mfa] ERROR: MFA code not available within {max_wait_seconds}s "
        f"(site_tag='{site_tag}'). Returning None."
    )
    return None


def delete_mfa_code(
    site_tag: str,
    delete_query: Optional[str] = None,
    api_url: Optional[str] = None,
) -> bool:
    """
    Clears the stored access code for *site_tag* after it has been used.

    This prevents the same code from being reused on a subsequent login
    attempt in the same session or by another agent running concurrently.

    Parameters
    ----------
    site_tag     : Scenario identifier (must match the one used in fetch).
    delete_query : Override the GraphQL mutation string.
    api_url      : GraphQL endpoint.

    Returns
    -------
    True on success, False if the request failed (non-fatal).
    """
    resolved_api_url = _resolve_mfa_api_url(api_url)
    query = (delete_query or _DEFAULT_DELETE_QUERY).format(site_tag=site_tag)
    payload = {"query": query}
    try:
        resp = requests.post(resolved_api_url, json=payload, timeout=10)
        resp.raise_for_status()
        print(f"  [mfa] Access code cleared for site_tag='{site_tag}'")
        return True
    except Exception as exc:
        print(f"  [mfa] WARNING: Failed to clear access code for '{site_tag}': {exc}")
        return False
