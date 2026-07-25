"""
DOM Inspector - Fetches live DOM structure from a URL using Playwright.

Strategy selection (controlled by DOM_INSPECTOR_MODE env var or the `mode` parameter):

  "novaact"  (default) - Opens a real non-headless Chrome via NovaAct.
                         Works on developer machines. Bypasses all bot detection
                         because the browser profile looks 100% legitimate.
                         Requires a display (not suitable for headless servers as-is,
                         but works on Linux with Xvfb virtual display).

  "stealth"            - Uses a plain Playwright Chromium instance patched with
                         playwright-stealth to spoof all headless-detection signals.
                         Runs fully headless - no display needed.
                         Best for backend/server/CI deployments.

Set DOM_INSPECTOR_MODE=stealth in your .env or environment to use the headless path.

Two vision walk modes
---------------------
1. run_autonomous_vision_walk()  [NEW - RECOMMENDED]
   Give the agent a single goal string and let Claude autonomously decide every
   action. No pre-written step list required. Claude looks at each screenshot,
   considers what it has done so far, and picks the next best action (click,
   type, wait, navigate, etc.) until it declares the goal complete.

2. run_vision_walk()  [LEGACY]
   Provide a pre-defined list of vision_nav_steps. The agent just finds the
   coordinates for each pre-described step. Kept for backward compatibility.
"""

import os
import json
import base64
from dotenv import load_dotenv

load_dotenv()

NOVA_ACT_API_KEY = os.getenv("NOVA_ACT_API_KEY", "")
DOM_INSPECTOR_MODE = os.getenv("DOM_INSPECTOR_MODE", "novaact").lower()  # "novaact" | "stealth"

# JavaScript that extracts all interactive elements from the live, rendered DOM.
_DOM_EXTRACT_JS = """
() => {
    const SELECTORS = [
        'input', 'button', 'a[href]', 'select', 'textarea',
        '[role="button"]', '[role="link"]', '[role="textbox"]',
        '[role="checkbox"]', '[role="radio"]', '[tabindex]',
        'label', '[onclick]', 'form'
    ];

    const seen = new Set();
    const results = [];

    // Build the tightest stable CSS selector for an element
    const getCSS = (el) => {
        // If element has an id, that's the most unique path
        if (el.id) return '#' + CSS.escape(el.id);

        const parts = [];
        let cur = el;
        while (cur && cur !== document.body) {
            let seg = cur.tagName.toLowerCase();
            if (cur.id) {
                seg = '#' + CSS.escape(cur.id);
                parts.unshift(seg);
                break;
            }
            // Add distinguishing attributes before falling back to nth-child
            const name = cur.getAttribute('name');
            const placeholder = cur.getAttribute('placeholder');
            const ariaLabel = cur.getAttribute('aria-label');
            const formControl = cur.getAttribute('formcontrolname');
            const dataId = cur.getAttribute('data-id');

            if (name)        { seg += `[name="${name}"]`;                parts.unshift(seg); break; }
            if (formControl) { seg += `[formcontrolname="${formControl}"]`; parts.unshift(seg); break; }
            if (dataId)      { seg += `[data-id="${dataId}"]`;           parts.unshift(seg); break; }
            if (ariaLabel)   { seg += `[aria-label="${ariaLabel}"]`;     parts.unshift(seg); break; }

            const idx = Array.from(cur.parentNode?.children || []).indexOf(cur) + 1;
            seg += ':nth-child(' + idx + ')';
            parts.unshift(seg);
            cur = cur.parentNode;
        }
        return parts.join(' > ');
    };

    document.querySelectorAll(SELECTORS.join(',')).forEach(el => {
        if (seen.has(el)) return;
        seen.add(el);

        const rect = el.getBoundingClientRect();
        // Skip truly invisible zero-size elements
        if (rect.width === 0 && rect.height === 0) return;

        results.push({
            tag:             el.tagName.toLowerCase(),
            type:            el.getAttribute('type') || '',
            id:              el.id || '',
            name:            el.getAttribute('name') || '',
            placeholder:     el.getAttribute('placeholder') || '',
            aria_label:      el.getAttribute('aria-label') || '',
            aria_labelledby: el.getAttribute('aria-labelledby') || '',
            role:            el.getAttribute('role') || '',
            formcontrolname: el.getAttribute('formcontrolname') || '',
            class:           (el.className && typeof el.className === 'string') ? el.className : '',
            text:            (el.innerText || el.textContent || '').trim().slice(0, 120),
            value:           el.value || '',
            href:            el.href || '',
            for_attr:        el.getAttribute('for') || '',
            data_id:         el.getAttribute('data-id') || '',
            disabled:        el.disabled || false,
            selector:        getCSS(el),
            visible:         el.offsetParent !== null,
            rect: {
                x:      Math.round(rect.x),
                y:      Math.round(rect.y),
                width:  Math.round(rect.width),
                height: Math.round(rect.height),
            }
        });
    });
    return results;
}
"""

# JavaScript that detects any visible modal/dialog containers on the page
# and returns their selector + the buttons inside them.
# This is framework-agnostic: works for Bootstrap, Angular Material, custom modals.
_DIALOG_DETECT_JS = """
() => {
    const dialogs = [];

    // Broad set of selectors that cover Bootstrap, Angular Material, custom modals
    const CONTAINER_SELECTORS = [
        '[role="dialog"]',
        '[role="alertdialog"]',
        '.modal',
        '.modal-dialog',
        '.mat-dialog-container',
        'mat-dialog-container',
        '.swal2-container',
        '.popup',
        '[id*="popup" i]',
        '[id*="modal" i]',
        '[id*="dialog" i]',
        '[class*="dialog" i]',
        '[class*="modal" i]',
    ];

    const seen = new Set();

    const getID = (el) => {
        if (el.id) return '#' + CSS.escape(el.id);
        if (el.getAttribute('aria-label')) return `[aria-label="${el.getAttribute('aria-label')}"]`;
        const cls = (el.className && typeof el.className === 'string')
            ? el.className.trim().split(/\\s+/).slice(0, 3).join('.')
            : '';
        return el.tagName.toLowerCase() + (cls ? '.' + cls : '');
    };

    CONTAINER_SELECTORS.forEach(sel => {
        document.querySelectorAll(sel).forEach(container => {
            if (seen.has(container)) return;

            const rect = container.getBoundingClientRect();
            const isVisible = rect.width > 0 && rect.height > 0
                && window.getComputedStyle(container).display !== 'none'
                && window.getComputedStyle(container).visibility !== 'hidden';

            if (!isVisible) return;
            seen.add(container);

            // Collect buttons inside this dialog
            const buttons = [];
            container.querySelectorAll('button, [role="button"], a.btn, input[type="submit"]').forEach(btn => {
                const btnRect = btn.getBoundingClientRect();
                if (btnRect.width === 0 && btnRect.height === 0) return;
                const btnId = btn.id ? '#' + CSS.escape(btn.id) : null;
                const btnText = (btn.innerText || btn.textContent || btn.value || '').trim().slice(0, 80);
                const btnAriaLabel = btn.getAttribute('aria-label') || '';
                const btnClass = (btn.className && typeof btn.className === 'string') ? btn.className.trim() : '';

                // Build the tightest selector for this button
                let btnSelector = btnId || null;
                if (!btnSelector && btnAriaLabel) btnSelector = `[aria-label="${btnAriaLabel}"]`;
                if (!btnSelector && btnText)      btnSelector = `${getID(container)} button:nth-of-type(${buttons.length + 1})`;

                buttons.push({
                    text:      btnText,
                    id:        btn.id || '',
                    selector:  btnSelector || btn.tagName.toLowerCase(),
                    aria_label: btnAriaLabel,
                    class:     btnClass,
                });
            });

            dialogs.push({
                selector:   getID(container),
                id:         container.id || '',
                role:       container.getAttribute('role') || '',
                class:      (container.className && typeof container.className === 'string')
                                ? container.className.trim() : '',
                aria_label: container.getAttribute('aria-label') || '',
                buttons:    buttons,
                rect: {
                    x:      Math.round(rect.x),
                    y:      Math.round(rect.y),
                    width:  Math.round(rect.width),
                    height: Math.round(rect.height),
                },
            });
        });
    });

    return dialogs;
}
"""

# JavaScript that returns the innermost interactive element at (x, y) coordinates.
# Playwright page.evaluate() passes a single arg - we use an object {x, y}.
_ELEMENT_AT_POINT_JS = """
({x, y}) => {
    const el = document.elementFromPoint(x, y);
    if (!el) return null;

    // Walk up to find the most meaningful interactive ancestor
    const INTERACTIVE = new Set(['input','button','a','select','textarea','label']);
    let target = el;
    for (let i = 0; i < 5; i++) {
        if (INTERACTIVE.has(target.tagName.toLowerCase())) break;
        if (target.getAttribute('role') === 'button') break;
        if (target.getAttribute('role') === 'link') break;
        if (target.getAttribute('tabindex') !== null) break;
        if (!target.parentElement || target.parentElement === document.body) break;
        target = target.parentElement;
    }

    // Build a CSS selector that is guaranteed unique in the current document.
    // Strategy: try stable short selectors first (id, name, formcontrolname,
    // aria-label), but verify each one is unique before using it.  If any
    // candidate matches more than one element we fall back to the full
    // nth-child ancestry path which is always unique.
    const isUnique = (sel) => document.querySelectorAll(sel).length === 1;

    const getCSS = (el) => {
        // --- try the element's own id first (common but not always unique) ---
        if (el.id) {
            const idSel = '#' + CSS.escape(el.id);
            if (isUnique(idSel)) return idSel;
            // id is duplicated - fall through to build full path
        }

        // --- walk up building a path, stopping at the first stable attribute ---
        const parts = [];
        let cur = el;
        while (cur && cur !== document.body) {
            let seg = cur.tagName.toLowerCase();

            // Try unique id anchor
            if (cur.id) {
                const idSel = '#' + CSS.escape(cur.id);
                if (isUnique(idSel)) { parts.unshift(idSel); break; }
                // duplicated id - include it but keep walking for a better anchor
            }

            const name        = cur.getAttribute('name');
            const formControl = cur.getAttribute('formcontrolname');
            const ariaLabel   = cur.getAttribute('aria-label');
            const dataId      = cur.getAttribute('data-id');

            if (name) {
                const s = `${seg}[name="${name}"]`;
                if (isUnique(s)) { parts.unshift(s); break; }
            }
            if (formControl) {
                const s = `${seg}[formcontrolname="${formControl}"]`;
                if (isUnique(s)) { parts.unshift(s); break; }
            }
            if (dataId) {
                const s = `${seg}[data-id="${dataId}"]`;
                if (isUnique(s)) { parts.unshift(s); break; }
            }
            if (ariaLabel) {
                const s = `${seg}[aria-label="${ariaLabel}"]`;
                if (isUnique(s)) { parts.unshift(s); break; }
            }

            // No stable unique attribute found - use positional index
            const idx = Array.from(cur.parentNode?.children || []).indexOf(cur) + 1;
            seg += ':nth-child(' + idx + ')';
            parts.unshift(seg);
            cur = cur.parentNode;
        }
        return parts.join(' > ');
    };

    const rect = target.getBoundingClientRect();

    // For <select> elements, capture every available option so the AI agent
    // can verify which value to pass to select_option without needing to open
    // the dropdown visually.  Also capture the currently-selected label.
    let selectOptions = null;
    let selectedOption = null;
    const sel = target.tagName.toLowerCase() === 'select' ? target
              : target.closest('select');
    if (sel) {
        selectOptions  = Array.from(sel.options).map(o => o.text.trim()).filter(Boolean);
        selectedOption = sel.options[sel.selectedIndex]
                         ? sel.options[sel.selectedIndex].text.trim() : '';
    }

    return {
        tag:             target.tagName.toLowerCase(),
        type:            target.getAttribute('type') || '',
        id:              target.id || '',
        name:            target.getAttribute('name') || '',
        placeholder:     target.getAttribute('placeholder') || '',
        aria_label:      target.getAttribute('aria-label') || '',
        role:            target.getAttribute('role') || '',
        formcontrolname: target.getAttribute('formcontrolname') || '',
        class:           (target.className && typeof target.className === 'string') ? target.className : '',
        text:            (target.innerText || target.textContent || '').trim().slice(0, 120),
        href:            target.href || '',
        disabled:        target.disabled || false,
        selector:        getCSS(target),
        visible:         target.offsetParent !== null,
        rect: {
            x:      Math.round(rect.x),
            y:      Math.round(rect.y),
            width:  Math.round(rect.width),
            height: Math.round(rect.height),
        },
        clicked_at:      { x: Math.round(x), y: Math.round(y) },
        select_options:  selectOptions,
        selected_option: selectedOption,
    };
}
"""


def _wait_and_extract(page, wait_for_selector: str, extra_wait_ms: int) -> tuple:
    """
    Shared wait + extract logic used by both browser backends.
    Returns (page_title, elements).
    """
    try:
        page.wait_for_load_state("networkidle", timeout=20_000)
    except Exception:
        pass  # some SPAs never fully idle - proceed anyway

    if wait_for_selector:
        page.wait_for_selector(wait_for_selector, timeout=15_000)
    else:
        page.wait_for_timeout(extra_wait_ms)

    page_title = page.title()
    # DOM extraction via JavaScript - returns structured data, NOT pixels
    elements = page.evaluate(_DOM_EXTRACT_JS)
    return page_title, elements


def _get_dom_via_novaact(url: str, wait_for_selector: str, extra_wait_ms: int) -> tuple:
    """
    Backend A: Non-headless Chrome via NovaAct.
    """
    from nova_act import NovaAct
    print("  [DOM] Backend: NovaAct (non-headless). Browser window will open.")
    with NovaAct(starting_page=url, nova_act_api_key=NOVA_ACT_API_KEY) as nova:
        page_title, elements = _wait_and_extract(nova.page, wait_for_selector, extra_wait_ms)
        return page_title, elements


def _get_dom_via_stealth(url: str, wait_for_selector: str, extra_wait_ms: int) -> tuple:
    """
    Backend B: Headless Playwright + playwright-stealth.
    """
    from playwright.sync_api import sync_playwright
    try:
        from playwright_stealth import Stealth  # v2 API: context manager class
    except ImportError:
        raise ImportError(
            "playwright-stealth is required for stealth mode. "
            "Install it with: pip install playwright-stealth"
        )

    print("  [DOM] Backend: Playwright stealth (headless). No browser window will open.")
    with Stealth().use_sync(sync_playwright()) as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-blink-features=AutomationControlled",
            ],
        )
        context = browser.new_context(
            viewport={"width": 1280, "height": 800},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="en-US",
            timezone_id="Asia/Kolkata",
        )
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=90_000)
        page_title, elements = _wait_and_extract(page, wait_for_selector, extra_wait_ms)
        browser.close()
    return page_title, elements


def get_dom_structure(
    url: str,
    wait_for_selector: str = None,
    extra_wait_ms: int = 4000,
    mode: str = None,
) -> dict:
    """
    Navigate to `url`, wait for the SPA to render, then extract all interactive
    DOM elements via JavaScript - pure structured data, no screenshot.
    """
    resolved_mode = (mode or DOM_INSPECTOR_MODE).lower()
    print(f"  [DOM] Inspector mode: {resolved_mode}")

    if resolved_mode == "stealth":
        page_title, elements = _get_dom_via_stealth(
            url, wait_for_selector, extra_wait_ms
        )
    else:
        page_title, elements = _get_dom_via_novaact(
            url, wait_for_selector, extra_wait_ms
        )

    return {
        "page_title": page_title,
        "url": url,
        "interactive_elements": elements,
    }


def format_dom_for_agent(dom_data: dict, max_elements: int = 40) -> str:
    """
    Renders the DOM element list into a structured text block that the LLM agent
    can directly read and map to Playwright selector calls.
    """
    lines = [
        f"Page Title: {dom_data['page_title']}",
        f"URL: {dom_data['url']}",
        "",
    ]

    # -- Dialog section ---------------------------------------------------------
    dialogs = dom_data.get("dialogs", [])
    if dialogs:
        lines.append("=== VISIBLE DIALOGS / MODALS DETECTED ===")
        lines.append("IMPORTANT: These are the EXACT selectors for dialogs on this page.")
        lines.append("Use them directly in generated code - do NOT assume mat-dialog-container or .modal.")
        lines.append("")
        for di, dlg in enumerate(dialogs, 1):
            lines.append(f"  DIALOG [{di}]:")
            lines.append(f"    container_selector : {dlg['selector']}")
            if dlg['id']:        lines.append(f"    id                 : #{dlg['id']}")
            if dlg['role']:      lines.append(f"    role               : {dlg['role']}")
            if dlg['class']:     lines.append(f"    class              : {dlg['class']}")
            if dlg['aria_label']:lines.append(f"    aria-label         : {dlg['aria_label']}")
            lines.append(f"    position           : {dlg['rect']}")
            if dlg['buttons']:
                lines.append(f"    buttons ({len(dlg['buttons'])}):")
                for btn in dlg['buttons']:
                    btn_desc = f"      * text='{btn['text']}'"
                    if btn['id']:         btn_desc += f"  id='{btn['id']}'"
                    if btn['selector']:   btn_desc += f"  SELECTOR: {btn['selector']}"
                    if btn['aria_label']: btn_desc += f"  aria-label='{btn['aria_label']}'"
                    lines.append(btn_desc)
            lines.append("")
        lines.append("To check for a dialog in generated code:")
        lines.append(f"  page.locator('{dialogs[0]['selector']}').is_visible()")
        lines.append("")

    # -- Interactive elements section -------------------------------------------
    lines += [
        "=== INTERACTIVE DOM ELEMENTS ===",
        "Format per element:",
        "  [NNN] <tag> attributes...",
        "        BEST_SELECTOR: the tightest stable CSS/attribute selector",
        "        PLAYWRIGHT_CALL: the recommended Playwright locator to use in code",
        "        visible | position | size",
        "",
    ]

    for i, el in enumerate(dom_data["interactive_elements"][:max_elements], 1):
        attrs = []
        if el["id"]:              attrs.append(f"id='{el['id']}'")
        if el["name"]:            attrs.append(f"name='{el['name']}'")
        if el["type"]:            attrs.append(f"type='{el['type']}'")
        if el["placeholder"]:     attrs.append(f"placeholder='{el['placeholder']}'")
        if el["aria_label"]:      attrs.append(f"aria-label='{el['aria_label']}'")
        if el["formcontrolname"]: attrs.append(f"formcontrolname='{el['formcontrolname']}'")
        if el["role"]:            attrs.append(f"role='{el['role']}'")
        if el["disabled"]:        attrs.append("DISABLED")
        if el["text"] and el["tag"] not in ("input", "select", "textarea"):
            attrs.append(f"text='{el['text'][:60]}'")
        if el["href"]:
            attrs.append(f"href='{el['href'][:80]}'")

        playwright_call = _recommend_playwright_locator(el)

        lines.append(
            f"[{i:03d}] <{el['tag']}> {' '.join(attrs)}\n"
            f"        BEST_SELECTOR  : {el['selector']}\n"
            f"        PLAYWRIGHT_CALL: {playwright_call}\n"
            f"        visible={el['visible']} | "
            f"pos=({el['rect']['x']},{el['rect']['y']}) | "
            f"size={el['rect']['width']}x{el['rect']['height']}"
        )

    total = len(dom_data["interactive_elements"])
    if total > max_elements:
        lines.append(f"\n... ({total - max_elements} more elements not shown - showing first {max_elements})")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Vision-based walk  - NEW entry point
# ---------------------------------------------------------------------------

def _take_screenshot_as_b64(page) -> tuple:
    """
    Takes a viewport screenshot, compresses it to JPEG at 75% quality, and returns
    (base64_string, media_type).  JPEG is used for Bedrock API calls only - the
    on-disk copy saved by _save_screenshot() is still a full-quality PNG.

    JPEG at 75% typically shrinks a 1-2 MB dashboard PNG down to 100-300 KB,
    keeping the Bedrock request well within the API size limit.
    """
    jpeg_bytes = page.screenshot(full_page=False, type="jpeg", quality=75)
    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    size_kb = len(jpeg_bytes) / 1024
    print(f"  [auto-walk]   Screenshot size: {size_kb:.0f} KB (JPEG)")
    return b64, "image/jpeg"


def _save_screenshot(page, path: str) -> str:
    """Saves a screenshot to disk and returns the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    page.screenshot(path=path, full_page=False)
    return path


def _element_at_coordinate(page, x: int, y: int) -> dict:
    """
    Queries the DOM for the element at pixel coordinate (x, y) and returns its
    details dict (tag, id, name, selector, rect, ...).

    After the JS returns a selector we verify it resolves to exactly ONE element
    on the live page.  If it resolves to multiple elements (e.g. Angular portals
    that duplicate ids across components) we mark the selector as
    "AMBIGUOUS - use .first" so the code-generation agent knows to add .first.
    Returns None if no element is found.
    """
    try:
        result = page.evaluate(_ELEMENT_AT_POINT_JS, {"x": x, "y": y})
        if result is None:
            return None

        # Python-side uniqueness guard
        sel = result.get("selector", "")
        if sel and sel != "n/a":
            try:
                count = page.locator(sel).count()
                if count > 1:
                    # Mark the selector so the agent appends .first
                    result["selector"] = f"{sel}  [AMBIGUOUS: {count} matches - use .first]"
                    result["selector_ambiguous"] = True
                    print(f"  [vision-walk]   NOTE: selector '{sel}' matches {count} elements - marked AMBIGUOUS")
            except Exception:
                pass  # locator count failed - leave selector as-is

        return result
    except Exception as e:
        print(f"  [vision-walk] WARNING: Could not query element at ({x},{y}): {e}")
        return None


def _handle_generic_action(page, action_config: dict, x: int, y: int, step_num: int) -> str:
    """
    Generic handler for common after-actions during vision walk.
    
    Parameters
    ----------
    page : Playwright Page
    action_config : dict
        Configuration returned by scenario's handle_after_action()
        Expected format:
        {
            "type": "type_text" | "click_option",
            "env_var": "ENV_VAR_NAME",
            "description": "what this is",
            "clear_first": True/False (optional, for type_text),
            "option_description": "template for click_option" (optional)
        }
    x, y : int
        Coordinates of the clicked element
    step_num : int
        Current step number (for logging)
    
    Returns
    -------
    str : Description of what was done
    """
    import base64
    from bedrock_vision import decide_click_coordinates
    
    action_type = action_config.get("type")
    env_var = action_config.get("env_var")
    description = action_config.get("description", "value")
    
    if not env_var:
        return f"[No env var specified for action]"
    
    value = os.getenv(env_var, "")
    if not value:
        return f"[WARNING: {env_var} not set in environment]"
    
    if action_type == "type_text":
        # Handle typing text
        clear_first = action_config.get("clear_first", False)
        
        page.wait_for_timeout(300)
        
        if clear_first:
            # Triple-click to select all before typing
            page.mouse.click(x, y, click_count=3)
            page.wait_for_timeout(200)
        else:
            # Just select all with Ctrl+A
            page.keyboard.press("Control+a")
            page.wait_for_timeout(200)
        
        # Type character by character
        for ch in value:
            page.keyboard.type(ch)
            page.wait_for_timeout(50 if not clear_first else 60)
        
        return f"[{description} from ${env_var}, {len(value)} chars]"
    
    elif action_type == "click_option":
        # Handle clicking an option (e.g., dropdown selection)
        option_template = action_config.get(
            "option_description",
            "Click the option that says exactly '{value}'."
        )
        
        page.wait_for_timeout(800)
        
        # Take screenshot of current state (e.g., open dropdown) - compressed JPEG for Bedrock
        jpeg_bytes = page.screenshot(full_page=False, type="jpeg", quality=75)
        screenshot_b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
        
        # Ask vision agent to find the option
        coord_result = decide_click_coordinates(
            screenshot_b64=screenshot_b64,
            step_description=option_template.format(value=value),
            step_num=step_num,
            attempt=1,
            previous_error=None,
            action_type="click",
            page_url=page.url,
        )
        
        if not coord_result.get("skip"):
            page.mouse.click(coord_result["x"], coord_result["y"])
            return f"Selected {description}: {value}"
        else:
            return f"WARNING: Could not find {description} option '{value}'"
    
    else:
        return f"[Unknown action type: {action_type}]"


def _element_at_coordinate(page, x: int, y: int) -> dict:
    """
    Queries the DOM for the element at pixel coordinate (x, y) and returns its
    details dict (tag, id, name, selector, rect, ...).

    After the JS returns a selector we verify it resolves to exactly ONE element
    on the live page.  If it resolves to multiple elements (e.g. Angular portals
    that duplicate ids across components) we mark the selector as
    "AMBIGUOUS - use .first" so the code-generation agent knows to add .first.
    Returns None if no element is found.
    """
    try:
        result = page.evaluate(_ELEMENT_AT_POINT_JS, {"x": x, "y": y})
        if result is None:
            return None

        # Python-side uniqueness guard
        sel = result.get("selector", "")
        if sel and sel != "n/a":
            try:
                count = page.locator(sel).count()
                if count > 1:
                    # Mark the selector so the agent appends .first
                    result["selector"] = f"{sel}  [AMBIGUOUS: {count} matches - use .first]"
                    result["selector_ambiguous"] = True
                    print(f"  [vision-walk]   NOTE: selector '{sel}' matches {count} elements - marked AMBIGUOUS")
            except Exception:
                pass  # locator count failed - leave selector as-is

        return result
    except Exception as e:
        print(f"  [vision-walk] WARNING: Could not query element at ({x},{y}): {e}")
        return None


# ---------------------------------------------------------------------------
# NEW: Autonomous vision walk - no pre-defined steps
# ---------------------------------------------------------------------------

def _count_download_iterations(element_details: list) -> int:
    """
    Counts how many completed "row-select → download-button" iterations appear
    in the walk history.

    Strategy: count CLICK actions on <input> elements that occur AFTER the
    first SCROLL action.  Login and navigation input clicks (Next, Verify,
    Switch-To) happen before any scroll, so they are excluded.  Each download
    iteration consists of exactly two post-scroll input clicks:
        • Download Electronic Format  →  click 1
        • Download PDF                →  click 2
    Therefore:   completed_iterations = post_scroll_input_clicks // 2
    """
    first_scroll_idx = next(
        (i for i, e in enumerate(element_details) if e.get("action_type") == "scroll"),
        None,
    )
    if first_scroll_idx is None:
        return 0

    post_scroll_input_clicks = sum(
        1
        for entry in element_details[first_scroll_idx:]
        if entry.get("action_type") in ("click", "click_and_type")
        and isinstance(entry.get("element"), dict)
        and entry["element"].get("tag") == "input"
    )
    return post_scroll_input_clicks // 2


def run_autonomous_vision_walk(
    start_url: str,
    goal: str,
    screenshots_dir: str = "screenshots",
    site_hints: list = None,
    edge_cases: list = None,
    credential_resolver=None,
    credentials: dict = None,
    max_steps: int = 35,
    walk_pattern_cap: int = 0,
    mfa_config: dict = None,
) -> list:
    """
    Autonomous vision-based browser walk.

    Unlike run_vision_walk(), this function does NOT require a pre-defined list
    of steps. Instead, it gives Claude the goal and lets it decide every action
    autonomously - like a human would.

    At each step:
      1. Take a screenshot of the current page state.
      2. Send screenshot + goal + action history to Claude via decide_next_action().
      3. Claude returns the next action (click, click_and_type, wait, navigate, etc.).
      4. If action involves typing a {TOKEN}, substitute the real env var value.
      5. Execute the action, query the DOM element at the click coordinate.
      6. Record the result in element_details.
      7. Repeat until Claude says task_complete=True or max_steps is reached.

    Parameters
    ----------
    start_url          : Starting URL for the browser session.
    goal               : Complete goal string. May contain {TOKEN} placeholders
                         for credentials that get resolved via credential_resolver.
    screenshots_dir    : Directory where screenshots should be saved.
    site_hints         : Optional list of site-specific hints for Claude.
    edge_cases         : Optional list of known edge-case conditions Claude must
                         watch for and handle actively during the walk
                         (e.g. "Download button only appears after selection").
    credential_resolver: Callable(token_name) -> str | None. Used to substitute
                         {TOKEN} placeholders in typing actions.
    max_steps          : Maximum number of steps before stopping (safety limit).
    walk_pattern_cap   : When > 0, the walk stops automatically after this many
                         completed "row-select → action-button" iterations.
                         Set via repetitive_workflow.walk_sample_iterations in
                         the scenario config.  0 = disabled (default).
    mfa_config         : Optional dict from scenario config "mfa" block.
                         When present the walk automatically:
                           • Injects a {MFA_CODE} pseudo-credential so Claude
                             knows which token to type in the OTP field.
                           • Polls the MFA API when {MFA_CODE} is resolved.
                           • Calls delete_mfa_code() after the code is used.
                         Expected keys: site_tag (required), fetch_query
                         (optional), delete_query (optional).

    Returns
    -------
    list of element_detail dicts, one per step executed:
      {
        "step":                int,
        "action_type":         str,
        "element_description": str,
        "reasoning":           str,
        "page_context":        str,
        "page_url":            str,
        "page_title":          str,
        "clicked_at":          {"x": int, "y": int} | None,
        "element":             {...DOM details...} | None,
        "screenshot":          str (file path),
        "typed_text":          str | None,
        "task_complete":       bool,
        "skipped":             bool,
        "error":               str | None,
      }
    """
    from bedrock_vision import decide_next_action
    import time as _time
    import re

    # Clear the screenshots folder before each run so stale images from
    # previous walks don't accumulate or get mixed into the new walk.
    if os.path.isdir(screenshots_dir):
        import shutil
        shutil.rmtree(screenshots_dir)
        print(f"  [auto-walk] Cleared screenshots folder: {screenshots_dir}")
    os.makedirs(screenshots_dir, exist_ok=True)

    # Pre-clear any stale MFA code left over from a previous run so the
    # fetch poll later only picks up a fresh code for this session.
    if mfa_config:
        from mfa_utils import delete_mfa_code
        _pre_clear_tag = mfa_config.get("site_tag", "")
        print(f"  [auto-walk] Pre-clearing stale MFA code for site_tag='{_pre_clear_tag}' ...")
        delete_mfa_code(
            site_tag=_pre_clear_tag,
            delete_query=mfa_config.get("delete_query"),
        )

    print("  [auto-walk] Starting autonomous vision walk ...")
    print(f"  [auto-walk] Goal: {goal[:120]}...")
    print(f"  [auto-walk] Max steps: {max_steps}")
    if walk_pattern_cap:
        print(f"  [auto-walk] Pattern cap: stop after {walk_pattern_cap} repetitive iteration(s)")
    if mfa_config:
        print(f"  [auto-walk] MFA enabled (site_tag='{mfa_config.get('site_tag')}')")

    # ── MFA setup ────────────────────────────────────────────────────────────
    # When an MFA config is present we:
    #   1. Pre-clear any stale code at walk startup (removes codes left over
    #      from previous POC runs before the browser even opens).
    #   2. Inject {MFA_CODE} into the credentials dict so Claude sees it in the
    #      CREDENTIALS AVAILABLE block and knows which token to type.
    #   3. Auto-prepend a site hint so Claude knows to expect an OTP page.
    #   4. Extend _resolve_tokens so that each time {MFA_CODE} is resolved it:
    #        a. Checks _mfa_fetch_attempts to decide context (generic, no URL
    #           pattern matching needed -- works across all portals):
    #           - First call (len == 1): portal sent a fresh code at login time;
    #             it is already in the API. Fetch immediately, do NOT pre-clear
    #             (deleting it would remove the only valid code and the poll
    #             would hang forever because the portal won't resend until the
    #             current attempt succeeds or fails).
    #           - Retry call (len > 1): agent saw "invalid / incorrect code"
    #             error and typed {MFA_CODE} again. Pre-clear the rejected code,
    #             then poll -- the portal generates a fresh code after a failed
    #             verification so the poll will pick it up.
    #        b. Polls the MFA API for the fresh code (max 150 s)
    #        c. Schedules a post-use delete after the code is typed
    _mfa_code_pending_delete: list = []   # holds site_tag when delete is due
    _mfa_fetch_attempts: list = []        # grows by 1 each time {MFA_CODE} is resolved;
                                          # len > 1 means this is a retry after a failed attempt

    if mfa_config:
        _mfa_site_tag = mfa_config.get("site_tag", "")
        # Inject pseudo-credential entry
        if credentials is None:
            credentials = {}
        else:
            credentials = dict(credentials)   # don't mutate caller's dict
        credentials["MFA_CODE"] = {
            "description": (
                "MFA / OTP access code — fetched automatically from the "
                "authentication API when this token is resolved"
            ),
            "preview": "",
        }
        # Auto-prepend MFA site hint
        mfa_hint = (
            "After submitting login credentials, if the page shows an MFA, OTP, "
            "or access-code input field, type {MFA_CODE} -- the system will "
            "automatically fetch the latest code from the authentication API. "
            "If the page shows an error such as 'invalid code', 'incorrect code', "
            "'code expired', or any similar verification failure message, type "
            "{MFA_CODE} again into the input field -- the system will automatically "
            "clear the rejected code and fetch a fresh one. Do NOT give up or "
            "navigate away; simply retype {MFA_CODE} and submit again."
        )
        site_hints = [mfa_hint] + (site_hints or [])
    # ─────────────────────────────────────────────────────────────────────────

    element_details = []
    action_history = []  # History passed to Claude at each step

    def _resolve_tokens(text: str) -> str:
        """
        Replace {TOKEN} placeholders in text with real values.

        Standard credential tokens are resolved via credential_resolver.
        The special {MFA_CODE} token polls the MFA API and schedules a
        delete call after the code is successfully used.
        """
        if not text:
            return text

        def _replace(m):
            token = m.group(1)

            # ── Special MFA token ─────────────────────────────────────────
            if token == "MFA_CODE" and mfa_config:
                from mfa_utils import fetch_mfa_code, delete_mfa_code
                _mfa_site_tag_local = mfa_config.get("site_tag", "")

                # Determine whether this is the first MFA fetch in this
                # session or a retry (agent saw "invalid code" and is
                # typing {MFA_CODE} again).
                #
                # FIRST fetch:
                #   The portal sent a fresh code when login was submitted.
                #   That code is already in the API.  Do NOT pre-clear --
                #   deleting it would remove the only valid code and the poll
                #   would hang forever (portal won't send another until the
                #   current attempt either succeeds or fails).
                #
                # RETRY fetch (second+ call in this session):
                #   The agent observed an "invalid / incorrect code" error and
                #   typed {MFA_CODE} again.  The portal generates a new code
                #   after a failed verification.  Pre-clear the rejected code
                #   so the poll waits for the truly fresh one.
                _mfa_fetch_attempts.append(1)          # grow the list each call
                is_mfa_retry = len(_mfa_fetch_attempts) > 1

                if is_mfa_retry:
                    print(f"  [mfa] MFA retry detected (attempt {len(_mfa_fetch_attempts)}). "
                          "Clearing rejected code before re-fetching ...")
                    delete_mfa_code(
                        site_tag=_mfa_site_tag_local,
                        delete_query=mfa_config.get("delete_query"),
                    )

                # Poll for the code from the most recent login / portal retry.
                code = fetch_mfa_code(
                    site_tag=_mfa_site_tag_local,
                    fetch_query=mfa_config.get("fetch_query"),
                    max_wait_seconds=150,
                )
                if code:
                    # Schedule a post-use delete so the code can't be reused
                    # by another agent or a retry in the same session.
                    _mfa_code_pending_delete.append(_mfa_site_tag_local)
                    return code
                # API timed out — return placeholder so the step fails visibly
                print("  [mfa] WARNING: Could not obtain MFA code. Leaving {MFA_CODE} unresolved.")
                return m.group(0)
            # ─────────────────────────────────────────────────────────────

            if credential_resolver:
                val = credential_resolver(token)
                if val is not None:
                    return val
            return m.group(0)

        return re.sub(r"\{([A-Z0-9_]+)\}", _replace, text)

    from nova_act import NovaAct
    from nova_act.types.errors import StartFailed as _NovaStartFailed

    # ── Raise Playwright's default navigation timeout to 90 seconds ────────
    # NovaAct calls page.goto(url) internally WITHOUT a timeout parameter, so
    # Playwright uses its hardcoded 30-second default.  We cannot pass a custom
    # timeout into NovaAct's internals, and the Python SDK ignores the
    # PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT env var (Node.js only).
    #
    # The only reliable fix is to monkey-patch Playwright's TimeoutSettings
    # class so the default navigation timeout is 90 s across the whole process.
    # This affects NovaAct's startup goto, every subsequent page navigation
    # that doesn't pass an explicit timeout, and nothing else breaks.
    try:
        from playwright._impl._timeout_settings import TimeoutSettings as _PwTS
        def _nav_timeout_90s(self):
            if self._navigation_timeout is not None:
                return self._navigation_timeout
            if self._parent:
                return self._parent.navigation_timeout
            return 90_000  # was 30_000
        _PwTS.navigation_timeout = property(_nav_timeout_90s)
    except Exception:
        pass  # if the patch fails, retry logic below is still the safety net
    # ───────────────────────────────────────────────────────────────────────
    # Retry is now a safety net in case the patch didn't apply or the site
    # is extremely slow (>90 s).  With the patch in place, most sites that
    # previously timed out at 30 s will load successfully on the first attempt.
    _STARTUP_RETRIES = 3
    _nova = None
    for _startup_attempt in range(1, _STARTUP_RETRIES + 1):
        try:
            _nova = NovaAct(starting_page=start_url, nova_act_api_key=NOVA_ACT_API_KEY)
            _nova.start()
            break
        except _NovaStartFailed as _sfe:
            # str(_sfe) gives "Failed to start and initialize Playwright for NovaAct"
            # The actual TimeoutError lives in _sfe.__cause__.__cause__, so check
            # the full cause chain for "Timeout", then fall back to retrying on any
            # StartFailed (the only common root cause is a slow initial page load).
            cause_chain = " ".join(
                str(e) for e in [_sfe, getattr(_sfe, "__cause__", ""),
                                  getattr(getattr(_sfe, "__cause__", None), "__cause__", "")]
            )
            is_timeout = "Timeout" in cause_chain or "timeout" in cause_chain
            if _startup_attempt < _STARTUP_RETRIES:
                reason = "page load timed out" if is_timeout else str(_sfe)
                print(
                    f"  [auto-walk] Startup failed ({reason}) — "
                    f"attempt {_startup_attempt}/{_STARTUP_RETRIES}, retrying in 15s ..."
                )
                import time as _t; _t.sleep(15)
            else:
                raise

    try:
        nova  = _nova
        active_page = nova.page

        # Raise the global Playwright timeout for ALL page operations in this
        # session (screenshots, waits, selectors, etc.) so slow portal pages
        # don't cause screenshot() or wait_for_* calls to time out mid-walk.
        active_page.set_default_timeout(90_000)

        # ── Browser-native dialog handler ──────────────────────────────────────
        # Playwright's mouse.click() cannot reach browser-native dialogs
        # (window.confirm / window.alert / window.prompt) — they live in browser
        # chrome, not the page DOM. We register a persistent event listener that
        # auto-accepts every such dialog immediately when it fires.
        # The vision agent is told (via the system prompt) that these are handled
        # automatically, so it does not need to click OK at pixel coordinates.
        def _on_native_dialog(dialog):
            msg_preview = dialog.message[:120] if dialog.message else ""
            print(
                f"  [auto-walk]   [NATIVE DIALOG] type='{dialog.type}' | "
                f"message='{msg_preview}'"
            )
            print(f"  [auto-walk]   [NATIVE DIALOG] Auto-accepting ...")
            try:
                dialog.accept()
            except Exception as _dlg_exc:
                print(f"  [auto-walk]   [NATIVE DIALOG] accept() failed: {_dlg_exc}")

        active_page.on("dialog", _on_native_dialog)
        # ───────────────────────────────────────────────────────────────────────

        # Wait for initial page load — 90s to tolerate slow government/portal sites
        try:
            active_page.wait_for_load_state("domcontentloaded", timeout=90_000)
        except Exception:
            pass
        active_page.wait_for_timeout(3000)

        # Minimum gap between steps (seconds) to avoid Bedrock cross-region
        # inference throttling, which returns HTTP 200 + empty body silently.
        INTER_STEP_COOLDOWN_S = 4

        for step_num in range(1, max_steps + 1):
            shot_name = f"auto_step{step_num:02d}.png"
            shot_path = os.path.join(screenshots_dir, shot_name)

            # Brief cooldown between steps to stay within Bedrock RPM quota.
            if step_num > 1:
                _time.sleep(INTER_STEP_COOLDOWN_S)

            print(f"\n  [auto-walk] --- Step {step_num}/{max_steps} ---")
            print(f"  [auto-walk]   URL: {active_page.url[:80]}")

            last_error = None
            step_result = None
            MAX_RETRIES = 3

            for attempt in range(1, MAX_RETRIES + 1):
                # 1. Wait for page to settle and take screenshot
                try:
                    active_page.wait_for_load_state("domcontentloaded", timeout=30_000)
                except Exception:
                    pass
                active_page.wait_for_timeout(1200)

                screenshot_b64, screenshot_media_type = _take_screenshot_as_b64(active_page)
                _save_screenshot(active_page, shot_path)
                print(f"  [auto-walk]   Screenshot saved: {shot_name}")

                # 2. Ask Claude what to do next
                try:
                    _iters_done = _count_download_iterations(element_details)
                    decision = decide_next_action(
                        screenshot_b64=screenshot_b64,
                        screenshot_media_type=screenshot_media_type,
                        goal=goal,
                        history=action_history,
                        page_url=active_page.url,
                        page_title=active_page.title(),
                        step_num=step_num,
                        max_steps=max_steps,
                        site_hints=site_hints,
                        edge_cases=edge_cases,
                        credentials=credentials,
                        previous_error=last_error,
                        walk_pattern_cap=walk_pattern_cap,
                        pattern_iterations_done=_iters_done,
                    )
                except Exception as e:
                    print(f"  [auto-walk]   Claude call failed: {e}")
                    last_error = str(e)
                    _time.sleep(2)
                    continue

                action_type = decision.get("action_type", "wait")
                task_complete = decision.get("task_complete", False)
                reasoning = decision.get("reasoning", "")
                confidence = decision.get("confidence", 0.5)

                print(f"  [auto-walk]   Decision: {action_type.upper()} | "
                      f"confidence={confidence:.2f}")
                print(f"  [auto-walk]   Reason: {reasoning[:100]}")

                # 3. Handle "done" - goal achieved
                if action_type == "done" or task_complete:
                    print(f"  [auto-walk]   *** GOAL COMPLETE - agent says task is done ***")
                    step_result = {
                        "step":                step_num,
                        "action_type":         "done",
                        "element_description": "Task complete",
                        "reasoning":           reasoning,
                        "page_context":        "task_complete",
                        "page_url":            active_page.url,
                        "page_title":          active_page.title(),
                        "clicked_at":          None,
                        "element":             None,
                        "screenshot":          shot_path,
                        "typed_text":          None,
                        "task_complete":       True,
                        "skipped":             False,
                        "error":               None,
                    }
                    element_details.append(step_result)
                    action_history.append({**decision, "step": step_num})
                    return element_details  # Early exit - done

                # 4. Handle "fail"
                if action_type == "fail":
                    reason = decision.get("reasoning", "Unknown reason")
                    print(f"  [auto-walk]   *** AGENT GAVE UP: {reason} ***")
                    step_result = {
                        "step":                step_num,
                        "action_type":         "fail",
                        "element_description": "Agent failed",
                        "reasoning":           reasoning,
                        "page_context":        "fail",
                        "page_url":            active_page.url,
                        "page_title":          active_page.title(),
                        "clicked_at":          None,
                        "element":             None,
                        "screenshot":          shot_path,
                        "typed_text":          None,
                        "task_complete":       False,
                        "skipped":             False,
                        "error":               reason,
                    }
                    break

                # 5. Execute the action
                try:
                    cx = decision.get("x", 0)
                    cy = decision.get("y", 0)
                    typed_text = None
                    element_info = None

                    if action_type == "inspect":
                        # Hover over element to capture DOM details WITHOUT clicking
                        element_info = _element_at_coordinate(active_page, cx, cy)
                        active_page.mouse.move(cx, cy)
                        active_page.wait_for_timeout(400)
                        print(f"  [auto-walk]   Inspected ({cx},{cy}) -> "
                              f"<{element_info['tag'] if element_info else '?'}> (no click)")

                    elif action_type == "select_option":
                        # Native <select> element — set value directly via Playwright.
                        # Scrolling a native select closes it immediately; this bypasses that.
                        # _element_at_coordinate already reads select_options from the DOM.
                        element_info = _element_at_coordinate(active_page, cx, cy)
                        raw_text = decision.get("text", "")
                        real_text = _resolve_tokens(raw_text)

                        # Options are captured automatically by _element_at_coordinate
                        available_opts: list = (
                            element_info.get("select_options") or []
                            if element_info else []
                        )

                        if real_text:
                            # Check if option exists before attempting to set it
                            exact_match = real_text.strip() in available_opts
                            partial_match = any(
                                real_text.strip() in o or o in real_text.strip()
                                for o in available_opts
                            )
                            if not exact_match and not partial_match and available_opts:
                                raise ValueError(
                                    f"select_option: option '{real_text}' not found. "
                                    f"Available options: {available_opts}. "
                                    f"Use select_option with one of these exact values, "
                                    f"or use click_and_type if this is a text input."
                                )

                            try:
                                el_handle = active_page.evaluate_handle(
                                    "([x, y]) => document.elementFromPoint(x, y)",
                                    [cx, cy],
                                )
                                el = el_handle.as_element()
                                if el:
                                    try:
                                        el.select_option(label=real_text)
                                    except Exception:
                                        # Fallback: JS partial match
                                        matched = active_page.evaluate(
                                            """([x, y, text]) => {
                                                const el = document.elementFromPoint(x, y);
                                                const sel = el?.closest('select') || el;
                                                if (sel?.tagName !== 'SELECT') return false;
                                                const opt = Array.from(sel.options).find(
                                                    o => o.text.trim() === text.trim()
                                                      || o.text.trim().includes(text.trim())
                                                      || text.trim().includes(o.text.trim())
                                                );
                                                if (opt) {
                                                    sel.value = opt.value;
                                                    sel.dispatchEvent(
                                                        new Event('change', {bubbles: true})
                                                    );
                                                    return true;
                                                }
                                                return false;
                                            }""",
                                            [cx, cy, real_text],
                                        )
                                        if not matched:
                                            raise ValueError(
                                                f"select_option: option '{real_text}' not found. "
                                                f"Available options: {available_opts}."
                                            )
                            except ValueError:
                                raise
                            except Exception as sel_exc:
                                print(f"  [auto-walk]   select_option failed: {sel_exc}")
                                raise

                            typed_text = f"[selected '{raw_text}']"
                            print(
                                f"  [auto-walk]   Selected option '{real_text}' "
                                f"in <{element_info['tag'] if element_info else 'select'}> "
                                f"(available: {available_opts})"
                            )

                    elif action_type in ("click", "click_and_type"):
                        # Query element BEFORE clicking (page may navigate after)
                        element_info = _element_at_coordinate(active_page, cx, cy)
                        active_page.mouse.click(cx, cy)
                        active_page.wait_for_timeout(500)
                        print(f"  [auto-walk]   Clicked ({cx},{cy}) -> "
                              f"<{element_info['tag'] if element_info else '?'}>")

                        if action_type == "click_and_type":
                            raw_text = decision.get("text", "")
                            real_text = _resolve_tokens(raw_text)
                            if real_text:
                                active_page.wait_for_timeout(400)
                                for ch in real_text:
                                    active_page.keyboard.type(ch)
                                    active_page.wait_for_timeout(60)
                                typed_text = f"[{raw_text} -> {len(real_text)} chars]"
                                print(f"  [auto-walk]   Typed {len(real_text)} chars")

                    elif action_type == "type":
                        raw_text = decision.get("text", "")
                        real_text = _resolve_tokens(raw_text)
                        if real_text:
                            for ch in real_text:
                                active_page.keyboard.type(ch)
                                active_page.wait_for_timeout(60)
                            typed_text = f"[{raw_text} -> {len(real_text)} chars]"
                            print(f"  [auto-walk]   Typed {len(real_text)} chars")

                    elif action_type == "key_press":
                        key = decision.get("key", "")
                        if key:
                            active_page.keyboard.press(key)
                            active_page.wait_for_timeout(500)
                            print(f"  [auto-walk]   Key pressed: {key}")

                    elif action_type == "scroll":
                        direction = decision.get("scroll_direction", "down")
                        amount = int(decision.get("scroll_amount", 300))
                        dy = amount if direction == "down" else -amount
                        active_page.mouse.wheel(0, dy)
                        active_page.wait_for_timeout(800)
                        print(f"  [auto-walk]   Scrolled {direction} {amount}px")

                    elif action_type == "wait":
                        wait_ms = int(decision.get("wait_ms", 2000))
                        active_page.wait_for_timeout(wait_ms)
                        print(f"  [auto-walk]   Waited {wait_ms}ms")

                    elif action_type == "navigate":
                        url = decision.get("url", "")
                        if url:
                            active_page.goto(url, wait_until="domcontentloaded", timeout=90_000)
                            print(f"  [auto-walk]   Navigated to {url}")

                    # Wait for page to settle after action
                    settle_ms = 2000
                    if action_type in ("click", "click_and_type", "select_option"):
                        settle_ms = 2500
                    active_page.wait_for_timeout(settle_ms)

                    # Record success
                    step_result = {
                        "step":                step_num,
                        "action_type":         action_type,
                        "element_description": decision.get("element_description", ""),
                        "reasoning":           reasoning,
                        "page_context":        _infer_page_context(active_page.url, active_page.title()),
                        "page_url":            active_page.url,
                        "page_title":          active_page.title(),
                        "clicked_at":          {"x": cx, "y": cy} if action_type in ("click", "click_and_type", "inspect", "select_option") else None,
                        "element":             element_info,
                        "screenshot":          shot_path,
                        "typed_text":          typed_text,
                        "task_complete":       task_complete,
                        "skipped":             False,
                        "error":               None,
                    }
                    action_history.append({
                        **decision,
                        "step":     step_num,
                        "page_url": active_page.url,
                    })
                    print(f"  [auto-walk]   Step {step_num} SUCCESS")

                    # ── MFA cleanup ───────────────────────────────────────
                    # If this step consumed an MFA code, delete it from the
                    # DB now that it was successfully entered.
                    if _mfa_code_pending_delete:
                        from mfa_utils import delete_mfa_code
                        for _st in _mfa_code_pending_delete:
                            delete_mfa_code(
                                site_tag=_st,
                                delete_query=(mfa_config or {}).get("delete_query"),
                            )
                        _mfa_code_pending_delete.clear()
                    # ─────────────────────────────────────────────────────

                    break  # Done with retries for this step

                except Exception as e:
                    last_error = str(e)
                    print(f"  [auto-walk]   Action failed: {e}. Retrying...")
                    _time.sleep(1)

            # After all attempts
            if step_result:
                element_details.append(step_result)
                if step_result.get("action_type") in ("done", "fail"):
                    break

                # ── Pattern cap enforcement (code-level hard stop) ──────────
                # This runs after every successful step.  If the scenario has a
                # walk_pattern_cap and we have now completed that many full
                # download iterations, inject a synthetic "done" step and return
                # immediately.  This prevents Claude from continuing to repeat
                # the same per-item sequence for every row in the list.
                if walk_pattern_cap and walk_pattern_cap > 0:
                    _iters_now = _count_download_iterations(element_details)
                    if _iters_now >= walk_pattern_cap:
                        print(
                            f"\n  [auto-walk]   [PATTERN CAP] {_iters_now} iteration(s) completed "
                            f"(cap={walk_pattern_cap}). Pattern fully captured. Attempting logout."
                        )

                        # ── Logout mini-walk ───────────────────────────────────
                        # Behaves like the main vision walk but with a single
                        # focused goal: find and click logout.  Claude gets up to
                        # MAX_LOGOUT_STEPS attempts — it can scroll, open menus,
                        # and navigate just like the main walk. We only stop early
                        # if Claude explicitly returns "done" (gave up) or clicks
                        # something that looks like a logout.
                        # Fast-path: DOM search first (instant, no Claude call
                        # needed if the link is simply off-screen).
                        _MAX_LOGOUT_STEPS = 5
                        _LOGOUT_GOAL = (
                            "The main task is complete. Your ONLY job now is to "
                            "find the Logout or Sign Out link/button and click it. "
                            "It is usually in the top navigation bar, header, or "
                            "an account/user menu. Scroll up first if the header "
                            "is not visible. Open any dropdown menus if needed. "
                            "Keep trying until you click the logout control. "
                            "Only return action_type 'done' if you have genuinely "
                            "exhausted all options and cannot find any logout control."
                        )
                        _LOGOUT_DOM_JS = """
                        () => {
                            const els = Array.from(document.querySelectorAll(
                                'a, button, input[type="submit"], input[type="button"]'
                            ));
                            const el = els.find(e => {
                                const t = (e.textContent || e.value || e.innerText || '')
                                            .trim().toLowerCase();
                                return /log\\s*out|sign\\s*out/.test(t);
                            });
                            if (!el) return null;
                            const r = el.getBoundingClientRect();
                            return {
                                x:    Math.round(r.left + r.width / 2),
                                y:    Math.round(r.top  + r.height / 2),
                                tag:  el.tagName.toLowerCase(),
                                text: (el.textContent || el.value || '').trim(),
                            };
                        }
                        """
                        try:
                            # Always scroll to top first — logout is in the header
                            active_page.evaluate("window.scrollTo(0, 0)")
                            active_page.wait_for_timeout(800)

                            _logout_clicked = False
                            for _lo_idx in range(_MAX_LOGOUT_STEPS):
                                _lo_step_num = step_num + 1 + _lo_idx
                                _lo_shot_path = os.path.join(
                                    screenshots_dir, f"auto_step{_lo_step_num:02d}.png"
                                )

                                # Fast-path: DOM search (works even if element is
                                # off-screen; scrollTo(0,0) already ran on step 1)
                                _dom_result = active_page.evaluate(_LOGOUT_DOM_JS)
                                if _dom_result:
                                    lcx, lcy = _dom_result["x"], _dom_result["y"]
                                    _lo_el = _element_at_coordinate(active_page, lcx, lcy)
                                    _lo_b64, _lo_media = _take_screenshot_as_b64(active_page)
                                    _save_screenshot(active_page, _lo_shot_path)
                                    active_page.mouse.click(lcx, lcy)
                                    active_page.wait_for_timeout(2500)
                                    element_details.append({
                                        "step":                _lo_step_num,
                                        "action_type":         "click",
                                        "element_description": _dom_result.get("text", "logout"),
                                        "reasoning":           "DOM-located logout link — logging out after pattern cap.",
                                        "page_context":        "logout",
                                        "page_url":            active_page.url,
                                        "page_title":          active_page.title(),
                                        "clicked_at":          {"x": lcx, "y": lcy},
                                        "element":             _lo_el,
                                        "screenshot":          _lo_shot_path,
                                        "typed_text":          None,
                                        "task_complete":       False,
                                        "skipped":             False,
                                        "error":               None,
                                    })
                                    print(
                                        f"  [auto-walk]   [LOGOUT] Clicked via DOM "
                                        f"({lcx},{lcy}) -> '{_dom_result['text']}'"
                                    )
                                    _logout_clicked = True
                                    break

                                # DOM didn't find it — ask Claude (it may need to
                                # scroll or open a menu to reveal the logout option)
                                _lo_b64, _lo_media = _take_screenshot_as_b64(active_page)
                                _save_screenshot(active_page, _lo_shot_path)
                                _lo_decision = decide_next_action(
                                    screenshot_b64=_lo_b64,
                                    screenshot_media_type=_lo_media,
                                    goal=_LOGOUT_GOAL,
                                    history=action_history,
                                    site_hints=site_hints,
                                    edge_cases=edge_cases,
                                    page_url=active_page.url,
                                    page_title=active_page.title(),
                                    step_num=_lo_step_num,
                                    max_steps=max_steps,
                                    credentials=credentials,
                                    walk_pattern_cap=0,
                                    pattern_iterations_done=0,
                                )
                                _lo_action = _lo_decision.get("action_type", "done")
                                print(
                                    f"  [auto-walk]   [LOGOUT step {_lo_idx+1}/{_MAX_LOGOUT_STEPS}] "
                                    f"{_lo_action.upper()} — "
                                    f"{_lo_decision.get('reasoning', '')[:80]}"
                                )

                                if _lo_action == "done":
                                    print("  [auto-walk]   [LOGOUT] Claude gave up — no logout found.")
                                    break

                                if _lo_action in ("click", "click_and_type"):
                                    lcx = int(_lo_decision.get("x", 0))
                                    lcy = int(_lo_decision.get("y", 0))
                                    _lo_el = _element_at_coordinate(active_page, lcx, lcy)
                                    active_page.mouse.click(lcx, lcy)
                                    active_page.wait_for_timeout(2500)
                                    element_details.append({
                                        "step":                _lo_step_num,
                                        "action_type":         "click",
                                        "element_description": _lo_decision.get("element_description", "logout"),
                                        "reasoning":           _lo_decision.get("reasoning", "Logout step."),
                                        "page_context":        "logout",
                                        "page_url":            active_page.url,
                                        "page_title":          active_page.title(),
                                        "clicked_at":          {"x": lcx, "y": lcy},
                                        "element":             _lo_el,
                                        "screenshot":          _lo_shot_path,
                                        "typed_text":          None,
                                        "task_complete":       False,
                                        "skipped":             False,
                                        "error":               None,
                                    })
                                    # If the page changed to login/home after the
                                    # click, logout was successful — stop the loop
                                    active_page.wait_for_timeout(1500)
                                    if any(kw in active_page.url.lower()
                                           for kw in ("login", "logout", "signout",
                                                      "signed-out", "default")):
                                        print("  [auto-walk]   [LOGOUT] Page navigated to login/home — logout confirmed.")
                                        _logout_clicked = True
                                        break

                                elif _lo_action == "scroll":
                                    _dir = _lo_decision.get("scroll_direction", "up")
                                    _amt = int(_lo_decision.get("scroll_amount", 300))
                                    _dy  = _amt if _dir == "down" else -_amt
                                    active_page.mouse.wheel(0, _dy)
                                    active_page.wait_for_timeout(600)

                                elif _lo_action == "wait":
                                    active_page.wait_for_timeout(int(_lo_decision.get("wait_ms", 1500)))

                            if not _logout_clicked:
                                print(
                                    f"  [auto-walk]   [LOGOUT] Could not complete logout "
                                    f"after {_MAX_LOGOUT_STEPS} attempts."
                                )
                        except Exception as _logout_exc:
                            print(f"  [auto-walk]   [LOGOUT] Attempt failed: {_logout_exc}")

                        cap_done = {
                            "step":                step_num + 2,
                            "action_type":         "done",
                            "element_description": (
                                f"Pattern capture limit reached: {_iters_now} of "
                                f"{walk_pattern_cap} configured iteration(s) captured."
                            ),
                            "reasoning": (
                                f"walk_pattern_cap={walk_pattern_cap}: all required "
                                "per-item selectors are captured. The generated prompt "
                                "will handle the full runtime loop."
                            ),
                            "page_context":  "pattern_cap_reached",
                            "page_url":      active_page.url,
                            "page_title":    active_page.title(),
                            "clicked_at":    None,
                            "element":       None,
                            "screenshot":    shot_path,
                            "typed_text":    None,
                            "task_complete": True,
                            "skipped":       False,
                            "error":         None,
                        }
                        element_details.append(cap_done)
                        return element_details
            else:
                print(f"  [auto-walk]   Step {step_num} FAILED after {MAX_RETRIES} attempts.")
                failed_entry = {
                    "step":                step_num,
                    "action_type":         "error",
                    "element_description": "",
                    "reasoning":           "",
                    "page_context":        _infer_page_context(active_page.url, active_page.title()),
                    "page_url":            active_page.url,
                    "page_title":          active_page.title(),
                    "clicked_at":          None,
                    "element":             None,
                    "screenshot":          shot_path,
                    "typed_text":          None,
                    "task_complete":       False,
                    "skipped":             False,
                    "error":               last_error,
                }
                element_details.append(failed_entry)
                action_history.append({"step": step_num, "action_type": "error",
                                       "error": last_error, "element_description": "",
                                       "reasoning": "Step failed"})

        print(f"\n  [auto-walk] Walk complete. {len(element_details)} step(s) recorded.")
        return element_details

    finally:
        try:
            _nova.stop()
        except Exception:
            pass


def _infer_page_context(url: str, title: str) -> str:
    """
    Infers a short page context label from URL and title for logging.
    """
    url_lower = url.lower()
    title_lower = title.lower()

    if "login" in url_lower or "login" in title_lower:
        return "login_page"
    if "password" in url_lower:
        return "password_page"
    if "dashboard" in url_lower or "dashboard" in title_lower:
        return "dashboard"
    if "ais" in url_lower:
        return "ais_portal"
    if "download" in title_lower or "download" in url_lower:
        return "download_page"
    return "page"


def format_autonomous_walk_for_agent(element_details: list) -> str:
    """
    Formats the autonomous walk results into a structured text block
    for the code generation prompt.

    Produces the same format as format_element_details_for_agent() for
    backward compatibility with bedrock_agent_script_generator.
    """
    lines = [
        "=== ELEMENT DETAILS FROM AUTONOMOUS VISION WALK ===",
        "These elements were discovered by an autonomous vision agent.",
        "The agent was given a high-level goal and decided every action itself.",
        "Each entry shows what the agent did, the element it interacted with,",
        "and the page state at that moment.",
        "",
    ]

    for entry in element_details:
        step_num   = entry.get("step", "?")
        action_type = entry.get("action_type", "?")
        desc       = entry.get("element_description", "")
        reasoning  = entry.get("reasoning", "")
        el         = entry.get("element")
        url        = entry.get("page_url", "")
        title      = entry.get("page_title", "")
        at         = entry.get("clicked_at")
        ctx        = entry.get("page_context", "")
        typed      = entry.get("typed_text")
        error      = entry.get("error")
        skipped    = entry.get("skipped", False)
        done       = action_type in ("done",)

        lines.append(f"{'-'*60}")
        lines.append(f"STEP {step_num}  [{ctx}]  action={action_type.upper()}")
        lines.append(f"  Description : {desc[:100]}")
        lines.append(f"  Reasoning   : {reasoning[:120]}")
        lines.append(f"  Page URL    : {url}")
        lines.append(f"  Page Title  : {title}")

        if done:
            lines.append("  STATUS      : TASK COMPLETE")
        elif skipped:
            lines.append("  STATUS      : SKIPPED (element not visible)")
        elif error:
            lines.append(f"  STATUS      : FAILED - {error[:120]}")
        elif at:
            lines.append(f"  Clicked at  : ({at['x']}, {at['y']})")

        if typed:
            lines.append(f"  Typed       : {typed}")

        if el:
            playwright_call = _recommend_playwright_locator(el)
            lines.append(f"  Element tag : <{el['tag']}>")
            if el.get("id"):              lines.append(f"  id          : {el['id']}")
            if el.get("name"):            lines.append(f"  name        : {el['name']}")
            if el.get("placeholder"):     lines.append(f"  placeholder : {el['placeholder']}")
            if el.get("aria_label"):      lines.append(f"  aria-label  : {el['aria_label']}")
            if el.get("formcontrolname"): lines.append(f"  formcontrol : {el['formcontrolname']}")
            if el.get("role"):            lines.append(f"  role        : {el['role']}")
            if el.get("text"):            lines.append(f"  text        : {el['text'][:80]}")
            if el.get("href"):            lines.append(f"  href        : {el['href'][:80]}")
            sel_str = el.get("selector", "n/a")
            if el.get("selector_ambiguous"):
                lines.append(f"  BEST_SELECTOR   : {sel_str}")
                lines.append(f"  *** SELECTOR IS AMBIGUOUS - always append .first ***")
            else:
                lines.append(f"  BEST_SELECTOR   : {sel_str}")
            lines.append(f"  PLAYWRIGHT_CALL : {playwright_call}")
            lines.append(f"  pos=({el['rect']['x']},{el['rect']['y']}) | "
                         f"size={el['rect']['width']}x{el['rect']['height']}")
        else:
            lines.append("  Element     : (not captured)")

        lines.append("")

    return "\n".join(lines)


def run_vision_walk(
    start_url: str,
    vision_nav_steps: list,
    after_action_handler=None,
    screenshots_dir: str = "screenshots"
) -> list:
    """
    Vision-based multi-page browser walk.

    For each step in vision_nav_steps:
      1. Take a screenshot of the current page state.
      2. Call the Bedrock vision agent (via bedrock_agent_script_generator) with
         the screenshot + step description to get the (x, y) coordinate to click.
      3. Perform the click (or type) at that coordinate.
      4. On success, query the DOM element at the clicked coordinate and save its
         details along with the step metadata.
      5. On failure, retake the screenshot and let the agent retry with context
         about what went wrong (up to MAX_RETRIES per step).
      6. Save each step's screenshot to screenshots/ for the final code-gen call.

    Parameters
    ----------
    start_url : str
        Starting URL for the browser session
    vision_nav_steps : list
        List of step definitions from the agent_inputs scenario
    after_action_handler : callable, optional
        Function to handle after-actions (typing, selections, etc.)
        Signature: handler(page, after_action, clicked_x, clicked_y, step_context) -> str
    screenshots_dir : str
        Directory where screenshots should be saved

    Returns a list of element_detail dicts, one per successfully completed step.
    Each dict has:
      {
        "step":         int,
        "description":  str,
        "page_context": str,
        "page_url":     str,
        "page_title":   str,
        "clicked_at":   {x, y} | None,
        "element":      {...DOM details...} | None,
        "screenshot":   str (file path),
        "action":       str,
        "typed_text":   str | None,
        "after_action": str | None,
      }
    """
    # Lazy import to avoid circular dependency (bedrock module imports agent_inputs)
    from bedrock_vision import decide_click_coordinates

    import time as _time

    MAX_RETRIES = 3
    SCREENSHOTS_DIR = screenshots_dir
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

    print("  [vision-walk] Starting vision-based walk ...")

    element_details = []

    from nova_act import NovaAct

    with NovaAct(starting_page=start_url, nova_act_api_key=NOVA_ACT_API_KEY) as nova:
        active_page = nova.page
        active_page.set_default_timeout(90_000)

        # Wait for initial page load — 90s to tolerate slow government/portal sites
        try:
            active_page.wait_for_load_state("domcontentloaded", timeout=90_000)
        except Exception:
            pass
        active_page.wait_for_timeout(3000)

        for step_def in vision_nav_steps:
            step_num   = step_def["step"]
            desc       = step_def["description"]
            action     = step_def["action"]          # "click" | "click_if_visible"
            after_act  = step_def.get("after_action")  # "type_pan" | "type_password" | "select_fy" | None
            shot_name  = step_def.get("screenshot_name", f"step{step_num:02d}.png")
            shot_path  = os.path.join(SCREENSHOTS_DIR, shot_name)
            wait_after = step_def.get("wait_after_ms", 2000)

            print(f"\n  [vision-walk] --- Step {step_num}: {desc[:70]}...")

            last_error    = None
            click_result  = None

            for attempt in range(1, MAX_RETRIES + 1):
                # 1. Take screenshot
                try:
                    active_page.wait_for_load_state("domcontentloaded", timeout=10_000)
                except Exception:
                    pass
                active_page.wait_for_timeout(1500)

                screenshot_b64, screenshot_media_type = _take_screenshot_as_b64(active_page)
                _save_screenshot(active_page, shot_path)
                print(f"  [vision-walk]   Attempt {attempt}: screenshot taken -> {shot_path}")

                # 2. Ask Bedrock where to click
                try:
                    coord_result = decide_click_coordinates(
                        screenshot_b64=screenshot_b64,
                        step_description=desc,
                        step_num=step_num,
                        attempt=attempt,
                        previous_error=last_error,
                        action_type=action,
                        page_url=active_page.url,
                    )
                except Exception as e:
                    print(f"  [vision-walk]   Bedrock call failed: {e}")
                    last_error = str(e)
                    _time.sleep(2)
                    continue

                # coord_result = {"x": int, "y": int, "reasoning": str, "skip": bool}
                if coord_result.get("skip"):
                    print(f"  [vision-walk]   Agent says SKIP this step (element not visible).")
                    click_result = {"skipped": True, "step": step_num}
                    break

                cx = coord_result["x"]
                cy = coord_result["y"]
                reasoning = coord_result.get("reasoning", "")
                print(f"  [vision-walk]   Agent chose coordinate ({cx}, {cy}). Reason: {reasoning[:80]}")

                # 3. Perform the action
                try:
                    # Query the element at the coordinate BEFORE clicking -
                    # after a click the page may navigate and the same coordinate
                    # will resolve to a completely different element on the new page.
                    element_info = _element_at_coordinate(active_page, cx, cy)

                    active_page.mouse.click(cx, cy)
                    active_page.wait_for_timeout(500)

                    # 4. Handle after_action (typing / FY selection)
                    typed_text = None
                    if after_act and after_action_handler:
                        # Use the scenario-specific handler if provided
                        try:
                            action_config = after_action_handler(
                                active_page,
                                after_act,
                                cx,
                                cy,
                                step_def
                            )
                            
                            if action_config:
                                # Handle generic action types
                                typed_text = _handle_generic_action(
                                    active_page,
                                    action_config,
                                    cx, cy,
                                    step_num
                                )
                                if typed_text:
                                    print(f"  [vision-walk]   After-action completed: {typed_text}")
                        except Exception as e:
                            print(f"  [vision-walk]   WARNING: After-action handler failed: {e}")
                            typed_text = f"[After-action failed: {e}]"

                    # Wait for page to settle
                    active_page.wait_for_timeout(wait_after)

                    # Record result
                    click_result = {
                        "step":         step_num,
                        "description":  desc,
                        "page_context": step_def.get("page_context", ""),
                        "page_url":     active_page.url,
                        "page_title":   active_page.title(),
                        "clicked_at":   {"x": cx, "y": cy},
                        "element":      element_info,
                        "screenshot":   shot_path,
                        "action":       action,
                        "typed_text":   typed_text,
                        "after_action": after_act,
                        "reasoning":    reasoning,
                    }
                    print(f"  [vision-walk]   Step {step_num} SUCCESS. "
                          f"Element: <{element_info['tag'] if element_info else '?'}> "
                          f"selector={element_info['selector'] if element_info else 'n/a'}")
                    break  # success - no more retries needed

                except Exception as e:
                    last_error = str(e)
                    print(f"  [vision-walk]   Click/action failed: {e}. Will retry ...")
                    _time.sleep(1)

            if click_result:
                element_details.append(click_result)
            else:
                print(f"  [vision-walk]   Step {step_num} FAILED after {MAX_RETRIES} attempts.")
                element_details.append({
                    "step":         step_num,
                    "description":  desc,
                    "page_context": step_def.get("page_context", ""),
                    "page_url":     active_page.url,
                    "page_title":   active_page.title(),
                    "clicked_at":   None,
                    "element":      None,
                    "screenshot":   shot_path,
                    "action":       action,
                    "typed_text":   None,
                    "after_action": after_act,
                    "error":        last_error,
                })

    print(f"\n  [vision-walk] Walk complete. {len(element_details)} step(s) recorded.")
    return element_details


def format_element_details_for_agent(element_details: list) -> str:
    """
    Formats the list of element details collected during the vision walk into
    a structured text block for the final Bedrock code-generation call.

    Each entry describes one automation step: what the agent clicked, the DOM
    element it found there (with its selector), and the page URL at that point.
    """
    lines = [
        "=== ELEMENT DETAILS FROM VISION WALK ===",
        "These elements were discovered by a live vision-based browser session.",
        "Each entry shows the element clicked for a specific step, its DOM selector,",
        "and associated attributes. Use these selectors in the generated script.",
        "",
    ]

    for entry in element_details:
        step_num = entry.get("step", "?")
        desc     = entry.get("description", "")
        el       = entry.get("element")
        url      = entry.get("page_url", "")
        title    = entry.get("page_title", "")
        at       = entry.get("clicked_at")
        ctx      = entry.get("page_context", "")
        typed    = entry.get("typed_text")
        error    = entry.get("error")
        skipped  = entry.get("skipped", False)

        lines.append(f"{'-'*60}")
        lines.append(f"STEP {step_num}  [{ctx}]")
        lines.append(f"  Description : {desc[:100]}")
        lines.append(f"  Page URL    : {url}")
        lines.append(f"  Page Title  : {title}")

        if skipped:
            lines.append("  STATUS      : SKIPPED (element not visible - handle conditionally)")
        elif error:
            lines.append(f"  STATUS      : FAILED - {error[:120]}")
        elif at:
            lines.append(f"  Clicked at  : ({at['x']}, {at['y']})")

        if typed:
            lines.append(f"  Typed       : {typed}")

        if el:
            playwright_call = _recommend_playwright_locator(el)
            lines.append(f"  Element tag : <{el['tag']}>")
            if el.get("id"):              lines.append(f"  id          : {el['id']}")
            if el.get("name"):            lines.append(f"  name        : {el['name']}")
            if el.get("placeholder"):     lines.append(f"  placeholder : {el['placeholder']}")
            if el.get("aria_label"):      lines.append(f"  aria-label  : {el['aria_label']}")
            if el.get("formcontrolname"): lines.append(f"  formcontrol : {el['formcontrolname']}")
            if el.get("role"):            lines.append(f"  role        : {el['role']}")
            if el.get("text"):            lines.append(f"  text        : {el['text'][:80]}")
            if el.get("href"):            lines.append(f"  href        : {el['href'][:80]}")
            sel_str = el['selector']
            if el.get("selector_ambiguous"):
                lines.append(f"  BEST_SELECTOR   : {sel_str}")
                lines.append(f"  *** SELECTOR IS AMBIGUOUS - always append .first when using it ***")
            else:
                lines.append(f"  BEST_SELECTOR   : {sel_str}")
            lines.append(f"  PLAYWRIGHT_CALL : {playwright_call}")
            lines.append(f"  pos=({el['rect']['x']},{el['rect']['y']}) | "
                         f"size={el['rect']['width']}x{el['rect']['height']}")
        else:
            lines.append("  Element     : (not captured)")

        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Legacy helpers kept for backward compatibility
# ---------------------------------------------------------------------------

def get_dom_multi_page(
    start_url: str,
    walk_steps: list,
    mode: str = None,
) -> dict:
    """
    Legacy multi-page DOM walker (kept for backward compatibility).
    The new approach uses run_vision_walk() instead.
    """
    from nova_act import NovaAct
    import time as _time

    resolved_mode = (mode or DOM_INSPECTOR_MODE).lower()
    if resolved_mode == "stealth":
        print("  [DOM-multi] NOTE: multi-page walk always uses NovaAct (bot-detection bypass).")

    snapshots = {}

    def _snap(page, name: str, screenshot_filename: str) -> dict:
        """Capture DOM + dialogs for the current page state."""
        try:
            page.wait_for_load_state("networkidle", timeout=15_000)
        except Exception:
            pass
        page.wait_for_timeout(2000)

        elements = page.evaluate(_DOM_EXTRACT_JS)
        dialogs  = page.evaluate(_DIALOG_DETECT_JS)
        data = {
            "page_title": page.title(),
            "url":        page.url,
            "interactive_elements": elements,
            "dialogs":    dialogs,
        }
        dialog_note = f", {len(dialogs)} dialog(s)" if dialogs else ""
        print(f"  [DOM-multi] '{name}' - {len(elements)} elements{dialog_note}. ({page.url})")
        return data

    print("  [DOM-multi] Starting multi-page DOM walk ...")
    with NovaAct(starting_page=start_url, nova_act_api_key=NOVA_ACT_API_KEY) as nova:
        active_page = nova.page

        for step in walk_steps:
            name        = step["name"]
            shot_file   = step.get("screenshot_file", f"dom_{name}.png")
            snap_before = step.get("snap_before", False)
            snap_after  = step.get("snap_after",  True)
            action      = step.get("action")

            if snap_before:
                snapshots[f"{name}_before"] = _snap(active_page, f"{name}_before",
                                                     f"dom_{name}_before.png")

            if action:
                try:
                    action(active_page)
                except Exception as e:
                    print(f"  [DOM-multi] WARNING: Step '{name}' action failed: {e}")

            if snap_after:
                snapshots[name] = _snap(active_page, name, shot_file)

    print(f"  [DOM-multi] Walk complete. {len(snapshots)} snapshots captured.")
    return snapshots


def format_multi_page_dom_for_agent(snapshots: dict, page_labels: dict = None) -> str:
    """
    Legacy formatter. Kept for backward compatibility.
    """
    sections = []
    for key, dom_data in snapshots.items():
        label = (page_labels or {}).get(key, key.upper().replace("_", " "))
        header = f"\n{'='*70}\n  {label}\n{'='*70}\n"
        sections.append(header + format_dom_for_agent(dom_data))
    return "\n".join(sections)


def _recommend_playwright_locator(el: dict) -> str:
    """
    Returns the best Playwright locator expression for an element based on its
    available attributes, in order of stability/readability.
    """
    tag = el["tag"]

    if tag == "button" or el["role"] in ("button", "link"):
        label = el.get("text") or el.get("aria_label") or el.get("value", "")
        if label:
            return f'page.get_by_role("{el["role"] or tag}", name="{label[:60]}")'

    if el.get("placeholder"):
        return f'page.get_by_placeholder("{el["placeholder"]}")'

    if el.get("aria_label"):
        return f'page.get_by_label("{el["aria_label"]}")'

    if el.get("formcontrolname"):
        fc = el["formcontrolname"]
        return f"page.locator(\"[formcontrolname='{fc}']\")"

    if el.get("name"):
        nm = el["name"]
        return f"page.locator(\"[name='{nm}']\")"

    if el.get("id"):
        return f'page.locator("#{el["id"]}")'

    if tag == "a" and el.get("text"):
        return f'page.get_by_role("link", name="{el["text"][:60]}")'

    if tag == "label" and el.get("text"):
        return f'page.get_by_text("{el["text"][:60]}")'

    return f'page.locator("{el["selector"]}")'


if __name__ == "__main__":
    TARGET_URL = os.getenv("LOGIN_URL", "https://eportal.incometax.gov.in/iec/foservices/#/login")
    print(f"Fetching live DOM from: {TARGET_URL}")
    print(f"(Inspector mode: {DOM_INSPECTOR_MODE})")

    dom = get_dom_structure(TARGET_URL)
    formatted = format_dom_for_agent(dom)

    print(formatted)
    print(f"\nTotal interactive elements found: {len(dom['interactive_elements'])}")

    with open("dom_snapshot.json", "w", encoding="utf-8") as f:
        json.dump(dom, f, indent=2, ensure_ascii=False)
    print("Full DOM snapshot saved to dom_snapshot.json")
