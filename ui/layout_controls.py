"""
Close / reopen / drag-resize of the "Nhật ký hệ thống" panel, done entirely in the browser.

Why frontend-only: any Python rerun stops the script, and with it an answer that is still
streaming. So the panel state never goes through st.session_state: it is an attribute and a
CSS variable on <html> (read by the CSS in chat_page.py), remembered in sessionStorage for
this tab only.

Hooks used: the `st-key-<key>` CSS class Streamlit gives keyed containers (`log_panel`,
`workspace`) and the panel's ::before pseudo-element as the drag handle. No Streamlit DOM is
created, moved or removed; listeners are delegated on `document`, so they survive re-renders.
"""

import streamlit as st

_JS = """
export default function () {
  if (window.__presalesLogPanel) return;   // one set of listeners per page, however many mounts
  window.__presalesLogPanel = true;

  const root = document.documentElement;
  const MIN_LOG = 260, MIN_CHAT = 360, NARROW = 900, EDGE = 8;
  const store = {
    get: (k) => { try { return sessionStorage.getItem(k); } catch { return null; } },
    set: (k, v) => { try { sessionStorage.setItem(k, v); } catch { /* private mode: no memory */ } },
  };
  const savedWidth = () => Number(store.get("presales.logWidth")) || 0;

  function applyWidth(w) {
    const ws = document.querySelector(".st-key-workspace");
    if (!w || !ws) return;
    const max = Math.max(MIN_LOG, ws.clientWidth - MIN_CHAT);
    root.style.setProperty("--log-w", Math.round(Math.min(Math.max(w, MIN_LOG), max)) + "px");
  }
  function setHidden(hidden, remember) {
    root.toggleAttribute("data-log-hidden", hidden);
    if (remember) store.set("presales.logHidden", hidden ? "1" : "0");
    if (hidden) return;
    applyWidth(savedWidth());
    // the small-screen drawer needs an opaque background in the current theme
    root.style.setProperty("--app-bg", getComputedStyle(document.body).backgroundColor);
  }

  const remembered = store.get("presales.logHidden");
  setHidden(remembered === null ? window.innerWidth < NARROW : remembered === "1", false);

  document.addEventListener("click", (e) => {
    const btn = e.target.closest && e.target.closest("[data-log-action]");
    if (btn) setHidden(btn.dataset.logAction === "close", true);
  });

  document.addEventListener("pointerdown", (e) => {
    const panel = e.target;   // a hit on the ::before handle targets the panel itself
    if (e.button !== 0 || window.innerWidth < NARROW || !panel.classList ||
        !panel.classList.contains("st-key-log_panel")) return;
    const rect = panel.getBoundingClientRect();
    if (e.clientX > rect.left + EDGE) return;
    e.preventDefault();
    panel.setPointerCapture(e.pointerId);
    root.setAttribute("data-log-resizing", "");
    const move = (ev) => applyWidth(rect.right - ev.clientX);
    const end = () => {
      panel.removeEventListener("pointermove", move);
      panel.removeEventListener("pointerup", end);
      panel.removeEventListener("pointercancel", end);
      root.removeAttribute("data-log-resizing");
      store.set("presales.logWidth", String(Math.round(panel.getBoundingClientRect().width)));
    };
    panel.addEventListener("pointermove", move);
    panel.addEventListener("pointerup", end);
    panel.addEventListener("pointercancel", end);
  });

  window.addEventListener("resize", () => applyWidth(savedWidth()));
}
"""

_BUTTON_CSS = (
    "display:inline-flex;align-items:center;justify-content:center;width:2rem;height:2rem;"
    "border-radius:.5rem;border:1px solid rgba(128,128,128,.35);background:transparent;"
    "color:inherit;cursor:pointer;padding:0"
)
# lucide "panel-right-close" / "panel-right-open"
_ICON = ("<svg width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
         "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
         "<rect width='18' height='18' x='3' y='3' rx='2'/><path d='M15 3v18'/><path d='{}'/></svg>")

_close = st.components.v2.component(
    "presales_log_close",
    html=(f"<button type='button' data-log-action='close' title='Thu gọn nhật ký hệ thống' "
          f"aria-label='Thu gọn nhật ký hệ thống' style=\"{_BUTTON_CSS}\">{_ICON.format('m8 9 3 3-3 3')}</button>"),
    js=_JS,
    isolate_styles=False,
)
_open = st.components.v2.component(
    "presales_log_open",
    html=(f"<button type='button' data-log-action='open' title='Mở nhật ký hệ thống' "
          f"aria-label='Mở nhật ký hệ thống' style=\"{_BUTTON_CSS};position:fixed;right:.75rem;"
          f"top:9.75rem;z-index:999991;width:2.5rem;height:2.5rem;"
          f"background:rgba(91,108,255,.15);border-color:#5b6cff\">{_ICON.format('m10 15-3-3 3-3')}</button>"),
    js=_JS,
    isolate_styles=False,
)


def log_close_button() -> None:
    _close(key="log_close")


def log_open_button() -> None:
    _open(key="log_open")
