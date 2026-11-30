import {app} from "/scripts/app.js";
import {api} from "/scripts/api.js";
import {inputSource, nodeType} from "./h3_reference_preview_core.mjs?v=0.7.27";
import {bindNodeWheel} from "./h3_dom_wheel.mjs?v=0.7.1";

const NODE_TYPE = "MiniMaxH3ProjectAssetPublish";
const WIDGET_NAME = "h3_project_asset_publish";
const PAUSE_EVENT = "minimax_h3_project_asset_pause";
const PAUSE_RESOLVED_EVENT = "minimax_h3_project_asset_pause_resolved";
const ROUTE = "/minimax_h3_context_loop/project-assets/publish";
const TAG_PATTERN = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;

const panels = new Set();
let timer = null;

function el(tag, className = "", text = null) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== null) item.textContent = text;
    return item;
}

function button(label, action, className = "h3pap-button") {
    const item = el("button", className, label);
    item.type = "button";
    item.addEventListener("click", action);
    return item;
}

function widget(node, name) {
    return node?.widgets?.find(item => item.name === name) ?? null;
}

function collapseWidget(item) {
    if (!item) return;
    item.hidden = true;
    item.options ??= {};
    item.options.hidden = true;
    item.type = "hidden";
    item.computeSize = () => [0, -4];
}

function carouselFor(node) {
    const source = inputSource(node, "project_assets");
    return nodeType(source) === "MiniMaxH3ProjectAssetManager"
        || nodeType(source) === "MiniMaxH3ProjectAssetTree" ? source : null;
}

function matchesNode(node, nodeId) {
    const id = String(nodeId ?? "");
    const own = String(node.id);
    return id === own || id.endsWith(`:${own}`);
}

function injectStyles() {
    if (document.getElementById("h3pap-styles")) return;
    const style = el("style");
    style.id = "h3pap-styles";
    style.textContent = `
      .h3pap-root { display:flex; flex-direction:column; gap:8px; padding:8px;
        box-sizing:border-box; font:12px/1.4 sans-serif;
        color:var(--fg-color, #ddd); }
      .h3pap-title { font-weight:600; }
      .h3pap-meta { opacity:.75; }
      .h3pap-tag { display:flex; flex-direction:column; gap:4px; }
      .h3pap-tag input { padding:5px 7px; border-radius:4px; font:inherit;
        border:1px solid var(--border-color, #555);
        background:var(--comfy-input-bg, #222); color:var(--fg-color, #ddd); }
      .h3pap-tag input.h3pap-invalid { border-color:#c74a4a; }
      .h3pap-warn { color:#e0a03a; }
      .h3pap-error { color:#d96a6a; }
      .h3pap-row { display:flex; gap:8px; flex-wrap:wrap; }
      .h3pap-button { padding:5px 12px; border-radius:4px; font:inherit;
        cursor:pointer; border:1px solid var(--border-color, #555);
        background:var(--comfy-input-bg, #222); color:var(--fg-color, #ddd); }
      .h3pap-button:disabled { opacity:.45; cursor:not-allowed; }
      .h3pap-button.is-primary { background:var(--p-primary-color, #2a5d9f);
        border-color:var(--p-primary-color, #2a5d9f); color:#fff; }
      .h3pap-empty { opacity:.65; }
    `;
    document.head.append(style);
}

function mount(node) {
    if (node._h3ProjectAssetPublishMounted) return;
    if (typeof node.addDOMWidget !== "function") return;
    node._h3ProjectAssetPublishMounted = true;
    injectStyles();
    const root = el("div", "h3pap-root");
    const title = el("div", "h3pap-title", "Ready to publish");
    const meta = el("div", "h3pap-meta", "");
    const warning = el("div", "h3pap-warn", "");
    const error = el("div", "h3pap-error", "");
    const field = el("div", "h3pap-tag");
    const label = el("label", "", "Tag to store this picture under");
    const input = el("input");
    input.type = "text";
    input.spellcheck = false;
    input.placeholder = "edit_001";
    field.append(label, input);
    const row = el("div", "h3pap-row");
    const keep = button("Continue", () => respond(input.value), "h3pap-button is-primary");
    const reject = button("Reject", () => respond(null, true));
    row.append(keep, reject);
    root.append(title, meta, warning, error, field, row);
    const dom = node.addDOMWidget(WIDGET_NAME, "h3-project-asset-publish", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 150,
    });
    dom.serialize = false;
    bindNodeWheel(root, node, app);
    const state = {pause: null, sending: false};
    const tagWidget = widget(node, "tag");
    if (tagWidget) collapseWidget(tagWidget);

    function runName() {
        return String(widget(carouselFor(node), "run_name")?.value ?? "").trim();
    }

    function show(pause) {
        state.pause = pause;
        state.sending = false;
        input.value = String(pause.proposal ?? "");
        title.textContent = `Publishing to ${pause.run_name}`;
        const source = pause.source
            ? `Source @${pause.source.tag}`
            : "No source asset";
        meta.textContent = [source, ...(pause.notes ?? [])].filter(Boolean).join(" · ");
        warning.textContent = pause.conflict
            ? `Tag @${pause.conflict.tag} is already used. Choose a different tag.`
            : "";
        error.textContent = String(pause.reason ?? "");
        keep.disabled = false;
        reject.disabled = false;
        validate();
        node.graph?.setDirtyCanvas?.(true, true);
    }

    function hide(requestId = null) {
        if (requestId && state.pause?.request_id !== requestId) return;
        state.pause = null;
        state.sending = false;
        title.textContent = "Ready to publish";
        warning.textContent = "";
        error.textContent = "";
        input.value = "";
        keep.disabled = true;
        reject.disabled = true;
        meta.textContent = runName()
            ? `Run ${runName()} · this workflow must own the Run`
            : "Connect the Carousel's project_assets output.";
        node.graph?.setDirtyCanvas?.(true, true);
    }

    function validate() {
        const value = input.value.trim().replace(/^@+/, "");
        const valid = !value || TAG_PATTERN.test(value);
        input.classList.toggle("h3pap-invalid", !valid);
        const taken = Boolean(state.pause?.conflict)
            && value === String(state.pause.conflict.tag ?? "");
        keep.disabled = state.sending || !value || !valid || taken;
        keep.title = taken
            ? "This tag belongs to another card; enter a different one."
            : (valid ? "" : "Start with a letter; letters, numbers, _ or - only.");
    }

    input.addEventListener("input", validate);

    async function respond(tag, rejected = false) {
        const pause = state.pause;
        if (!pause || state.sending) return;
        state.sending = true;
        validate();
        const body = rejected
            ? {request_id: pause.request_id}
            : {request_id: pause.request_id, tag: String(tag ?? "").trim()};
        try {
            const response = await api.fetchApi(
                `${ROUTE}/${rejected ? "reject" : "continue"}`, {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify(body),
                });
            const payload = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(payload.error
                || `Publish confirmation failed (${response.status})`);
            error.textContent = "";
            if (rejected) hide();
        } catch (failure) {
            state.sending = false;
            error.textContent = failure.message;
            validate();
        }
    }

    const connections = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const result = connections?.apply(this, arguments);
        if (!state.pause) hide();
        return result;
    };
    const removed = node.onRemoved;
    node.onRemoved = function () {
        panels.delete(panel);
        node._h3ProjectAssetPublishMounted = false;
        if (!panels.size && timer) {
            clearInterval(timer);
            timer = null;
        }
        return removed?.apply(this, arguments);
    };

    const panel = {
        node,
        show,
        hide,
        matches: nodeId => matchesNode(node, nodeId),
        paused: () => Boolean(state.pause),
    };
    panels.add(panel);
    ensureTimer();
    keep.disabled = true;
    reject.disabled = true;
    hide();
    queueMicrotask(restorePending);
}

function ensureTimer() {
    if (timer) return;
    timer = setInterval(restorePending, 20000);
}

async function restorePending() {
    // A page reload leaves the execution paused; recover its panel.
    try {
        const response = await api.fetchApi(`${ROUTE}/pending`, {cache: "no-store"});
        if (!response.ok) return;
        const payload = await response.json().catch(() => ({}));
        for (const pause of payload.items ?? []) {
            for (const panel of panels) {
                if (panel.matches(pause.node_id) && !panel.paused()) {
                    panel.show(pause);
                }
            }
        }
    } catch (_error) {
        // The next pause event still reaches a fresh tab.
    }
}

api.addEventListener(PAUSE_EVENT, event => {
    const pause = event?.detail ?? {};
    for (const panel of panels) {
        if (panel.matches(pause.node_id)) panel.show(pause);
    }
});

api.addEventListener(PAUSE_RESOLVED_EVENT, event => {
    const pause = event?.detail ?? {};
    for (const panel of panels) {
        if (panel.matches(pause.node_id)) panel.hide(pause.request_id);
    }
});

app.registerExtension({
    name: "minimax_h3_context_loop.project_asset_publish",
    beforeRegisterNodeDef(nodeType, data) {
        if (data.name !== NODE_TYPE) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            mount(this);
            return result;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = configured?.apply(this, arguments);
            queueMicrotask(() => {
                mount(this);
                setTimeout(restorePending, 400);
            });
            return result;
        };
    },
});
