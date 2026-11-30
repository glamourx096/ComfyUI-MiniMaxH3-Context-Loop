import {app} from "/scripts/app.js";
import {inputSource, nodeType} from "./h3_reference_preview_core.mjs?v=0.7.27";
import {
    PROJECT_ASSET_CATALOG_CHANGED_EVENT,
    serializedProjectAssetCatalog,
} from "./h3_project_asset_sync_core.mjs?v=0.7.3";
import {bindNodeWheel} from "./h3_dom_wheel.mjs?v=0.7.1";

const NODE_TYPE = "MiniMaxH3ProjectAssetImages";
const WIDGET_NAME = "h3_project_asset_images";

function el(tag, className = "", text = null) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== null) item.textContent = text;
    return item;
}

function widget(node, name) {
    return node?.widgets?.find(item => item.name === name) ?? null;
}

function carouselFor(node) {
    const source = inputSource(node, "project_assets");
    return nodeType(source) === "MiniMaxH3ProjectAssetManager"
        || nodeType(source) === "MiniMaxH3ProjectAssetTree" ? source : null;
}

function pictureTags(carousel) {
    const catalog = serializedProjectAssetCatalog(
        widget(carousel, "catalog_json")?.value);
    if (!catalog) return [];
    return (catalog.assets ?? []).filter(asset => (
        asset && asset.enabled !== false && asset.kind === "image"
        && String(asset.tag ?? "").trim()
    ));
}

function selectedTags(node) {
    const tags = widget(node, "tags");
    const seen = new Set();
    return String(tags?.value ?? "").split(",")
        .map(part => part.trim().replace(/^@+/, ""))
        .filter(tag => tag && !seen.has(tag) && seen.add(tag));
}

function writeTags(node, tags) {
    const tagsWidget = widget(node, "tags");
    if (!tagsWidget) return;
    const value = tags.join(", ");
    if (tagsWidget.value === value) return;
    tagsWidget.value = value;
    tagsWidget.callback?.(value);
    node.graph?.setDirtyCanvas?.(true, true);
}

function injectStyles() {
    if (document.getElementById("h3pai-styles")) return;
    const style = el("style");
    style.id = "h3pai-styles";
    style.textContent = `
      .h3pai-root { display:flex; flex-direction:column; gap:6px; padding:6px 8px;
        box-sizing:border-box; font:12px/1.35 sans-serif; }
      .h3pai-head { display:flex; align-items:center; justify-content:space-between;
        gap:8px; color:var(--fg-color, #ddd); opacity:.8; }
      .h3pai-chips { display:flex; flex-wrap:wrap; gap:6px; }
      .h3pai-chip { display:flex; align-items:center; gap:6px; padding:3px 8px;
        border-radius:12px; border:1px solid var(--border-color, #555);
        background:var(--comfy-input-bg, #222); color:var(--fg-color, #ddd);
        cursor:pointer; font:inherit; }
      .h3pai-chip:hover { border-color:var(--p-highlight-color, #4a90e2); }
      .h3pai-chip.is-selected { background:var(--p-primary-color, #2a5d9f);
        border-color:var(--p-primary-color, #2a5d9f); color:#fff; }
      .h3pai-chip-order { display:inline-flex; align-items:center;
        justify-content:center; min-width:15px; height:15px; border-radius:8px;
        background:rgba(255,255,255,.22); font-size:10px; }
      .h3pai-empty { opacity:.6; }
      .h3pai-clear { background:none; border:0; color:inherit; opacity:.7;
        cursor:pointer; text-decoration:underline; font:inherit; }
    `;
    document.head.append(style);
}

function mount(node) {
    if (node._h3ProjectAssetImagesMounted) return;
    if (typeof node.addDOMWidget !== "function") return;
    node._h3ProjectAssetImagesMounted = true;
    injectStyles();
    const root = el("div", "h3pai-root");
    const head = el("div", "h3pai-head");
    const hint = el("span", "", "Click pictures in reference order");
    const clear = el("button", "h3pai-clear", "clear");
    clear.type = "button";
    clear.addEventListener("click", () => {
        writeTags(node, []);
        render();
    });
    head.append(hint, clear);
    const chips = el("div", "h3pai-chips");
    root.append(head, chips);
    const dom = node.addDOMWidget(WIDGET_NAME, "h3-project-asset-images", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 66,
    });
    dom.serialize = false;
    bindNodeWheel(root, node, app);

    function render() {
        if (!node.graph) return;
        const carousel = carouselFor(node);
        const available = pictureTags(carousel);
        const selected = selectedTags(node);
        chips.replaceChildren();
        if (!carousel) {
            chips.append(el("span", "h3pai-empty",
                "Connect the Carousel's project_assets output."));
            return;
        }
        if (!available.length) {
            chips.append(el("span", "h3pai-empty",
                "This Run has no enabled pictures."));
            return;
        }
        const missing = selected.filter(tag => (
            !available.some(asset => asset.tag === tag)));
        for (const asset of available) {
            const index = selected.indexOf(asset.tag);
            const chip = el("button", `h3pai-chip${index >= 0 ? " is-selected" : ""}`);
            chip.type = "button";
            chip.title = [
                String(asset.original_name || "asset"),
                String(asset.role || ""),
                index >= 0 ? `Picture ${index + 1}` : "Click to add",
            ].filter(Boolean).join(" · ");
            if (index >= 0) chip.append(el("span", "h3pai-chip-order", String(index + 1)));
            chip.append(el("span", "", `@${asset.tag}`));
            chip.addEventListener("click", () => {
                const current = selectedTags(node);
                const at = current.indexOf(asset.tag);
                if (at >= 0) current.splice(at, 1);
                else current.push(asset.tag);
                writeTags(node, current);
                render();
            });
            chips.append(chip);
        }
        for (const tag of missing) {
            const chip = el("button", "h3pai-chip is-selected");
            chip.type = "button";
            chip.title = "This tag is not an enabled picture right now";
            chip.append(el("span", "h3pai-chip-order",
                String(selected.indexOf(tag) + 1)));
            chip.append(el("span", "", `@${tag}`));
            chip.disabled = true;
            chips.append(chip);
        }
    }

    node._h3ProjectAssetImagesRefresh = render;
    const tagsWidget = widget(node, "tags");
    if (tagsWidget) {
        const callback = tagsWidget.callback;
        tagsWidget.callback = function () {
            const result = callback?.apply(this, arguments);
            render();
            return result;
        };
    }
    const connections = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const result = connections?.apply(this, arguments);
        render();
        return result;
    };
    const removed = node.onRemoved;
    node.onRemoved = function () {
        node._h3ProjectAssetImagesMounted = false;
        node._h3ProjectAssetImagesRefresh = null;
        return removed?.apply(this, arguments);
    };
    queueMicrotask(render);
}

globalThis.addEventListener?.(PROJECT_ASSET_CATALOG_CHANGED_EVENT, () => {
    for (const node of app.graph?._nodes ?? []) {
        if (nodeType(node) === NODE_TYPE) node._h3ProjectAssetImagesRefresh?.();
    }
});

app.registerExtension({
    name: "minimax_h3_context_loop.project_asset_images",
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
                this._h3ProjectAssetImagesRefresh?.();
            });
            return result;
        };
    },
});
