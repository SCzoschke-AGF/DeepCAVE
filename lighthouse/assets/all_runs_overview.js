/* Close the columns menu when clicking outside it, including after page navigation. */
(function () {
    "use strict";

    const widths = new Map();
    let drag = null;
    let frame = null;
    let suppressClickUntil = 0;

    function selection() {
        const count = document.getElementById("all-runs-selection-count");
        const {selected = [], displayed = []} = JSON.parse(count?.dataset.selection || "{}");
        return {selected: new Set(selected), displayed};
    }

    function bindSelectAll(cell) {
        if (!cell) return;
        let checkbox = cell.querySelector("input");
        if (!checkbox) {
            checkbox = document.createElement("input");
            checkbox.type = "checkbox";
            checkbox.setAttribute("aria-label", "Select all filtered runs");
            checkbox.addEventListener("change", function () {
                const {selected, displayed} = selection();
                displayed.forEach(function (index) {
                    if (checkbox.checked) selected.add(index);
                    else selected.delete(index);
                });
                window.dash_clientside.set_props("all-runs-table", {
                    selected_rows: Array.from(selected),
                });
            });
            cell.appendChild(checkbox);
        }
        const {selected, displayed} = selection();
        const checked = displayed.filter(function (index) { return selected.has(index); }).length;
        checkbox.disabled = displayed.length === 0;
        checkbox.checked = checked > 0 && checked === displayed.length;
        checkbox.indeterminate = checked > 0 && checked < displayed.length;
    }

    function headers(table) {
        const rows = Array.from(table.querySelectorAll("tr"))
            .filter(function (row) { return row.querySelector("th.dash-header"); });
        return rows.length ? Array.from(rows[rows.length - 1].querySelectorAll("th.dash-header")) : [];
    }

    function applyWidths(table) {
        const columns = headers(table);
        let total = columns[0]?.parentElement.querySelector(".dash-select-header")
            ?.getBoundingClientRect().width || 0;
        columns.forEach(function (header) {
            const id = header.getAttribute("data-dash-column");
            const width = widths.get(id);
            total += width || header.getBoundingClientRect().width;
            if (!width) return;
            table.querySelectorAll("[data-dash-column]").forEach(function (cell) {
                if (cell.getAttribute("data-dash-column") !== id || cell.colSpan > 1) return;
                ["width", "min-width", "max-width"].forEach(function (property) {
                    cell.style.setProperty(property, width + "px", "important");
                });
            });
        });
        if (columns.some(function (header) { return widths.has(header.getAttribute("data-dash-column")); })) {
            table.querySelectorAll("table").forEach(function (element) {
                element.style.width = total + "px";
                element.style.tableLayout = "auto";
            });
        }
    }

    function formatHeader(header, id) {
        const label = header.querySelector(".column-header-name");
        if (!label) return;
        const existing = label.parentElement.querySelector(".all-runs-metric-header");
        const hasMetadata = id.startsWith("[");
        label.hidden = hasMetadata;
        if (existing?.dataset.column === id) return;
        existing?.remove();
        if (!hasMetadata) {
            label.title = label.textContent;
            return;
        }

        // The column ID preserves the original name and source independently of display labels.
        const [metric, statistic] = JSON.parse(id);
        const isAttribute = metric === "study_attr" || metric === "trial_attr";
        const [source, name] = isAttribute ? [metric, statistic] : JSON.parse(metric);
        const sourceLabel = {
            objective: "Objective",
            user_attr: "User attribute",
            study_attr: "Study attribute",
            trial_attr: "Trial attribute",
        }[source];
        const metadata = isAttribute
            ? sourceLabel : sourceLabel + " · " + statistic[0].toUpperCase() + statistic.slice(1);
        const details = document.createElement("span");
        details.className = "all-runs-metric-header";
        details.dataset.column = id;
        const primary = document.createElement("span");
        primary.className = "all-runs-metric-name";
        primary.textContent = name;
        primary.title = name;
        const secondary = document.createElement("span");
        secondary.className = "all-runs-metric-meta";
        secondary.textContent = metadata;
        secondary.title = metadata;
        details.append(primary, secondary);
        label.after(details);
    }

    function bindHeaders() {
        frame = null;
        const table = document.getElementById("all-runs-table");
        if (!table) return;
        const columns = headers(table);
        bindSelectAll(columns[0]?.parentElement.querySelector(".dash-select-header"));
        columns.forEach(function (header) {
            const id = header.dataset.dashColumn;
            formatHeader(header, id);
            if (id === "lineage_expander") return;
            header.classList.add("all-runs-resizable-header");
            if (header.querySelector(".all-runs-resize-handle")) return;
            const handle = document.createElement("span");
            handle.className = "all-runs-resize-handle";
            handle.title = "Drag to resize column";
            header.appendChild(handle);
        });
        table.querySelectorAll('td[data-dash-column="run"] .dash-cell-value').forEach(function (label) {
            label.title = label.textContent;
        });
        applyWidths(table);
    }

    document.addEventListener("pointerdown", function (event) {
        document.querySelectorAll(".all-runs-column-menu[open]").forEach(function (menu) {
            if (!menu.contains(event.target)) {
                menu.open = false;
            }
        });
        const handle = event.target.closest(".all-runs-resize-handle");
        if (!handle || event.button !== 0) return;
        event.preventDefault();
        event.stopPropagation();
        const table = document.getElementById("all-runs-table");
        const header = handle.closest("th");
        headers(table).forEach(function (cell) {
            widths.set(cell.getAttribute("data-dash-column"), cell.getBoundingClientRect().width);
        });
        drag = {
            id: header.getAttribute("data-dash-column"),
            startX: event.clientX,
            startWidth: header.getBoundingClientRect().width,
        };
        document.body.classList.add("all-runs-resizing");
        applyWidths(table);
    }, true);

    document.addEventListener("pointermove", function (event) {
        if (!drag) return;
        event.preventDefault();
        widths.set(drag.id, Math.max(72, Math.round(drag.startWidth + event.clientX - drag.startX)));
        const table = document.getElementById("all-runs-table");
        if (table) applyWidths(table);
    }, true);

    function finishDrag() {
        if (!drag) return;
        drag = null;
        suppressClickUntil = Date.now() + 250;
        document.body.classList.remove("all-runs-resizing");
    }

    document.addEventListener("pointerup", finishDrag, true);
    document.addEventListener("pointercancel", finishDrag, true);
    window.addEventListener("blur", finishDrag);
    document.addEventListener("keydown", function (event) {
        if ((event.key === "Enter" || event.key === " ") &&
            event.target.closest(".all-runs-lineage-expander")) {
            // Keep Dash's cell keyboard handling from intercepting the button.
            event.stopPropagation();
        }
    }, true);
    document.addEventListener("click", function (event) {
        if (event.target.closest(".all-runs-resize-handle") ||
            (event.detail > 0 && Date.now() < suppressClickUntil &&
                event.target.closest("#all-runs-table"))) {
            event.preventDefault();
            event.stopPropagation();
            return;
        }
        const removeColumn = event.target.closest("#all-runs-table .column-header--delete");
        if (removeColumn) {
            event.preventDefault();
            event.stopPropagation();
            window.dash_clientside.set_props("all-runs-column-remove", {
                data: {
                    column: removeColumn.closest("th").getAttribute("data-dash-column"),
                    click: event.timeStamp,
                },
            });
            return;
        }
        const expander = event.target.closest(".all-runs-lineage-expander");
        if (!expander) return;
        event.preventDefault();
        event.stopPropagation();
        window.dash_clientside.set_props("all-runs-lineage-toggle", {
            data: {
                id: expander.dataset.lineageRun,
                expanded: expander.getAttribute("aria-expanded") === "false",
            },
        });
    }, true);

    new MutationObserver(function () {
        if (frame === null) frame = window.requestAnimationFrame(bindHeaders);
    }).observe(document.documentElement, {
        childList: true,
        subtree: true,
        characterData: true,
        attributeFilter: ["data-selection", "data-dash-column"],
    });
    bindHeaders();
}());
