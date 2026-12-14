(function () {
    "use strict";

    const studyType = "text/x-deepcave-study";
    let sequence = 0;

    function send(store, data) {
        window.dash_clientside.set_props(store, {data: {...data, sequence: ++sequence}});
    }

    function addRun(zone, study) {
        send("lineage-drop", {lineage: zone.dataset.lineage, study: study});
    }

    document.addEventListener("dragstart", function (event) {
        const source = event.target.closest(".lineage-source-run[draggable=true]");
        if (!source) return;
        event.dataTransfer.setData(studyType, source.dataset.study);
        event.dataTransfer.effectAllowed = "copy";
    });

    document.addEventListener("dragover", function (event) {
        const zone = event.target.closest(".lineage-drop-zone");
        if (!zone || !event.dataTransfer.types.includes(studyType)) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = "copy";
        zone.classList.add("is-over");
    });

    document.addEventListener("dragleave", function (event) {
        event.target.closest(".lineage-drop-zone")?.classList.remove("is-over");
    });

    document.addEventListener("drop", function (event) {
        const zone = event.target.closest(".lineage-drop-zone");
        const study = zone && event.dataTransfer.getData(studyType);
        if (!study) return;
        event.preventDefault();
        zone.classList.remove("is-over");
        addRun(zone, study);
    });

    document.addEventListener("dragend", function () {
        document.querySelector(".lineage-drop-zone.is-over")?.classList.remove("is-over");
    });

    document.addEventListener("click", function (event) {
        const clearObjective = event.target.closest(".lineage-objective-clear");
        if (clearObjective) {
            const input = clearObjective.parentElement.querySelector("input");
            window.dash_clientside.set_props(JSON.parse(input.id), {value: ""});
            input.focus();
            return;
        }
        const membership = event.target.closest(".lineage-source-membership");
        if (membership) {
            window.dash_clientside.set_props("lineage-select", {value: membership.dataset.lineage});
            return;
        }
        const source = event.target.closest(".lineage-source-run:not(:disabled)");
        if (!source) return;
        const zone = source.closest(".lineage-workspace").querySelector(".lineage-drop-zone");
        if (zone) addRun(zone, source.dataset.study);
    });

    document.addEventListener("change", function (event) {
        const field = event.target;
        if (field.matches(".lineage-study-name")) {
            const node = field.closest("[data-node]");
            send("lineage-inline-edit", {
                lineage: node.dataset.lineage,
                node: node.dataset.node,
                field: field.name,
                value: field.value,
            });
            return;
        }
        const isPicker = field.matches(".lineage-objective-picker");
        if (!isPicker && !field.matches(".lineage-edge-input")) return;
        const edge = field.closest("[data-edge]");
        const input = isPicker ? field.parentElement.querySelector("input") : field;
        const value = field.value;
        if (isPicker) {
            window.dash_clientside.set_props(edge ? input.id : JSON.parse(input.id), {value});
            field.value = "";
        }
        if (!edge) return;
        if (input.name === "objective") {
            const picker = edge.querySelector(".lineage-objective-picker");
            const objective = value.trim();
            const option = Array.from(picker?.options ?? []).find((item) => item.value === objective);
            edge.querySelector(".lineage-edge-value").textContent = option?.textContent || objective;
        }
        send("lineage-inline-edit", {
            lineage: edge.dataset.lineage,
            edge: edge.dataset.edge,
            field: input.name,
            value,
        });
    });

    document.addEventListener("keydown", function (event) {
        if (event.key !== "Enter" || event.isComposing || !event.target.matches(".lineage-study-name")) return;
        event.preventDefault();
        event.target.blur();
    });
}());
