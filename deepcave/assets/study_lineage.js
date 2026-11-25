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
            const input = clearObjective.previousElementSibling;
            window.dash_clientside.set_props(JSON.parse(input.id), {value: ""});
            input.focus();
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
        if (!field.matches(".lineage-edge-input")) return;
        const edge = field.closest("[data-edge]");
        if (field.name === "objective") {
            const value = field.value.trim();
            const option = Array.from(field.list.options).find((item) => item.value === value);
            edge.querySelector(".lineage-edge-value").textContent = option?.dataset.display || value;
        }
        send("lineage-inline-edit", {
            lineage: edge.dataset.lineage,
            edge: edge.dataset.edge,
            field: field.name,
            value: field.value,
        });
    });

    document.addEventListener("keydown", function (event) {
        if (event.key !== "Enter" || event.isComposing || !event.target.matches(".lineage-study-name")) return;
        event.preventDefault();
        event.target.blur();
    });
}());
