(function () {
    "use strict";

    const boundPlots = new WeakSet();
    const indicators = new WeakSet();
    const template = document.createElement("template");
    template.innerHTML = `
        <div class="lighthouse-state" role="status">
            <svg viewBox="0 0 160 76" aria-hidden="true" focusable="false">
                <path class="lighthouse-beam" d="M80 24 147 8v32Z"/>
                <g class="lighthouse-tower">
                    <path d="M66 64l5-32h18l5 32Z M69 44h22 M68 54h24"/>
                    <path d="M72 18h16v14H72Z M69 18l11-9 11 9Z M69 32h22"/>
                </g>
                <circle class="lighthouse-lamp" cx="80" cy="24" r="2.5"/>
                <path class="lighthouse-water" d="M54 68q6-3 13 0t13 0 13 0 13 0"/>
            </svg>
            <span class="lighthouse-empty-label">Nothing in sight.</span>
            <span class="lighthouse-loading-label">Scanning the search space…</span>
        </div>`;

    function mountIndicator(graph) {
        if (indicators.has(graph)) return;
        indicators.add(graph);
        graph.append(template.content.cloneNode(true));
    }

    function bindPlot(plot) {
        if (boundPlots.has(plot)) return;
        const graph = plot.parentElement;
        if (!graph?.classList.contains("dash-graph") || !plot.on) return;
        boundPlots.add(plot);

        function update() {
            const layout = plot._fullLayout;
            // Keep deliberate Plotly messages and other layout-only figures visible.
            const empty = !plot._fullData?.some(trace => trace.visible !== false) &&
                !layout?.annotations?.length && !layout?.shapes?.length && !layout?.images?.length;
            if (empty || graph.hasAttribute("data-dash-is-loading")) mountIndicator(graph);
            graph.toggleAttribute("data-lighthouse-empty", empty);
        }

        plot.on("plotly_afterplot", update);
        update();
    }

    document.querySelectorAll(".dash-graph > .js-plotly-plot").forEach(bindPlot);
    // Plotly inserts its container into the graph div on first render. Inspect the mutation
    // target so subsequent updates never need a document-wide search for plots.
    new MutationObserver(records => {
        for (const {type, target} of records) {
            if (!(target instanceof HTMLElement)) continue;
            if (type === "childList" && target.classList.contains("js-plotly-plot")) {
                bindPlot(target);
            } else if (
                type === "attributes" && target.matches('.dash-graph[data-dash-is-loading="true"]')
            ) {
                mountIndicator(target);
            }
        }
    }).observe(document.documentElement, {
        subtree: true,
        childList: true,
        attributes: true,
        attributeFilter: ["data-dash-is-loading"],
    });
})();
