(function () {
    "use strict";

    const boundPlots = new WeakSet();

    function bindPlots() {
        const plots = document.querySelectorAll(".one-dimensional-trials-card .js-plotly-plot");
        for (const plot of plots) {
            if (!plot.on || boundPlots.has(plot)) continue;
            boundPlots.add(plot);
            plot.on("plotly_clickannotation", ({annotation}) => {
                if (annotation.name !== "elite-range") return;

                const trace = plot.data[0];
                const {elite_mask: eliteMask, trial_opacity: trialOpacity} = trace.meta;
                const opacity = Array.isArray(trace.marker.opacity)
                    ? trialOpacity
                    : eliteMask.map((elite) => elite ? trialOpacity : trialOpacity * 0.1);
                window.Plotly.restyle(plot, {"marker.opacity": [opacity]}, [0]);
            });
        }
    }

    bindPlots();
    new MutationObserver(bindPlots).observe(document.documentElement, {childList: true, subtree: true});
})();
