(function () {
    "use strict";

    function formatObjective(value) {
        const [digits, exponentText] = value.toExponential(5).split("e");
        const exponent = Number(exponentText);
        if (exponent >= -4 && exponent < 6) {
            return String(Number(value.toFixed(5 - exponent)));
        }
        const sign = exponent < 0 ? "-" : "+";
        return `${Number(digits)}e${sign}${String(Math.abs(exponent)).padStart(2, "0")}`;
    }

    function highlight(base, mode, value) {
        const dash = window.dash_clientside;
        if (!base) return dash.no_update;
        const [trigger] = dash.callback_context.triggered;
        if (mode !== "top" && dash.callback_context.triggered.length === 1 &&
            trigger.prop_id === "run_overview-top_percent-input.value") {
            return dash.no_update;
        }
        const order = base.layout.meta.elite_order;
        if (!order.length) return base;

        const [trials, pareto, histogram, eliteTrace] = base.data;
        if (mode === "pareto") return base;
        const frontier = {...pareto, visible: false};
        if (mode !== "top") return {...base, data: [trials, frontier, histogram, eliteTrace]};

        const percent = Math.min(100, Math.max(0.1, value || 5));
        const count = Math.ceil(order.length * percent / 100);
        const indices = order.slice(0, count);
        const elite = {
            ...eliteTrace,
            name: `Top ${percent}%`,
            visible: true,
            x: indices.map(index => trials.x[index]),
            y: indices.map(index => trials.y[index]),
            customdata: indices.map(index => trials.customdata[index]),
        };
        const best = elite.y[0];
        const threshold = elite.y[elite.y.length - 1];
        const bestLine = {...base.layout.shapes[1], x0: 0};
        const [bestLabel] = base.layout.annotations;
        const shapes = [bestLine];
        const annotations = [bestLabel];
        if (threshold !== best) {
            shapes.push({...bestLine, y0: threshold, y1: threshold});
            const thresholdIsLower = threshold < best;
            annotations[0] = {
                ...bestLabel,
                yanchor: thresholdIsLower ? "bottom" : "top",
                yshift: thresholdIsLower ? 6 : -6,
            };
            annotations.push(
                {
                    ...bestLabel,
                    text: formatObjective(threshold),
                    y: threshold,
                    yanchor: thresholdIsLower ? "top" : "bottom",
                    yshift: thresholdIsLower ? -6 : 6,
                },
                {
                    text: `Δ ${formatObjective(Math.abs(best - threshold))}`,
                    x: 1,
                    xref: "paper",
                    xanchor: "right",
                    y: (best + threshold) / 2,
                    yref: "y",
                    yanchor: "middle",
                    showarrow: false,
                    font: bestLabel.font,
                    bgcolor: bestLabel.bgcolor,
                    borderpad: bestLabel.borderpad,
                },
            );
        }
        return {
            ...base,
            data: [trials, frontier, histogram, elite],
            layout: {...base.layout, shapes, annotations},
        };
    }

    window.dash_clientside = window.dash_clientside || {};
    window.dash_clientside.runOverview = {highlight};
})();
