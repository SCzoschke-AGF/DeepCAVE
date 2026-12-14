(function () {
    "use strict";

    const tooltip = document.createElement("div");
    tooltip.className = "position-fixed pe-none bg-dark text-white rounded px-2 py-1 small";
    tooltip.style.zIndex = "1100";
    tooltip.hidden = true;

    document.addEventListener("pointermove", (event) => {
        tooltip.hidden = true;
        const plotArea = event.target.closest(".nsewdrag");
        const plot = plotArea?.closest(".one-dimensional-trials-card .js-plotly-plot");
        const bandCount = plot?.layout?.meta?.variance_band_count;
        if (!bandCount || event.buttons) return;

        const {xaxis, yaxis} = plot._fullLayout;
        const bounds = plotArea.getBoundingClientRect();
        const x = event.clientX - bounds.left;
        const y = yaxis.p2d(event.clientY - bounds.top);
        const boundaries = plot.data.slice(bandCount);
        const positions = boundaries[0].x.map((value) => xaxis.d2p(value));
        let right = positions.findIndex((position) => position >= x);
        let left = Math.max(0, right - 1);
        if (right < 0) left = right = positions.length - 1;
        if (Math.abs(positions[right] - x) <= 1) left = right;
        if (Math.abs(positions[left] - x) <= 1) right = left;
        if (left === right && Math.abs(positions[left] - x) > 1) return;

        // Interpolate the same straight boundaries that Plotly draws, including on log axes.
        const weight = left === right ? 0 : (x - positions[left]) / (positions[right] - positions[left]);
        let lower = 0;
        for (const [index, boundary] of boundaries.entries()) {
            const start = boundary.y[left];
            const end = boundary.y[right];
            if (start == null || end == null) return;
            const upper = start + weight * (end - start);
            if (upper > lower && y >= lower && y <= upper) {
                tooltip.textContent = `${plot.data[index].name}: ${((upper - lower) * 100).toFixed(1)}%`;
                if (!tooltip.isConnected) document.body.appendChild(tooltip);
                tooltip.hidden = false;
                tooltip.style.left = `${Math.min(event.clientX + 12, window.innerWidth - tooltip.offsetWidth)}px`;
                tooltip.style.top = `${Math.min(event.clientY + 12, window.innerHeight - tooltip.offsetHeight)}px`;
                return;
            }
            lower = upper;
        }
    });

    document.documentElement.addEventListener("pointerleave", () => { tooltip.hidden = true; });
    document.addEventListener("scroll", () => { tooltip.hidden = true; }, true);
})();
