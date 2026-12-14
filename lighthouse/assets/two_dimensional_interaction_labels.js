(function () {
    "use strict";

    const boundPlots = new WeakSet();
    const rowOffset = 22;
    const labelGap = 4;
    const leaderClearance = 8;

    function arrangeLabels(plot) {
        const labels = Array.from(plot.querySelectorAll(".xaxislayer-above .xtick > text"));
        labels.forEach((label) => label.removeAttribute("textLength"));
        // Vertical offsets leave these horizontal bounds valid across redraws.
        const widths = labels.map((label) => label.getBoundingClientRect());
        const bounds = widths.slice()
            .sort((first, second) => first.left - second.left);
        if (!bounds.length || !bounds[0].width) return;

        let right = -Infinity;
        const stagger = bounds.some((label) => {
            const overlaps = label.left < right + labelGap;
            right = Math.max(right, label.right);
            return overlaps;
        });

        const axis = plot._fullLayout.xaxis;
        const columnWidth = axis._length / Math.abs(axis.range[1] - axis.range[0]);
        const rowWidth = Math.max(1, 2 * columnWidth - labelGap);

        labels.forEach((label, index) => {
            const offset = stagger ? leaderClearance + (index % 2 === 0 ? rowOffset : 0) : 0;
            label.style.translate = offset ? `0 -${offset}px` : "";
            if (stagger && widths[index].width > rowWidth) {
                label.setAttribute("textLength", rowWidth);
                label.setAttribute("lengthAdjust", "spacingAndGlyphs");
            }

            let leader = label.parentNode.querySelector(".interaction-label-leader");
            if (!stagger) {
                if (leader) leader.remove();
                return;
            }

            if (!leader) {
                leader = document.createElementNS("http://www.w3.org/2000/svg", "line");
                leader.setAttribute("class", "interaction-label-leader");
                leader.setAttribute("stroke", "#cbd5e1");
                leader.setAttribute("pointer-events", "none");
                label.after(leader);
            }
            const x = Number(label.getAttribute("x"));
            const box = label.getBBox();
            leader.setAttribute("x1", x);
            leader.setAttribute("x2", x);
            leader.setAttribute("y1", box.y + box.height + 2 - offset);
            leader.setAttribute("y2", plot._fullLayout._size.t - 2);
            leader.setAttribute("transform", label.getAttribute("transform"));
        });
    }

    function bindPlots() {
        const plots = document.querySelectorAll(
            "#two-dimensional-interaction-importance .js-plotly-plot, " +
            "#cost-two-dimensional-interaction-importance .js-plotly-plot"
        );
        for (const plot of plots) {
            if (!plot.on || boundPlots.has(plot)) continue;
            boundPlots.add(plot);
            plot.on("plotly_afterplot", () => arrangeLabels(plot));
            arrangeLabels(plot);
        }
    }

    bindPlots();
    new MutationObserver(bindPlots).observe(document.documentElement, {childList: true, subtree: true});
})();
