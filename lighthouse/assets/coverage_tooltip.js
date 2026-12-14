document.addEventListener("mouseover", (event) => {
    const annotation = event.target.closest(".annotation-text-g");
    const overview = annotation?.closest(".coverage-overview-plot");
    if (!overview || !annotation.querySelector(
        '[data-unformatted^="<b>Coverage curve</b>"], [data-unformatted^="<b>DD</b>"]'
    )) {
        return;
    }

    const tooltip = annotation.closest(".js-plotly-plot").querySelector(".hoverlayer .hovertext");
    if (!tooltip) {
        return;
    }

    const bounds = overview.getBoundingClientRect();
    const hint = tooltip.getBoundingClientRect();
    overview.style.setProperty("--coverage-tooltip-left", `${hint.left - bounds.left}px`);
    overview.style.setProperty("--coverage-tooltip-bottom", `${hint.bottom - bounds.top}px`);
});
