(function () {
    const triggerId = "importances-pair-trigger";
    const panelId = "importances-pair-panel";
    const gutter = 12;

    function placePanel(panel, trigger) {
        const anchor = trigger.getBoundingClientRect();
        const rightLimit = document.documentElement.clientWidth - panel.offsetWidth - gutter;
        const left = Math.min(anchor.left, rightLimit);
        const below = anchor.bottom + 5;
        const above = anchor.top - panel.offsetHeight - 5;
        const top = below + panel.offsetHeight <= window.innerHeight || above < gutter
            ? below
            : above;
        panel.style.left = Math.max(gutter, left) + "px";
        panel.style.top = top + "px";
    }

    function repositionOpenPanel(event) {
        const panel = document.getElementById(panelId);
        if (!panel?.matches(":popover-open") || panel.contains(event.target instanceof Node ? event.target : null)) {
            return;
        }
        placePanel(panel, document.getElementById(triggerId));
    }

    document.addEventListener("click", function (event) {
        const trigger = event.target.closest("#" + triggerId);
        if (!trigger || trigger.hasAttribute("popovertarget")) {
            return;
        }

        const panel = document.getElementById(panelId);
        const search = document.getElementById("importances-pair-search");
        const options = panel.querySelector(".importances-pair-options");
        const empty = panel.querySelector(".importances-pair-empty");

        function filterOptions() {
            const terms = search.value.toLowerCase().trim().split(/\s+/);
            let hasMatch = false;
            for (const option of options.children) {
                const label = option.textContent.toLowerCase();
                option.hidden = !terms.every(term => label.includes(term));
                hasMatch ||= !option.hidden;
            }
            empty.hidden = hasMatch;
            placePanel(panel, trigger);
        }

        const observer = new MutationObserver(filterOptions);
        search.addEventListener("input", filterOptions);
        panel.addEventListener("toggle", function (toggle) {
            if (toggle.newState === "open") {
                filterOptions();
                observer.observe(options, {childList: true, subtree: true, characterData: true});
                search.focus();
            } else {
                observer.disconnect();
            }
        });

        panel.setAttribute("popover", "auto");
        trigger.setAttribute("popovertarget", panelId);
    }, true);

    window.addEventListener("resize", repositionOpenPanel);
    window.addEventListener("scroll", repositionOpenPanel, true);
}());
