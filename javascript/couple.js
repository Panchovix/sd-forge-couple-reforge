class ForgeCouple {
    /** @type {Map<string, HTMLDivElement>} */
    static container = { t2i: undefined, i2i: undefined };
    /** @type {Map<string, HTMLTableElement>} */
    static mappingTable = { t2i: undefined, i2i: undefined };

    /** @type {Map<string, HTMLButtonElement>} The floating `<button>` for row controls */
    static rowButtons = { t2i: undefined, i2i: undefined };

    /** @type {Map<string, HTMLButtonElement>} */
    static previewResolution = { t2i: undefined, i2i: undefined };
    /** @type {Map<string, HTMLButtonElement>} */
    static previewButton = { t2i: undefined, i2i: undefined };

    /** @type {Map<string, Object>} The `ForgeCoupleDataframe` class */
    static dataframe = { t2i: undefined, i2i: undefined };
    /** @type {Map<string, Object>} The `ForgeCoupleBox` class */
    static bbox = { t2i: undefined, i2i: undefined };

    /** @type {Map<string, HTMLInputElement>} */
    static pasteField = { t2i: undefined, i2i: undefined };
    /** @type {Map<string, HTMLInputElement>} */
    static entryField = { t2i: undefined, i2i: undefined };

    /** @type {Map<string, Object>} The `ForgeCoupleMaskHandler` class */
    static maskHandler = { t2i: undefined, i2i: undefined };

    /**
     * After updating the mappings, trigger a preview
     * @param {string} mode "t2i" | "i2i"
     */
    static preview(mode) {
        let res = null;
        let w = -1;
        let h = -1;

        setTimeout(() => {
            if (!this.previewResolution[mode] || !this.previewButton[mode]) return;
            if (mode === "t2i") {
                w = parseInt(document.getElementById("txt2img_width")?.querySelector("input")?.value || -1);
                h = parseInt(document.getElementById("txt2img_height")?.querySelector("input")?.value || -1);
            } else {
                const i2i_col = document.getElementById("img2img_column_size");
                const i2i_size = i2i_col?.querySelector(":scope > .tab-wrapper [role='tablist'], :scope > .tab-nav, .tab-wrapper [role='tablist'], .tab-nav");
                const firstBtn = i2i_size?.children?.[0];

                if (!firstBtn || firstBtn.classList.contains("selected") || firstBtn.getAttribute("aria-selected") === "true") {
                    // Resize to
                    w = parseInt(document.getElementById("img2img_width")?.querySelector("input")?.value || -1);
                    h = parseInt(document.getElementById("img2img_height")?.querySelector("input")?.value || -1);
                } else {
                    // Resize by
                    res = document.getElementById("img2img_scale_resolution_preview")?.querySelector(".resolution")?.textContent;
                }
            }

            if (w > 100 && h > 100) res = `${w}x${h}`;

            if (!res) return;

            this.previewResolution[mode].value = res;
            updateInput(this.previewResolution[mode]);

            this.previewButton[mode].click();
        }, 100);
    }

    /**
     * Update the color of the rows based on the order and selection
     * @param {string} mode "t2i" | "i2i"
     */
    static updateColors(mode) {
        const [color, row] = this.dataframe[mode].updateColors();

        if (color) {
            this.bbox[mode].showBox(color, row);
            return row;
        } else {
            this.bbox[mode].hideBox();
            this.rowButtons[mode].style.display = "none";
            return null;
        }
    }

    /**
     * When using SendTo buttons, refresh the table
     * @param {string} mode "t2i" | "i2i"
     */
    static onPaste(mode) {
        const infotext = this.pasteField[mode].value;
        if (!infotext.trim()) return;

        try {
            this.dataframe[mode].onPaste(JSON.parse(infotext));
        } catch (err) {
            console.warn("Invalid Forge Couple mapping", err);
        }
        this.preview(mode);

        this.pasteField[mode].value = "";
        updateInput(this.pasteField[mode]);
    }

    /**
     * When clicking on a row, update the index
     * @param {string} mode "t2i" | "i2i"
     */
    static onSelect(mode) {
        const cell = this.updateColors(mode);

        if (cell) {
            const bounding = cell.querySelector("td").getBoundingClientRect();
            const bounding_container = this.container[mode].getBoundingClientRect();
            this.rowButtons[mode].style.top = `calc(${bounding.top - bounding_container.top}px - 1.5em)`;
            this.rowButtons[mode].style.display = "block";
        } else this.rowButtons[mode].style.display = "none";
    }

    /**
     * When editing the mapping, update the internal JSON
     * @param {string} mode "t2i" | "i2i"
     */
    static onEntry(mode) {
        const rows = this.mappingTable[mode].querySelectorAll("tr");

        const vals = Array.from(rows, (row) => {
            return Array.from(row.querySelectorAll("td"))
                .slice(0, -1)
                .map((cell) => {
                    const v = parseFloat(cell.textContent);
                    // NaN → 0 so JSON never contains null rows/cells
                    return Number.isFinite(v) ? v : 0.0;
                });
        });

        const json = JSON.stringify(vals);
        this.entryField[mode].value = json;
        updateInput(this.entryField[mode]);
    }

    /**
     * Link the buttons related to the mapping
     * @param {Element} ex
     * @param {string} mode "t2i" | "i2i"
     */
    static #registerButtons(ex, mode) {
        ex.querySelector(".fc_reset_btn").onclick = () => {
            this.dataframe[mode].reset();
        };
        ex.querySelector("#fc_up_btn").onclick = (e) => {
            this.dataframe[mode].newRowAbove(e.shiftKey);
        };
        ex.querySelector("#fc_dn_btn").onclick = (e) => {
            this.dataframe[mode].newRowBelow(e.shiftKey);
        };
        ex.querySelector("#fc_del_btn").onclick = (e) => {
            this.dataframe[mode].deleteRow(e.shiftKey);
        };
    }

    /** Hook some elements to automatically refresh the resolution */
    static #registerResolutionHandles() {
        for (const [tab, mode] of [
            ["txt2img", "t2i"],
            ["img2img", "i2i"],
        ]) {
            const btns = document.getElementById(`${tab}_dimensions_row`)?.querySelectorAll("button");
            if (btns != null)
                btns.forEach((btn) => {
                    if (!btn.dataset.fcResBound) {
                        btn.dataset.fcResBound = "1";
                        btn.addEventListener("click", () => {
                            this.preview(mode);
                        });
                    }
                });
        }

        const i2i_col = document.getElementById("img2img_column_size");
        const i2i_size_btns = i2i_col?.querySelector(":scope > .tab-wrapper [role='tablist'], :scope > .tab-nav, .tab-wrapper [role='tablist'], .tab-nav");
        if (i2i_size_btns && !i2i_size_btns.dataset.fcResBound) {
            i2i_size_btns.dataset.fcResBound = "1";
            i2i_size_btns.addEventListener("click", () => {
                this.preview("i2i");
            });
        }

        const tabsRoot = document.getElementById("tabs");
        const tabs = tabsRoot?.querySelector(":scope > .tab-wrapper [role='tablist'], :scope > .tab-nav, .tab-wrapper [role='tablist'], .tab-nav");
        if (tabs && !tabs.dataset.fcResBound) {
            tabs.dataset.fcResBound = "1";
            tabs.addEventListener("click", () => {
                const isSel = (el) => !!el && (el.classList.contains("selected") || el.getAttribute("aria-selected") === "true");
                if (isSel(tabs.children[0])) this.preview("t2i");
                if (isSel(tabs.children[1])) this.preview("i2i");
            });
        }
    }

    /**
     * Remove Gradio Image Junks...
     * @param {string} mode "t2i" | "i2i"
     */
    static hideButtons(mode) {
        this.maskHandler[mode].hideButtons();
    }

    /**
     * After editing masks, refresh the preview rows
     * @param {string} mode "t2i" | "i2i"
     */
    static populateMasks(mode) {
        this.maskHandler[mode].generatePreview();
    }

    /**
     * After changing Global Effect, re-sync the prompts
     * @param {string} mode "t2i" | "i2i"
     */
    static onBackgroundChange(mode) {
        this.maskHandler[mode]?.syncPrompts();
        this.dataframe[mode]?.syncPrompts();
    }

    static globalEffect(field) {
        const checked = field?.querySelector("input:checked");
        const label = checked?.closest("label") || field?.querySelector("label.selected");
        return label?.textContent.trim() || checked?.value || "None";
    }

    static regionLines(text, separator, background) {
        const lines = text.split(separator).map((line) => line.trim());
        while (lines.length && !lines.at(-1)) lines.pop();
        const first = background === "First Line" ? [lines.shift() ?? ""] : [];
        const last = background === "Last Line" ? [lines.pop() ?? ""] : [];
        return {lines, join: () => [...first, ...lines, ...last].join(separator)};
    }

    static editRegions(field, separator, background, edit) {
        const {lines, join} = this.regionLines(field.value, separator, background);
        edit(lines);
        field.value = join();
        updateInput(field);
    }

    static setupMode(mode) {
        if (this.container[mode]) return;
        const ex = document.getElementById(`forge_couple_${mode}`);
        if (!ex) return;
        const mapping_btns = ex.querySelector(".fc_mapping_btns");
        const resetBtn = ex.querySelector(".fc_reset_btn");
        const mappingEl = ex.querySelector(".fc_mapping");
        const separator = ex.querySelector(".fc_separator")?.querySelector("input");
        const promptField = document
            .getElementById(`${mode === "t2i" ? "txt" : "img"}2img_prompt`)
            ?.querySelector("textarea");
        const preview_img = ex.querySelector("img");
        const rowButtons = ex.querySelector(".fc_row_btns");
        const upBtn = ex.querySelector("#fc_up_btn");
        const dnBtn = ex.querySelector("#fc_dn_btn");
        const delBtn = ex.querySelector("#fc_del_btn");
        const previewRes = ex.querySelector(".fc_preview_res")?.querySelector("input");
        const previewBtn = ex.querySelector(".fc_preview");
        const bg_btns = ex.querySelector(".fc_bg_btns");
        const bgBtnList = bg_btns?.querySelectorAll("button");
        const pasteField = ex.querySelector(".fc_paste_field")?.querySelector("textarea");
        const entryField = ex.querySelector(".fc_entry_field")?.querySelector("textarea");
        const mskWeights = ex.querySelector(".fc_msk_weights")?.querySelector("textarea");
        const mskOp = ex.querySelector(".fc_msk_op")?.querySelector("textarea");
        const mskOpBtn = ex.querySelector(".fc_msk_op_btn");
        const mskIoBtns = ex.querySelector(".fc_msk_io")?.querySelectorAll("button");
        const mskGroup = ex.querySelector(".fc_msk");
        const mskGal = ex.querySelector(".fc_msk_gal");
        const mskLayers = ex.querySelector(".fc_masks");
        const mskGlobal = ex.querySelector(".fc_global_effect");

        if (
            !mapping_btns || !resetBtn || !mappingEl || !separator || !promptField ||
            !preview_img || !rowButtons || !upBtn || !dnBtn || !delBtn ||
            !previewRes || !previewBtn || !bg_btns || !bgBtnList || bgBtnList.length < 1 ||
            !pasteField || !entryField || !mskWeights || !mskOp || !mskOpBtn ||
            !mskIoBtns || mskIoBtns.length < 2 || !mskGroup || !mskGal || !mskLayers || !mskGlobal
        ) {
            return;
        }

        mappingEl.appendChild(mapping_btns);

        this.dataframe[mode] = new ForgeCoupleDataframe(mappingEl, mode, separator, mskGlobal);

        this.mappingTable[mode] = mappingEl.querySelector("tbody");

        this.rowButtons[mode] = rowButtons;
        this.rowButtons[mode].style.display = "none";

        this.rowButtons[mode].querySelectorAll("button").forEach((btn) => {
            btn.setAttribute("style", "margin: auto !important");
        });

        mappingEl.appendChild(this.rowButtons[mode]);

        this.previewResolution[mode] = previewRes;
        this.previewButton[mode] = previewBtn;

        preview_img.ondragstart = (e) => {
            e.preventDefault();
            return false;
        };
        preview_img.parentElement.style.overflow = "visible";

        this.bbox[mode] = new ForgeCoupleBox(preview_img, mode);

        preview_img.parentElement.appendChild(bg_btns);

        ForgeCoupleImageLoader.setup(preview_img, bgBtnList);

        this.pasteField[mode] = pasteField;
        this.entryField[mode] = entryField;

        this.maskHandler[mode] = new ForgeCoupleMaskHandler(
            mskGroup,
            mskGal,
            mskLayers,
            separator,
            mskGlobal,
            promptField,
            mskWeights,
            mskOp,
            mskOpBtn,
            mskIoBtns[1],
        );

        this.#registerButtons(ex, mode);
        ForgeCoupleObserver.observe(mode, promptField, () => {
            this.dataframe[mode].syncPrompts();
            this.maskHandler[mode].syncPrompts();
        });
        this.container[mode] = mappingEl;
    }

    static setup() {
        for (const mode of ["t2i", "i2i"]) {
            this.setupMode(mode);
        }

        this.#registerResolutionHandles();
    }
}

onUiLoaded(() => {
    ForgeCouple.setup();
    if (typeof onElementMounted === "function") {
        onElementMounted("#forge_couple_t2i .fc_mapping", () => ForgeCouple.setup());
        onElementMounted("#forge_couple_i2i .fc_mapping", () => ForgeCouple.setup());
        onElementMounted("#img2img_column_size", () => ForgeCouple.setup());
    } else if (typeof onUiUpdate === "function") {
        onUiUpdate(() => {
            if (!ForgeCouple.container.t2i || !ForgeCouple.container.i2i) ForgeCouple.setup();
        });
    }
    if (typeof onUiTabChange === "function") {
        onUiTabChange(() => {
            if (!ForgeCouple.container.t2i || !ForgeCouple.container.i2i) ForgeCouple.setup();
        });
    }
});
window.ForgeCouple = ForgeCouple;
