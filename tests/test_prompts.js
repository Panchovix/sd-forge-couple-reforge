// Run with node --test tests/test_prompts.js
const assert = require("node:assert/strict");
const test = require("node:test");
global.window = {};
global.onUiLoaded = () => {};
global.updateInput = () => {};
require("../javascript/couple.js");
const {ForgeCouple} = window;

test("Gradio radio labels and checked inputs", () => {
    const checked = {closest: () => ({textContent: " First Line "})};
    assert.equal(ForgeCouple.globalEffect({querySelector: () => checked}), "First Line");
    assert.equal(ForgeCouple.globalEffect(null), "None");
});

test("Advanced and Mask edits preserve the global line and internal blanks", () => {
    for (const [bg, text, expected] of [
        ["First Line", "sky|left||right||", "sky|cat||right"],
        ["Last Line", "left||right|sky| ", "cat||right|sky"],
        ["None", "left||right|", "cat||right"],
    ]) {
        const field = {value: text};
        ForgeCouple.editRegions(field, "|", bg, (lines) => {
            assert.deepEqual(lines, ["left", "", "right"]);
            lines.splice(0, 1, "cat");
        });
        assert.equal(field.value, expected);
    }
});

test("shift-delete cannot delete a Last Line background if the table has an extra row", () => {
    const field = {value: "cat\nsky\n"};
    ForgeCouple.editRegions(field, "\n", "Last Line", (lines) => lines.splice(1, 1));
    assert.equal(field.value, "cat\nsky");
});
