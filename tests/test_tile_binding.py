"""Tile controls bind once regardless of the order of UI sections."""
import importlib
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import gradio as gr


class TileControls(unittest.TestCase):
    def test_section_orders_and_reload(self):
        callbacks = NS(on_before_ui=Mock(), on_after_component=Mock())
        with patch.dict(sys.modules, {'modules': NS(script_callbacks=callbacks), 'modules.script_callbacks': callbacks}):
            tile = importlib.import_module("lib_couple.ui_tile")
        callbacks.on_before_ui.assert_called_once_with(tile.reset)
        for scripts_first in (True, False, True):
            tile.reset()
            with gr.Blocks(analytics_enabled=False) as demo:
                if scripts_first:
                    tile.tile_ui()
                controls = [gr.Slider(), gr.Slider(), gr.HTML()]
                for key, c in zip(tile._DIMENSIONS, controls):
                    tile.setup_components(c, elem_id=key)
                if not scripts_first:
                    tile.tile_ui()
                tile.setup_components(controls[-1], elem_id=tile._DIMENSIONS[-1])
            bindings = [fn for fn in demo.fns.values() if getattr(fn.fn, "__name__", "") == "calculate"]
            self.assertEqual(len(bindings), 1)
            self.assertEqual(bindings[0].inputs[:3], controls)
            result = bindings[0].fn(512, 512, "640x640", 1.5, 32)
            self.assertEqual([x["value"] for x in result], [960, 960, 2, 2])
