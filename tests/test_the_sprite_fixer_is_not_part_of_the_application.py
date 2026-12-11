"""The sprite fixer is not part of the application.

It rewrote a generator as soon as it was imported, and the path it opened
is not where that generator lives, so importing it raised.
"""

import importlib.util


def test_the_sprite_fixer_is_not_importable():
    assert importlib.util.find_spec("fix_sprites") is None
