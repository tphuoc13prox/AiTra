"""Split parser: Vietnamese sentence + receipt item names → SplitInstruction.

``parse_split`` is what the app calls. Until Gate 3 (17 Dec) decides, it is the keyword-rule
baseline; if the fine-tuned parser wins, this entry point switches to it.
"""

from aitra.parser.rules import ParseError, parse_split

__all__ = ["ParseError", "parse_split"]
