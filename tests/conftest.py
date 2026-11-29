import pytest

from hmi_testbench.data_gen import reference_templates
from hmi_testbench.spec import LAYOUT
from hmi_testbench.visual import SymbolMatcher, TextReader, VisualAnalyzer


@pytest.fixture(scope="session")
def matcher() -> SymbolMatcher:
    return SymbolMatcher(reference_templates(LAYOUT.symbol_size))


@pytest.fixture(scope="session")
def reader() -> TextReader:
    return TextReader()


@pytest.fixture(scope="session")
def visual_analyzer(matcher, reader) -> VisualAnalyzer:
    return VisualAnalyzer(matcher, reader)
