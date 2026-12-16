import pytest

from framefind.cli import build_parser


def test_parses_search():
    args = build_parser().parse_args(["search", "a red car", "-k", "3"])
    assert (args.query, args.top_k) == ("a red car", 3)


@pytest.mark.parametrize("argv", [[], ["index"], ["search", "x", "-k", "0"]])
def test_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)
