"""One order decides how beam works: the user, the package, the model family, a
safe default. What becomes of a word beam cannot follow depends on whose it is."""

import pytest

from mlx_beam.choice import Choice, Choices

USER, DEFAULT = Choice("user", "flag"), Choice("safe", "default")


def read(value):
    if value in ("impossible", 7):
        raise ValueError(f"this model cannot do {value!r}")
    return value


def make(user=None, package=None, family=None, named=None):
    choices = Choices(named)
    word = choices.take("way") if package is None else package
    made = choices.make(
        "way", DEFAULT, user=user, package=word, family=family, read=read
    )
    return made, choices


@pytest.mark.parametrize(
    "user, package, family, made",
    [
        (USER, "package", "family", USER),
        (None, "package", "family", Choice("package", "manifest")),
        (None, None, "family", Choice("family", "model family")),
        (None, None, None, DEFAULT),
        (USER, None, None, USER),
        (USER, "impossible", "family", USER),
    ],
)
def test_the_first_in_the_order_decides(user, package, family, made):
    chosen, choices = make(user, package, family)
    assert chosen == made and choices.missed == []


def test_what_the_user_sets_and_beam_cannot_do_is_an_error():
    with pytest.raises(ValueError, match="cannot do 'impossible'"):
        make(Choice("impossible", "flag"), "package", "family")


@pytest.mark.parametrize("word", ["impossible", 7])
@pytest.mark.parametrize(
    "family, made", [("family", Choice("family", "model family")), (None, DEFAULT)]
)
def test_what_the_package_names_and_beam_cannot_do_leaves_it_to_the_next(
    word, family, made
):
    chosen, choices = make(package=word, family=family)
    assert chosen == made
    assert choices.missed == [f"way: this model cannot do {word!r}"]


def test_a_choice_of_the_package_that_nobody_takes_is_unknown():
    named = {"way": "package", "later": 1, "another": "x", "not said": None}
    chosen, choices = make(named=named)
    assert chosen == Choice("package", "manifest")
    assert choices.unknown() == ["another", "later"] and choices.missed == []
    assert "way" in named


@pytest.mark.parametrize(
    "named, shown", [([], "of type list"), ("way", "'way'"), (0, "of type int")]
)
def test_choices_that_are_no_object_name_nothing(named, shown):
    chosen, choices = make(named=named)
    assert chosen == DEFAULT
    assert choices.missed == [f"choices is {shown}, no object"]
