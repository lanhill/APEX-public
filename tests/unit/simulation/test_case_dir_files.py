"""The case folder's files a deck template names (``deck.case_dir_files``)."""

from pathlib import Path

import pytest

from apex.simulation.deck import case_dir_files


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("INCLUDE\n '${case_dir}/grid/Grid.grdecl' /\n", ["grid/Grid.grdecl"]),
        # GEOS's file lists: the comma and the braces are no part of the names.
        ('tableFiles="{ ${case_dir}/pvdo.txt, ${case_dir}/pvtw.txt }"', ["pvdo.txt", "pvtw.txt"]),
        ('tableFiles="{${case_dir}/a.txt,${case_dir}/b.txt}"', ["a.txt", "b.txt"]),
        ("INCLUDE\n '${case_dir}/PERM(1).GRDECL' /\n", ["PERM(1).GRDECL"]),
        # The trade-off: a call's closing parenthesis stays (the copy warns of it).
        ("include(${case_dir}/x.inc)", ["x.inc)"]),
        ("INCLUDE\n '${case_dir}/include/' /\n", ["include"]),
        # OpenGeoSys's projects: the XML element's closing tag is no part of the name.
        (
            "<mesh>${case_dir}/injector.vtu</mesh><mesh>${case_dir}/sub/b.vtu</mesh>",
            ["injector.vtu", "sub/b.vtu"],
        ),
    ],
)
def test_the_named_files_end_at_quotes_spaces_and_list_punctuation(
    tmp_path: Path, text: str, expected: list[str]
) -> None:
    template = tmp_path / "deck.mako"
    template.write_text(text)
    assert case_dir_files(template) == expected


@pytest.mark.parametrize("path", ["grid_${level}.inc", "f(${i}).inc", "${name}.inc"])
def test_a_computed_path_needs_the_whole_folder(tmp_path: Path, path: str) -> None:
    template = tmp_path / "deck.mako"
    template.write_text(f"INCLUDE\n '${{case_dir}}/{path}' /\n")
    assert case_dir_files(template) is None


@pytest.mark.parametrize(
    "code",
    [
        "<% poro_full = scatter(poro, case_dir + '/actnum.npy', 0.0) %>\n",  # Norne's template
        "<% grid = np.load(f'{case_dir}/grid.npz') %>\n",
        "INCLUDE\n '${case_dir}' /\n",  # the folder itself
        "INCLUDE\n '${case_dir + \"/x.inc\"}' /\n",
        "<% grid = np.load(context['case_dir'] + '/g.npy') %>\n",
    ],
)
def test_a_template_using_case_dir_in_its_code_needs_the_whole_folder(
    tmp_path: Path, code: str
) -> None:
    """A file the template opens while it renders (case_dir in its code) is not one the
    ${case_dir}/<path> pattern can name: the whole folder (the Norne scorings' remote mode
    lacked actnum.npy on the hosts, 2026-11-29)."""
    template = tmp_path / "deck.mako"
    template.write_text("INCLUDE\n '${case_dir}/grid.inc' /\n" + code)
    assert case_dir_files(template) is None


def test_case_dir_in_a_mako_comment_or_a_longer_name_changes_nothing(tmp_path: Path) -> None:
    """A Mako comment line and names that only contain case_dir are no use of it."""
    template = tmp_path / "deck.mako"
    template.write_text(
        "## files under case_dir: grid.inc\n"
        "  ## case_dir is set by the simulator\n"
        "INCLUDE\n '${case_dir}/grid.inc' /\n"
        "<% my_case_dir_note = 1 %>\n"
    )
    assert case_dir_files(template) == ["grid.inc"]
