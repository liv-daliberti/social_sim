from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper.manuscript_checks import (
    active_source,
    compact,
    without_comments,
    table_source,
    row_values,
)


PAPER_DIR = Path(__file__).resolve().parents[1]


def test_figure_five_a_is_modestly_larger_without_stacking() -> None:
    source = (PAPER_DIR / "experiment1_section.tex").read_text()
    assert r"\begin{subfigure}[c]{0.525\textwidth}" in source
    assert r"\end{subfigure}\hspace{0.01\textwidth}" in source
    assert r"\begin{subfigure}[c]{0.455\textwidth}" in source


def test_main_result_figures_keep_local_post_caption_clearance() -> None:
    experiment2 = (PAPER_DIR / "experiment2_section.tex").read_text()
    experiment3_figure = (PAPER_DIR / "main.tex").read_text()
    assert (
        "\\label{fig:coin-city-results}\n\\vspace{10pt}\n\\end{figure}" in experiment2
    )
    assert "\\begin{wrapfigure}{r}{0.35\\textwidth}\n\\vspace{0pt}" in experiment2
    assert (
        "\\label{fig:exp3-transfer-results}\n\\vspace{10pt}\n\\end{figure}"
        in experiment3_figure
    )


def test_coin_city_prompt_figure_follows_methods_experiment_one() -> None:
    source = (PAPER_DIR / "methods_section.tex").read_text()
    exp1 = source.index(r"\subsection{Experiment 1: Evidence-Selective Updating}")
    figure = source.index(r"\label{fig:coin-city-prompts}")
    exp2 = source.index(
        r"\subsection{Experiment 2: Context-Guided Relationship Selection}"
    )
    assert exp1 < figure < exp2


def test_canonical_manuscript_is_the_anonymous_iclr_submission() -> None:
    source = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")

    assert r"\usepackage{iclr2027_conference,times}" in source
    assert r"\author{Anonymous authors" in source
    assert r"\input{appendix}" in source
    assert r"\subsection*{AI use statement}" in (PAPER_DIR / "main.tex").read_text(
        encoding="utf-8"
    )
    assert r"\bibliography{references}" in source
    assert "@princeton.edu" not in source
    assert "ICLR/" not in source

    compatibility_alias = PAPER_DIR / "ICLR"
    assert compatibility_alias.is_symlink()
    assert compatibility_alias.resolve() == PAPER_DIR.resolve()


def test_submission_copy_is_final_form() -> None:
    main = without_comments((PAPER_DIR / "main.tex").read_text())
    title = re.search(r"\\title\{(.*?)\}", main, re.DOTALL)
    assert title and title.group(1) == "Can language models forecast inductively?"
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main, re.DOTALL)
    assert abstract
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", abstract.group(1))
    assert len(words) <= 180, f"abstract has {len(words)} words"
    # Heading wording can change; every experiment must retain a question,
    # a distinct number, and its stable cross-reference label.
    for number in range(1, 5):
        block = main[: main.index(r"\label{sec:exp" + str(number) + "}")]
        heading = re.findall(r"\\subsection\{([^{}]+)\}", block)[-1]
        assert f"Exp.~{number}:" in heading and "?" in heading
    assert "{exp1_protocol_four_panels.pdf}" in main
    active = active_source(PAPER_DIR / "main.tex")
    assert not re.search(
        r"\b(?:provisional results|results to come|still running|live campaign)\b",
        active,
        re.I,
    )
    assert not re.search(
        r"\bcausal (?:training|reward|arm|policy|supervision)\b", active, re.I
    )


def test_every_declared_latex_input_exists() -> None:
    include = re.compile(r"\\(?:input|include)\{([^}]+)\}")
    missing = []
    seen = set()
    pending = ["main.tex"]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        source = PAPER_DIR / name
        # Comments mention \input paths without declaring them.
        body = re.sub(r"(?<!\\\\)%.*", "", source.read_text(encoding="utf-8"))
        for relative in include.findall(body):
            target = PAPER_DIR / relative
            if not target.suffix:
                target = target.with_suffix(".tex")
            if not target.is_file():
                missing.append((name, relative))
            else:
                pending.append(str(target.relative_to(PAPER_DIR)))

    assert not missing, f"missing LaTeX inputs: {missing}"
    # The manuscript is a small, explicit set of hand-edited sources plus
    # generated tables. Name every hand-edited source so a stray new one fails.
    # The appendix inlines every table and the fresh-context appendix, so the
    # build reaches only the two hand-edited sources plus tables main.tex pulls in.
    assert seen == {"main.tex", "appendix.tex"} | {
        name for name in seen if name.startswith("tables/")
    }


def test_main_experiments_link_to_their_appendices() -> None:
    # The manuscript is consolidated into main.tex and spells the pointer
    # "App.~\ref{...}". Each experiment must reach its own appendix, either by
    # that appendix's own label or by one of its subsection labels.
    main = (PAPER_DIR / "main.tex").read_text()
    reachable = {
        "Exp. 1": ("app:exp1",),
        "Exp. 2": ("app:coin-city", "app:coin-city-results"),
        "Exp. 3": ("app:exp3", "app:exp3-components"),
        # app:exp4 and app:exp3b-protocol label the same appendix section.
        "Exp. 4": ("app:exp4", "app:exp3b-protocol"),
    }
    for experiment, labels in reachable.items():
        assert any(rf"App.~\ref{{{label}}}" in main for label in labels), experiment


def test_complete_coin_city_roster_is_reported() -> None:
    appendix = active_source(PAPER_DIR / "appendix.tex")
    source = compact(appendix)
    assert "eight training seeds per reward arm" in source
    assert "seeds 42--49" in source
    assert "round 300 and five stochastic forecasts" in source
    assert (
        "precision extension" in source
        and "before the added endpoints were available" in source
    )
    table = table_source(appendix, "tab:exp3-transfer-summary")
    assert "Qwen3-8B" in table and "Qwen3-4B" in table
    for cell in ("In distribution", "Domain shift", "Structure shift", "Joint shift"):
        assert len(row_values(table, cell)) == 6
    assert "all four hierarchical intervals include zero" in source
    assert "wild-cluster test" in source


def test_polymarket_reporting_hierarchy_uses_main_scale_figure() -> None:
    main = without_comments((PAPER_DIR / "main.tex").read_text())
    appendix = active_source(PAPER_DIR / "appendix.tex")
    assert "{exp4_qwen_scale_results.pdf}" in main
    assert "exp4-endpoint-results" not in main
    scale = table_source(appendix, "tab:exp4-qwen-scale-results")
    for checkpoint in (
        "Qwen3-1.7B",
        "Qwen3-4B-Instruct-2507",
        "Qwen3-8B",
        "Qwen3-14B",
        "Qwen3-32B",
    ):
        assert checkpoint in scale
    endpoint = table_source(appendix, "tab:exp4-endpoint-results")
    assert all(model in endpoint for model in ("Qwen3-4B", "Qwen3-8B", "Llama-3.1-8B"))
    text = compact(appendix)
    assert "separate 318-market holdout" in text
    assert "original 1,024-market test sets" in text
    assert "Llama-3.1-8B provides an architecture comparison" in text
    assert "before computing Brier loss" in text
    assert "higher error than the market" in text
    assert "does not establish whether training on price-free prompts" in text


def test_iclr_2027_disclosures_remain_complete_and_anonymous() -> None:
    source = compact((PAPER_DIR / "main.tex").read_text())
    for disclosure in (
        r"\subsection*{AI use statement}",
        "produced the forecasts and experimental responses",
        "assisted with software and manuscript preparation",
        "verified numerical claims",
        "checked citations against original sources",
        "take responsibility",
        "redacted for double-blind review",
        "eight-seed Qwen transfer comparison",
        "family-disjoint historical markets",
    ):
        assert disclosure in source, disclosure
    assert r"\author{Anonymous authors" in source
    assert "@princeton.edu" not in source


def test_submission_archive_is_derived_from_compiled_inputs(
    tmp_path: Path, compiled_paper: Path
) -> None:
    output = tmp_path / "submission.zip"
    build = subprocess.run(
        ["bash", "make_submission_zip.sh", str(output)],
        cwd=compiled_paper,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert build.returncode == 0, build.stdout[-8000:]
    manifest = set((compiled_paper / ".archive_manifest").read_text().splitlines())
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == manifest
        for member in manifest:
            assert archive.read(member) == (compiled_paper / member).read_bytes()
    assert {
        "main.tex",
        "main.bbl",
        "references.bib",
        "appendix.tex",
        "tables/exp3_coin_qwen3_8b_stochastic_data.tex",
    } <= manifest
    # Active table bodies may be inlined; removed generated tables must not be
    # required simply because an earlier manuscript included them.
    inputs = re.findall(
        r"^INPUT (.+)$", (compiled_paper / "main.fls").read_text(), re.M
    )
    for name in inputs:
        path = Path(name)
        if not path.is_absolute() and path.suffix in {".tex", ".sty", ".pdf", ".png"}:
            assert path.as_posix().removeprefix("./") in manifest
    assert not any("_archive" in Path(name).parts for name in manifest)
    assert not {"main.aux", "main.log", "main.fls", "main.pdf"} & manifest


@pytest.fixture(scope="session")
def compiled_paper(tmp_path_factory) -> Path:
    for executable in ("latexmk", "pdftotext"):
        assert shutil.which(
            executable
        ), f"{executable} is required for paper layout tests"
    destination = tmp_path_factory.mktemp("manuscript") / "paper"
    destination.mkdir()
    # Build a copy so review never rewrites checked-in PDFs, .bbl or manifests.
    for source in PAPER_DIR.iterdir():
        if source.is_file() and source.suffix in {
            ".tex",
            ".bib",
            ".bbl",
            ".sty",
            ".bst",
            ".sh",
        }:
            shutil.copy2(source, destination / source.name)
    for directory in ("figures", "tables", "icons"):
        shutil.copytree(
            PAPER_DIR / directory,
            destination / directory,
            ignore=shutil.ignore_patterns("__pycache__", "*.orig", "*.aux", "*.log"),
        )
    build = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        cwd=destination,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert build.returncode == 0, build.stdout[-8000:]
    return destination


@pytest.fixture(scope="session")
def iclr_pages(compiled_paper: Path) -> list[str]:
    extracted = subprocess.run(
        ["pdftotext", "-layout", "main.pdf", "-"],
        cwd=compiled_paper,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout
    return [" ".join(page.split()) for page in extracted.split("\f")]


def _unique_page(pages: list[str], phrase: str) -> int:
    normalize = lambda value: re.sub(r"\s+", "", value).casefold()
    matches = [
        index
        for index, page in enumerate(pages)
        if normalize(phrase) in normalize(page)
    ]
    assert (
        len(matches) == 1
    ), f"expected one page containing {phrase!r}, found {matches}"
    return matches[0]


def test_artifact_links_remain_visible_on_the_first_page(
    iclr_pages: list[str],
) -> None:
    frontmatter = (PAPER_DIR / "main.tex").read_text()
    assert "https://huggingface.co/datasets/anonymous-review/" in frontmatter
    assert "https://github.com/anonymous-review/" in frontmatter
    assert "Study dataset and artifacts" in iclr_pages[0]
    assert "Code repository" in iclr_pages[0]
    assert "Links anonymized for review" in iclr_pages[0]
    for required in (
        r"\micon{huggingface.png}",
        r"\micon{gh_logo.png}",
        "https://huggingface.co/datasets/anonymous-review/forecasting-study-data",
        "https://github.com/anonymous-review/forecasting-study-code",
    ):
        assert required in frontmatter
    assert all("Code repository" not in page for page in iclr_pages[1:])


def test_transfer_results_remain_visible_in_the_main_body(
    iclr_pages: list[str],
) -> None:
    figure = _unique_page(iclr_pages, "Figure 7:")
    assert figure < _unique_page(iclr_pages, "Discussion & Limitations")
    assert "Forecasting gains transfer" in iclr_pages[figure]
    assert "domain" in iclr_pages[figure] and "structure" in iclr_pages[figure]


def test_main_paper_fits_the_nine_page_limit(iclr_pages: list[str]) -> None:
    discussion_page = _unique_page(iclr_pages, "Discussion & Limitations")
    assert discussion_page <= 8, "the discussion must end by numbered page 9"
    references = [
        i for i, page in enumerate(iclr_pages) if re.search(r"\bR\s*EFERENCES\b", page)
    ]
    assert (
        len(references) == 1
    ), "the compiled manuscript must contain one References heading"
    references_page = references[0]
    assert references_page > discussion_page
    end_page = _unique_page(
        iclr_pages, "relationship learning isolated in our controlled experiments"
    )
    assert end_page <= 8, "the complete discussion must end by numbered page 9"
    assert not any("Exp. 4:" in page for page in iclr_pages[9:references_page])


def test_top_level_tex_group_delimiters_are_balanced() -> None:
    for path in sorted(PAPER_DIR.glob("*.tex")):
        source = path.read_text(encoding="utf-8")
        begin_count = source.count(r"\begingroup")
        end_count = source.count(r"\endgroup")
        assert (
            begin_count == end_count
        ), f"{path.name} has {begin_count} begingroup and {end_count} endgroup"
