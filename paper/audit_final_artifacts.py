"""Audit every numbered object in the supplied final PDF without changing it.

An audit can finish successfully while recording unresolved reproduction gaps.
Use --require-ready to make those gaps a failing release gate.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from decimal import Decimal, ROUND_HALF_EVEN
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.manuscript_checks import active_source, table_source


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(text):
    for old, new in [("−", "-"), ("–", "--"), ("~", " "), ("ﬀ", "ff"), ("ﬁ", "fi")]:
        text = text.replace(old, new)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)
    text = " ".join(re.sub(r"[{}$\\]", "", text).split())
    return re.sub(r"\s*=\s*", "=", text)


def numbers(text):
    return [
        float(n.replace(",", ""))
        for n in re.findall(
            r"[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+)", clean(text)
        )
    ]


def compare_table_rows(table, page, number):
    """Compare all numeric result cells; preserve signs, counts and rounding."""
    rows = []
    table = table[table.index(r"\midrule") :]
    for line in table.splitlines():
        if "&" not in line:
            continue
        parts = line.split("&")
        labels = 2 if number in (6, 17) else 1
        name = clean(" ".join(parts[:labels]))
        expected = numbers(" ".join(parts[labels:]))
        if not expected:
            continue
        candidates = [
            clean(value)
            for value in page.splitlines()
            if clean(value).startswith(name + " ")
        ]
        matches = [
            line for line in candidates if numbers(line[len(name) :]) == expected
        ]
        exponent_layout = False
        if (
            not matches
            and number == 13
            and expected[0] == 0
            and name == "Outputs 19--21"
        ):
            # Poppler moves this row's two superscript -6 values to the preceding
            # line. Check that exponent line explicitly, then check every mantissa.
            has_exponents = any(
                numbers(line) == [-6.0, -6.0] for line in page.splitlines()
            )
            without_exponents = [value for value in expected if value != -6.0]
            matches = [
                line
                for line in candidates
                if has_exponents and numbers(line[len(name) :]) == without_exponents
            ]
            exponent_layout = bool(matches)
        known_correction = False
        rounding_correction = False
        if not matches and number == 22 and name == "Qwen3-14B":
            printed = list(expected)
            printed[1] = -1.96
            matches = [
                line for line in candidates if numbers(line[len(name) :]) == printed
            ]
            known_correction = bool(matches)
        if not matches and number == 21 and name == "Qwen3-32B":
            printed = list(expected)
            printed[-1] = 0.1151
            matches = [
                line for line in candidates if numbers(line[len(name) :]) == printed
            ]
            rounding_correction = bool(matches)
        rows.append(
            dict(
                row=name,
                expected=expected,
                observed=numbers(matches[0][len(name) :]) if matches else None,
                status=(
                    "known_ci_correction"
                    if known_correction
                    else (
                        "known_rounding_correction"
                        if rounding_correction
                        else "matches" if len(matches) == 1 else "unresolved_row"
                    )
                ),
                superscript_layout_checked=exponent_layout,
            )
        )
    return rows


def numeric_authority_checks(data_root):
    """Additional independent checks for results omitted from prior tests."""
    checks = []
    source = active_source(ROOT / "paper/appendix.tex")

    def values(label, row):
        table = table_source(source, "tab:" + label)
        lines = [
            line for line in table.splitlines() if line.strip().startswith(row + " &")
        ]
        if len(lines) != 1:
            raise ValueError(f"ambiguous source table row: {label}/{row}")
        return numbers(" ".join(lines[0].split("&")[1:]))

    def require(observed, expected, label):
        if observed != expected:
            raise ValueError(
                f"Numerical source mismatch: {label}: {observed} != {expected}"
            )
        checks.append(label)

    coin = (
        data_root
        / "exp2_simulated_worlds/biased_news/data/coin_probe/coin_probe_2026-06-30.jsonl"
    )
    calls = [json.loads(line) for line in coin.read_text().splitlines()]
    calls = [r for r in calls if not r.get("_meta")]
    for key, label in [
        ("gpt-5.4", "GPT-5.4"),
        ("claude-opus-4-8", "Claude Opus~4.8"),
        ("DeepSeek-V4-Pro", "DeepSeek V4-Pro"),
    ]:
        sample = [r["p_heads"] for r in calls if r["model"] == key]
        expected = [
            float(
                Decimal(str(statistics.mean(sample))).quantize(
                    Decimal("0.001"), rounding=ROUND_HALF_EVEN
                )
            ),
            round(statistics.median(sample), 3),
            round(min(sample), 2),
            round(max(sample), 2),
        ]
        require(values("carnival-coin-probe", label), expected, "Table 2 / " + key)
    ladder = json.loads(
        (
            data_root
            / "exp1_prospective/context_reversal/results/ladder_dev_v1/ladder_calibration.json"
        ).read_text()
    )
    labels = [
        "Direct statement",
        "One step, via permits",
        "Two steps, via managers",
        "Two steps + distractors",
    ]
    table = table_source(source, "tab:exp1-ladder")
    actual_rows = [
        line
        for line in table.splitlines()
        if "&" in line
        and any(line.strip().startswith(label + " &") for label in labels)
    ]
    # Bind to row order as well as the source's registered rung order.
    if len(actual_rows) != 4:
        actual_rows = [
            line
            for line in table[table.index(r"\midrule") :].splitlines()
            if "&" in line
        ]
    for cell, line in zip(ladder["rungs"], actual_rows, strict=True):
        expected = [
            cell["triples_won"],
            cell["triples"],
            cell["sign_correct"],
            cell["items"],
            cell["exact_correct"],
            cell["items"],
            round(cell["posterior_error_mean_pp"], 3),
        ]
        require(
            numbers(" ".join(line.split("&")[1:])),
            expected,
            "Table 7 / " + cell["rung"],
        )
    poly = data_root / "exp3_training_transfer/polymarket/reports"
    for model, label, job in [
        ("1_7b", "Qwen3-1.7B", "31509808"),
        ("14b", "Qwen3-14B", "31509810"),
        ("32b", "Qwen3-32B", "31509811"),
    ]:
        reports = [
            json.loads(
                (
                    poly
                    / f"exp4_price_ablation_qwen3_{model}_test1024_greedy_{c}_j{job}.summary.json"
                ).read_text()
            )
            for c in ("no_price", "with_price")
        ]
        if any(d["n"] != 1024 or d["decoder"] != "greedy" for d in reports):
            raise ValueError("Wrong price-ablation cohort or decoder")
        for condition, report in zip(("no_price", "with_price"), reports, strict=True):
            raw = (
                poly
                / f"exp4_price_ablation_qwen3_{model}_test1024_greedy_{condition}_j{job}.jsonl"
            )
            records = [json.loads(line) for line in raw.read_text().splitlines()]
            if len(records) != 1024 or len({r["task_id"] for r in records}) != 1024:
                raise ValueError("Wrong price-ablation raw forecast roster")
            for endpoint, metric in report["models"].items():
                loss = statistics.mean(
                    (
                        1.0
                        if row["forecasts"][endpoint] is None
                        else (
                            max(1e-6, min(1.0 - 1e-6, row["forecasts"][endpoint]))
                            - float(row["settlement_yes"])
                        )
                        ** 2
                    )
                    for row in records
                )
                if abs(loss - metric["brier"]) > 1e-12:
                    raise ValueError(
                        "Price-ablation Brier does not match saved per-question forecasts"
                    )
            checks.append(f"Table 21 / raw Brier recomputation / {model}/{condition}")
        means = [
            sum(d["models"][f"seed_{seed}"]["brier"] for seed in (42, 43, 44)) / 3
            for d in reports
        ]
        expected = [
            round(reports[0]["models"]["base"]["brier"], 4),
            *[round(v, 4) for v in means],
        ]
        require(values("exp4-price-ablation", label), expected, "Table 21 / " + label)
    return checks


def audit(pdf, data_root, compare_figures=False):
    spec = json.loads((ROOT / "paper/final_artifact_map.json").read_text())
    if sha256(pdf) != spec["reference_pdf_sha256"]:
        raise ValueError(
            "Unexpected reference PDF: this map is specific to forecasting-49.pdf"
        )
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    pages = text.split("\f")
    captions = {}
    for number, page in enumerate(pages, 1):
        for match in re.finditer(r"\b(Figure|Table) (\d+):", page):
            key = f"{match[1]} {match[2]}"
            if key in captions:
                raise ValueError("Duplicate caption: " + key)
            end = re.search(r"\b(?:Figure|Table) \d+:", page[match.end() :])
            region = (
                page[match.start() : match.end() + end.start()]
                if end
                else page[match.start() :]
            )
            captions[key] = (number, region)
    if set(captions) != {item["id"] for item in spec["objects"]}:
        raise ValueError(
            "Final PDF table/figure inventory differs from the artifact map"
        )
    appendix = active_source(ROOT / "paper/appendix.tex")
    numeric_tables = {2, 5, 6, 7, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 21}
    figure_xrefs = {3: 155, 4: 173, 5: 209, 6: 182, 8: 239, 9: 292}
    final_document = None
    if compare_figures:
        import fitz

        final_document = fitz.open(pdf)
    objects = []
    for item in spec["objects"]:
        record = dict(item)
        record["pdf_page"], region = captions[item["id"]]
        record["inputs_sha256"] = {}
        for name in item["inputs"]:
            path = data_root / name
            if not path.is_file() and Path(name).suffix not in (
                ".json",
                ".jsonl",
                ".csv",
                ".arrow",
            ):
                path = ROOT / name
            if not path.is_file():
                raise FileNotFoundError("Missing mapped artifact: " + name)
            record["inputs_sha256"][name] = sha256(path)
        if item["kind"] == "Table" and item["number"] in numeric_tables:
            table = table_source(appendix, "tab:" + item["local_table_label"])
            record["row_checks"] = compare_table_rows(table, region, item["number"])
        elif item["kind"] == "Table" and item["number"] in (1, 22):
            record["row_checks"] = compare_table_rows(
                (ROOT / item["local_asset"]).read_text(), region, item["number"]
            )
            if item["number"] == 1:
                record["denominator_correction"] = {
                    "printed": 318,
                    "verified_eligible": 316,
                }
        else:
            record["check_scope"] = (
                "Mapped design/configuration or figure inputs; not a claim of full model rerunning."
            )
        if item["local_asset"]:
            record["local_asset_sha256"] = sha256(ROOT / item["local_asset"])
        if (
            final_document
            and item["kind"] == "Figure"
            and item["number"] in figure_xrefs
        ):
            import fitz

            xref = figure_xrefs[item["number"]]
            with fitz.open(ROOT / item["local_asset"]) as asset:
                embedded = final_document.xref_stream(xref)
                local = asset[0].read_contents()
                record["figure_stream_comparison"] = dict(
                    reference_pdf_object=xref,
                    exact_match=embedded == local,
                    final_stream_sha256=hashlib.sha256(embedded).hexdigest(),
                    local_stream_sha256=hashlib.sha256(local).hexdigest(),
                    scope="Drawing commands only; mismatch does not establish a numerical difference.",
                )
        objects.append(record)
    checks = [row for item in objects for row in item.get("row_checks", [])]
    unresolved = [
        {"object": item["id"], **row}
        for item in objects
        for row in item.get("row_checks", [])
        if row["status"] == "unresolved_row"
    ]
    return dict(
        schema_version=1,
        reference_pdf_sha256=sha256(pdf),
        status="audit_completed_with_open_reproduction_items",
        final_paper_ready=False,
        objects=objects,
        object_counts=dict(Counter(item["kind"] for item in objects)),
        numeric_rows_checked=len(checks),
        matching_numeric_rows=sum(row["status"] == "matches" for row in checks),
        known_ci_corrections=sum(
            row["status"] == "known_ci_correction" for row in checks
        ),
        known_rounding_corrections=sum(
            row["status"] == "known_rounding_correction" for row in checks
        ),
        unexpected_row_mismatches=unresolved,
        additional_authority_checks=numeric_authority_checks(data_root),
        remaining=[
            "Actual final LaTeX source is required to apply corrections and rebuild the supplied final version.",
            "Tables 1/22 and the main-text updating paragraph need 316 eligible questions, the corrected CI bound and separate training-budget disclosure.",
            "Table 21 and its paragraph need Qwen3-32B with-price Brier 0.1150; saved per-question forecasts reproduce 0.11504794376627724. The older local source is corrected; the supplied final PDF is not.",
            "Several final 90% intervals cannot be regenerated by the legacy 95% generators without an explicit final-analysis procedure; matching printed LaTeX alone is insufficient.",
            "Five compared final figure streams differ from local assets; exact final rendering requires the final source/assets. Numerical error must not be inferred from a drawing-stream mismatch.",
        ],
    )


def markdown(report):
    lines = [
        "# Final-paper artifact audit",
        "",
        "Reference: `forecasting-49.pdf`, SHA-256 `"
        + report["reference_pdf_sha256"]
        + "`.",
        "",
        "This inventories every numbered object in the supplied final PDF. It distinguishes matching printed cells, independently checked numerical authorities, configuration/design objects, and unresolved final-rendering or interval provenance. It does not certify a rebuilt final manuscript.",
        "",
        f"**{report['object_counts']['Table']} tables, {report['object_counts']['Figure']} figures; {report['numeric_rows_checked']} numeric rows checked.** {report['matching_numeric_rows']} match local table cells; {report['known_ci_corrections']} carries the known Table 22 correction and {report['known_rounding_corrections']} carries the Table 21 rounding correction. Unexpected row mismatches: {len(report['unexpected_row_mismatches'])}.",
        "",
        "| Object | PDF page | Scope | Inspection / remaining issue |",
        "| --- | ---: | --- | --- |",
    ]
    for item in report["objects"]:
        rows = item.get("row_checks", [])
        detail = (
            f"{len(rows)} printed numeric rows compared. "
            if rows
            else "Input/source mapping checked. "
        )
        lines.append(
            f"| {item['id']}: {item['title']} | {item['pdf_page']} | {item['role']} | {detail}{item['notes']} |"
        )
    lines += [
        "",
        "## Exact inputs and commands",
        "",
        "Run generators in a scratch copy: several legacy generators overwrite their default output files. Commands below identify implementations; they are not claims that legacy 95% generators reproduce the final 90% intervals.",
        "",
    ]
    for item in report["objects"]:
        lines += [f"### {item['id']}: {item['title']}", "", f"`{item['command']}`", ""]
        lines += [
            f"- `{name}` — SHA-256 `{sha}`"
            for name, sha in item["inputs_sha256"].items()
        ]
        lines += [""]
    lines += ["## Remaining before final-paper certification", ""]
    lines += ["- " + issue for issue in report["remaining"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--compare-figures",
        action="store_true",
        help="Requires PyMuPDF; compares embedded drawing streams.",
    )
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output directory must be new")
    report = audit(args.pdf, args.data_root, args.compare_figures)
    args.out.mkdir(parents=True)
    (args.out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "AUDIT.md").write_text(markdown(report))
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "object_counts",
                    "numeric_rows_checked",
                    "matching_numeric_rows",
                    "known_ci_corrections",
                    "known_rounding_corrections",
                    "unexpected_row_mismatches",
                )
            },
            indent=2,
        )
    )
    if report["unexpected_row_mismatches"] or (
        args.require_ready and not report["final_paper_ready"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
