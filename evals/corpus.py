from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


# Two synthetic research notes, with a blank page to exercise PDF page numbering.
CORPUS = {
    "lane-detection.pdf": [
        ["The training dataset was MetroLane.", "The primary metric was F1."],
        [],
        ["External validation used HarborRoad.", "The external F1 score was 0.81."],
        ["The evaluation included daytime scenes.", "The cameras were mounted on passenger vehicles."],
    ],
    "traffic-signs.pdf": [
        ["The training dataset was CitySigns.", "The baseline was SignNet."],
        ["External validation used CoastSigns.", "The external accuracy was 92.4%."],
        ["The ablation removed color augmentation.", "Accuracy fell by 3.1 percentage points."],
    ],
}


def write_corpus(directory: Path) -> None:
    for filename, pages in CORPUS.items():
        write_pdf(directory / filename, pages)


def write_pdf(path: Path, page_lines: list[list[str]]) -> None:
    writer = PdfWriter()
    for lines in page_lines:
        page = writer.add_blank_page(width=612, height=792)
        if not lines:
            continue

        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }),
            }),
        })
        commands = ["BT /F1 12 Tf 14 TL 72 720 Td"]
        for line in lines:
            escaped_line = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            commands.append(f"({escaped_line}) Tj T*")
        commands.append("ET")
        content = DecodedStreamObject()
        content.set_data("\n".join(commands).encode("ascii"))
        page.replace_contents(content)
    writer.write(path)
