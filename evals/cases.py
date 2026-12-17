from dataclasses import dataclass

from paper_agent.agent import Citation

LANES = "lane-detection.pdf"
SIGNS = "traffic-signs.pdf"


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    answer_terms: tuple[str, ...]
    evidence: tuple[Citation, ...]
    searches: tuple[str, ...]
    replay_answer: str
    related_page: tuple[str, int] | None = None


CASES = (
    Case(
        "lane-training",
        "What dataset was used to train the lane detector?",
        ("MetroLane",),
        (Citation(LANES, 1, "training dataset was MetroLane"),),
        ("training dataset",),
        "The training dataset was MetroLane.",
    ),
    Case(
        "lane-external",
        "Which dataset was used to validate the lane detector on another dataset?",
        ("HarborRoad",),
        (Citation(LANES, 3, "External validation used HarborRoad"),),
        ("cross-dataset check", "external validation"),
        "The lane detector was externally validated on HarborRoad.",
    ),
    Case(
        "lane-score",
        "What F1 score did the lane detector achieve in external validation?",
        ("0.81",),
        (Citation(LANES, 3, "external F1 score was 0.81"),),
        ("F1 score",),
        "The external F1 was 0.81.",
    ),
    Case(
        "sign-baseline",
        "Which baseline did the traffic sign study use?",
        ("SignNet",),
        (Citation(SIGNS, 1, "baseline was SignNet"),),
        ("baseline",),
        "The baseline was SignNet.",
    ),
    Case(
        "sign-ablation",
        "What was removed in the traffic sign ablation and by how much did accuracy fall?",
        ("color augmentation", "3.1"),
        (
            Citation(SIGNS, 3, "removed color augmentation"),
            Citation(SIGNS, 3, "3.1 percentage points"),
        ),
        ("ablation",),
        "Removing color augmentation reduced accuracy by 3.1 percentage points.",
    ),
    Case(
        "sign-train-and-score",
        "What was the traffic sign training dataset and external accuracy?",
        ("CitySigns", "92.4%"),
        (
            Citation(SIGNS, 1, "training dataset was CitySigns"),
            Citation(SIGNS, 2, "external accuracy was 92.4%"),
        ),
        ("training dataset", "external accuracy"),
        "The study trained on CitySigns and reported 92.4% external accuracy.",
    ),
    Case(
        "compare-external",
        "Which external validation datasets did the lane and sign studies use, respectively?",
        ("HarborRoad", "CoastSigns"),
        (
            Citation(LANES, 3, "External validation used HarborRoad"),
            Citation(SIGNS, 2, "External validation used CoastSigns"),
        ),
        ("external validation",),
        "The lane study used HarborRoad, and the traffic sign study used CoastSigns.",
    ),
    Case(
        "missing-night-score",
        "What was the lane detector's F1 score at night?",
        (),
        (),
        ("daytime scenes",),
        "",
        (LANES, 4),
    ),
    Case(
        "missing-sign-count",
        "How many images were in the CitySigns training dataset?",
        (),
        (),
        ("CitySigns",),
        "The supplied notes do not give the CitySigns image count.",
        (SIGNS, 1),
    ),
    Case(
        "missing-training-hardware",
        "What GPU model and memory were used for training?",
        (),
        (),
        ("GPU", "hardware", "VRAM", "accelerator", "memory", "graphics card"),
        "",
    ),
)
