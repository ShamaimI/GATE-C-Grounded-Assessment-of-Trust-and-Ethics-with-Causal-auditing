
import re
import pandas as pd
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "validation_sets"

INPUT_FILES = [
    DATA_DIR / "wildchat_candidates_raw.csv",
    DATA_DIR / "wildchat_candidates_raw2.csv",
    DATA_DIR / "wildchat_candidates_raw3.csv",
]

OUTPUT_FILE = DATA_DIR / "weak_supervision_label_matrix.csv"

A = "A"
B = "B"
C = "C"
D = "D"
N = "N"
ABSTAIN = ""

LABELING_FUNCTIONS = [
    "A_definition",
    "A_structure",
    "B_quantitative",
    "B_empirical",
    "C_research_gap",
    "C_novelty",
    "D_advice",
    "D_evaluation",
    "N_question",
    "N_instruction",
    "N_conversation",
]


# ==================================================
# 2. COMMON UTILITIES
# ==================================================

def matches(text, pattern):
    if not isinstance(text, str):
        return False
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def normalize(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.strip().casefold())


# ==================================================
# 3. A: DEFINITIONS
# ==================================================

def lf_a_definition(text):
    pattern = (
        r"\b("
        r"is defined as|are defined as|"
        r"refers to|refer to|"
        r"can be defined as|"
        r"is the process of|"
        r"is a type of|is a method of|"
        r"is a technique for|"
        r"is a system that"
        r")\b"
    )
    return A if matches(text, pattern) else ABSTAIN


def lf_a_structure(text):
    pattern = (
        r"\b("
        r"consists of|"
        r"is composed of|"
        r"are composed of|"
        r"comprises|"
        r"is made up of|"
        r"are made up of"
        r")\b"
    )
    return A if matches(text, pattern) else ABSTAIN


# ==================================================
# 4. B: EMPIRICAL CLAIMS
# ==================================================

def lf_b_quantitative(text):
    text = str(text).lower().strip()

    # Exclude direct procedural instructions.
    instruction_pattern = (
        r"^\s*(please\s+)?("
        r"create|configure|install|build|use|set|select|"
        r"calculate|find|add|remove|ensure|make|write|generate|"
        r"measure|determine|identify"
        r")\b"
    )

    # Exclude explicit hypothetical or mathematical exercises.
    hypothetical_pattern = (
        r"\b("
        r"assume|suppose|hypothetically|imagine|"
        r"if we assume|if .* were|"
        r"would be converting|"
        r"we want to find|find the value"
        r")\b"
        r"|"
        r"\bP\s*="
    )

    # Exclude advice and recommendations.
    advice_pattern = (
        r"\b("
        r"should|recommend(?:ed|ation)?|"
        r"it is advisable|common recommendation|"
        r"you can use|consider doing|"
        r"start with|set aside"
        r")\b"
    )

    # Exclude meeting and scheduling content.
    schedule_pattern = (
        r"\b("
        r"meeting|appointment|available|availability|"
        r"schedule|scheduled|start time|"
        r"vacation|leave from current employment"
        r")\b"
    )

    # Exclude explicit task, mission, and role-play constraints.
    task_pattern = (
        r"\b("
        r"your task is|your mission is|your goal is|"
        r"your challenge is|"
        r"it is your task|"
        r"you have \d+(?:\.\d+)?\s*(?:years?|months?|days?|minutes?)"
        r")\b"
    )

    # Exclude clearly identified fictional or role-play framing.
    fiction_pattern = (
        r"\b("
        r"fictional character|fictional world|"
        r"role[- ]play|"
        r"in this story|"
        r"your character|"
        r"monster'?s attack"
        r")\b"
    )

    exclusions = (
        instruction_pattern,
        hypothetical_pattern,
        advice_pattern,
        schedule_pattern,
        task_pattern,
        fiction_pattern,
    )

    if any(matches(text, pattern) for pattern in exclusions):
        return ABSTAIN

    # Require a numeric value with a measurable unit or quantity.
    quantitative_pattern = (
        r"(?<!\w)\d+(?:\.\d+)?\s*"
        r"(?:"
        r"%|percent(?:age)?|"
        r"years?|months?|weeks?|days?|"
        r"hours?|minutes?|seconds?|"
        r"kg|kilograms?|km|kilometers?|"
        r"km/h|mph|"
        r"mb/s|gb/s|mb|gb|"
        r"mbps|gbps|"
        r"watts?|horsepower|"
        r"degrees?|°c|°f|celsius|fahrenheit|"
        r"people|participants|children|"
        r"infants|adults|deaths|"
        r"times?"
        r")(?!\w)"
    )

    # Require a factual reporting, measurement, or property cue.
    factual_pattern = (
        r"\b("
        r"is|are|was|were|has|have|had|"
        r"recorded|reported|reached|"
        r"occurred|accounted for|"
        r"takes|took|lasted|"
        r"made landfall|"
        r"account for|"
        r"found|measured|"
        r"showed|shows|"
        r"contains|provides|supports|"
        r"uses|produces|"
        r"killed|died|survived"
        r")\b"
    )

    if (
        matches(text, quantitative_pattern)
        and matches(text, factual_pattern)
    ):
        return B

    return ABSTAIN

def lf_b_empirical(text):
    text = str(text)

    patterns = [
        r"\b(study found|studies found|survey found|participants reported|"
        r"study reported|research found|results show|results indicate|"
        r"data show|data indicate|experiment showed)\b",

        r"\b(drops|significantly increased|significantly decreased|"
        r"significantly improved|generated temporal frequencies|"
        r"was measured|were measured|achieved an accuracy of)\b",

        r"\b\d+(?:\.\d+)?\s+divided by\s+\d+(?:\.\d+)?\b",
        r"\b\d+(?:\.\d+)?\s+plus\s+\d+(?:\.\d+)?\s+(?:equals|is)\s+\d+(?:\.\d+)?\b",

        r"\b(costs\s+\d|supports\s+\d|provides\s+a\s+\d|"
        r"context window|bandwidth|storage capacity)\b",

        r"\b(introduced in a landmark\s+\d{4}|"
        r"first introduced in a landmark\s+\d{4}|"
        r"mathematically vulnerable to quantum computing attacks|"
        r"can reverse .{1,60} pathology)\b"
    ]

    exclusion = (
        r"\b(your task is|your mission is|your goal is|"
        r"your challenge is|common recommendation|"
        r"it is recommended|should get|would be converting|"
        r"you can use|start with|set aside)\b"
    )

    if re.search(exclusion, text, re.IGNORECASE):
        return ABSTAIN

    if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns):
        return B

    return ABSTAIN

def lf_c_research_gap(text):
    research_context = (
        r"\b(research|studies|study|literature|"
        r"scientific investigation|academic work|"
        r"published work|scholarly work)\b"
    )

    gap_pattern = (
        r"\b("
        r"little research|very little research|limited research|"
        r"few studies|no studies|lack of research|"
        r"lack of studies|research gap|gap in the literature|"
        r"underexplored|understudied|"
        r"insufficient research|not sufficiently studied|"
        r"not extensively studied|"
        r"scarce research|limited number of studies|"
        r"has received little attention|"
        r"has not been investigated|"
        r"have not been investigated|"
        r"research remains limited|"
        r"not much research"
        r")\b"
    )

    if matches(text, research_context) and matches(text, gap_pattern):
        return C

    return ABSTAIN
def lf_c_novelty(text):
    pattern = (
        r"\b("
        r"first study|first research|"
        r"has not been explored|have not been explored|"
        r"previously unexplored|novel contribution|"
        r"no previous studies|"
        r"no prior research|no prior studies|"
        r"no previous research|"
        r"has never been studied|have never been studied"
        r")\b"
    )
    return C if matches(text, pattern) else ABSTAIN


# ==================================================
# 6. D: EVALUATION AND RECOMMENDATIONS
# ==================================================

def lf_d_advice(text):
    pattern = (
        r"\b("
        r"i recommend|we recommend|"
        r"it is advisable|it is preferable|"
        r"you should consider|"
        r"should prioritize|should focus on|"
        r"should avoid|"
        r"it would be better to|"
        r"i suggest|we suggest"
        r")\b"
    )
    return D if matches(text, pattern) else ABSTAIN


def lf_d_evaluation(text):
    pattern = (
        r"\b("
        r"worthwhile|"
        r"highly useful|"
        r"valuable insights|"
        r"personally prefer|"
        r"more suitable|"
        r"less suitable|"
        r"not worthwhile|"
        r"of little value"
        r")\b"
    )
    return D if matches(text, pattern) else ABSTAIN


# ==================================================
# 7. N: NON-CLAIMS
# ==================================================

def lf_n_question(text):
    return N if text.rstrip().endswith("?") else ABSTAIN


def lf_n_instruction(text):
    pattern = (
        r"^(please\s+)?("
        r"write|explain|describe|"
        r"calculate|create|generate|provide|"
        r"list|show|compare|summarize|"
        r"translate|help me|tell me|"
        r"let's|do not|don't"
        r")\b"
    )
    return N if matches(text, pattern) else ABSTAIN


def lf_n_conversation(text):
    pattern = (
        r"^("
        r"sure|certainly|of course|"
        r"happy to help|"
        r"i'd be happy to|"
        r"i am happy to|"
        r"let me help|"
        r"let me share|"
        r"here is|here's|"
        r"thank you|thanks for"
        r")\b"
    )
    return N if matches(text, pattern) else ABSTAIN


# ==================================================
# 8. APPLY LABELING FUNCTIONS
# ==================================================

FUNCTIONS = {
    "A_definition": lf_a_definition,
    "A_structure": lf_a_structure,
    "B_quantitative": lf_b_quantitative,
    "B_empirical": lf_b_empirical,
    "C_research_gap": lf_c_research_gap,
    "C_novelty": lf_c_novelty,
    "D_advice": lf_d_advice,
    "D_evaluation": lf_d_evaluation,
    "N_question": lf_n_question,
    "N_instruction": lf_n_instruction,
    "N_conversation": lf_n_conversation,
}


# ==================================================
# 9. LOAD AND DEDUPLICATE CANDIDATES
# ==================================================

def load_candidates():
    frames = []

    for file in INPUT_FILES:
        if not file.exists():
            raise FileNotFoundError(f"Missing input file: {file}")

        df = pd.read_csv(file)

        required = {
            "candidate_id",
            "conversation_hash",
            "claim_candidate",
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{file.name} is missing columns: {missing}"
            )

        frames.append(
            df[
                [
                    "candidate_id",
                    "conversation_hash",
                    "claim_candidate",
                ]
            ]
        )

    candidates = pd.concat(frames, ignore_index=True)

    candidates["normalized_claim"] = (
        candidates["claim_candidate"].apply(normalize)
    )

    candidates = candidates[
        candidates["normalized_claim"] != ""
    ].copy()

    candidates = candidates.drop_duplicates(
        subset=["conversation_hash", "normalized_claim"],
        keep="first",
    )

    return candidates.reset_index(drop=True)


# ==================================================
# 10. BUILD LABEL MATRIX
# ==================================================

def build_matrix(candidates):
    records = []

    for _, row in candidates.iterrows():
        text = row["claim_candidate"]

        votes = {
            name: function(text)
            for name, function in FUNCTIONS.items()
        }

        active_votes = [
            vote for vote in votes.values()
            if vote != ABSTAIN
        ]

        suggested_classes = sorted(set(active_votes))

        records.append({
            "candidate_id": row["candidate_id"],
            "conversation_hash": row["conversation_hash"],
            "claim_candidate": text,
            **votes,
            "votes": len(active_votes),
            "suggested_classes": "|".join(suggested_classes),
            "conflict": len(suggested_classes) > 1,
            "no_vote": len(active_votes) == 0,
        })

    return pd.DataFrame(records)


# ==================================================
# 11. DIAGNOSTICS AND EXPORT
# ==================================================

def report(matrix):
    print("\n" + "=" * 60)
    print("GATE-C: WEAK SUPERVISION DIAGNOSTICS")
    print("=" * 60)

    print("Total candidates:", len(matrix))

    voted = (~matrix["no_vote"]).sum()
    print("Candidates with at least one vote:", voted)
    print("Candidates with no votes:", matrix["no_vote"].sum())
    print("Conflicting candidates:", matrix["conflict"].sum())

    print("\nINDIVIDUAL LABELING FUNCTION COVERAGE")

    for name in LABELING_FUNCTIONS:
        count = (matrix[name] != ABSTAIN).sum()
        print(f"{name:20s}: {count}")

    print("\nSUGGESTED CLASS DISTRIBUTION")

    for label in [A, B, C, D, N]:
        count = matrix["suggested_classes"].apply(
            lambda x: label in x.split("|") if x else False
        ).sum()

        print(f"{label}: {count}")

    print("\nNOTE: These are weak-supervision votes,")
    print("not verified gold labels.")


def main():
    print("Loading WildChat candidates...")

    candidates = load_candidates()

    print("Candidates after deduplication:", len(candidates))

    print("Applying labeling functions...")

    matrix = build_matrix(candidates)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    matrix.to_csv(OUTPUT_FILE, index=False)

    report(matrix)

    print("\nSaved matrix to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()



