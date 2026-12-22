import re

B = "B"
ABSTAIN = ""

def lf_b_empirical_v2_proposal(text):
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
