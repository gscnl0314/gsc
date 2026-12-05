"""Insert concise author responses directly after each reviewer comment."""

from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


ROOT = Path(__file__).resolve().parent


R1 = [
    (
        "Thank you. We replaced the non-monotone example curve with the monotone family "
        "pi_q(x)=x^q and use pi(x)=x nominally, so higher urgency always receives at least as "
        "much support. We recomputed every affected matrix, table, ranking and sensitivity result; "
        "all revised manuscript text is marked in red."
    ),
    (
        "Thank you for identifying this overstatement. We removed every general equivalence claim "
        "and now rank only by the TOPSIS closeness coefficient; distance to the positive ideal is "
        "reported only as a diagnostic."
    ),
    (
        "Thank you. We confirmed that the submitted value was incorrect: under the original "
        "formula and component weights (0.3,0.7), X1 is 0.870662 (approximately 0.871), not 0.927. "
        "Table 9 has been replaced with fully recomputed values, and the supplied Python code "
        "reproduces both the audit and the revised table."
    ),
    (
        "Thank you. Definition 14 now assigns discounted edge mass to a diagonal self-loop, so a "
        "uniform row penalty affects total propagation instead of cancelling. We corrected the "
        "variation statement: the maximum entry ranges are 0.029710 for conditional Phi and "
        "0.272340 for the confidence-preserving matrix M. Robustness claims are now restricted to "
        "the tested grid and perturbation draws."
    ),
    (
        "Thank you. We removed the inference based only on the best alternative's coefficient. "
        "After the full revision, Table 7 compares the best-second-best gap directly: it changes "
        "from 0.103 without propagation to 0.145 with propagation."
    ),
    (
        "Thank you. The four-alternative factory inputs and weights are now explicitly described "
        "as illustrative; no actual expert or management elicitation occurred. We added a separate "
        "empirical experiment using the public UCI Wine Quality data and revised the Data "
        "Availability Statement accordingly."
    ),
    (
        "Thank you. The stationary restart equation now includes the leading factor eta. The crisp "
        "reduction is stated as interaction-aware fuzzy TOPSIS and becomes ordinary fuzzy TOPSIS "
        "only when eta=1 or M=I. We also define CC=0.5 when d_plus+d_minus=0."
    ),
]


R2 = [
    (
        "Thank you. We now state that boundary-span greyness alone does not distinguish internal "
        "gaps. A new gap-ratio diagnostic and a numerical example show how equal boundaries can "
        "still produce different fused support and fragmentation; such GGNs are not treated as "
        "generally equivalent."
    ),
    (
        "Thank you. Definitions 6 and 7 now omit zero-weight inputs before forming products, so "
        "0^0 is never evaluated. Lemma 1 and Proposition 1 now cover zero and unit support/greyness "
        "values and state the bounds over active positive-weight inputs."
    ),
    (
        "Thank you. We replaced the non-monotone illustrative map with pi_q(x)=x^q and use "
        "pi(x)=x nominally. All affected numerical results have been recomputed."
    ),
    (
        "Thank you. Definition 14 now preserves absolute confidence by transferring discounted "
        "edge mass to the matrix diagonal. Uniform incident-edge greyness therefore increases "
        "self-retention even though conditional neighbour proportions remain unchanged."
    ),
    (
        "Thank you. Theorem 2 now states that zero greyness yields interaction-aware weighted fuzzy "
        "TOPSIS. Ordinary weighted fuzzy TOPSIS follows only with the additional condition eta=1 "
        "or M=I."
    ),
    (
        "Thank you. Definition 14 now gives an identity-row fallback when the undiscounted incident "
        "strength is zero. The revised theorem proves stochasticity, range preservation and envelope "
        "preservation without excluding isolated or fully discounted vertices."
    ),
    (
        "Thank you. We added L-step propagation, its stochastic spectral interpretation, the "
        "normalized restart fixed point, and numerical comparisons for 1, 2, 5 and 20 steps. The "
        "reported within-row support range quantifies over-smoothing."
    ),
    (
        "Thank you. We added a public-data experiment using 1,599 UCI red wines and 11 attributes. "
        "The experiment evaluates complete, correlation-threshold, maximum-spanning-tree, ring and "
        "star attribute graphs on a fixed 480-row holdout set."
    ),
    (
        "Thank you. Table 10 now reports quantitative holdout comparisons with Grey TOPSIS, Grey "
        "DEMATEL-TOPSIS, ANP-weighted Grey TOPSIS and a fuzzy-graph one-step baseline. The results "
        "are reported without claiming that GGG-MADM is uniformly superior."
    ),
    (
        "Thank you. We added interval-endpoint perturbation (1,000 draws at each amplitude), a "
        "100-subset rank-reversal test, theoretical time and memory complexity, measured runtime "
        "scaling, and a reproducibility package prepared for public release containing the code, "
        "data and complete CSV outputs."
    ),
]


def set_run_font(run, size=10, bold=None, color=None):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:ascii"), "Times New Roman")
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:hAnsi"), "Times New Roman")
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def insert_response_after(paragraph, response):
    new_p = paragraph._parent.add_paragraph()
    paragraph._p.addnext(new_p._p)
    new_p.paragraph_format.space_before = Pt(3)
    new_p.paragraph_format.space_after = Pt(8)
    new_p.paragraph_format.keep_together = True
    label = new_p.add_run("Response: ")
    set_run_font(label, size=10, bold=True, color=(31, 78, 121))
    body = new_p.add_run(response)
    set_run_font(body, size=10, color=(31, 78, 121))


def make_response(source_name, output_name, responses):
    doc = Document(ROOT / source_name)
    comments = [p for p in doc.paragraphs if p.text.strip() and p.text.lstrip()[:2].rstrip(".").isdigit()]
    # The simple filter above misses two-digit labels, so use a robust first-token check.
    comments = []
    for p in doc.paragraphs:
        first = p.text.strip().split(maxsplit=1)[0] if p.text.strip() else ""
        if first.rstrip(".").isdigit():
            comments.append(p)
    if len(comments) != len(responses):
        raise ValueError(f"Expected {len(responses)} comments in {source_name}, found {len(comments)}")
    for paragraph, response in reversed(list(zip(comments, responses))):
        insert_response_after(paragraph, response)
    doc.save(ROOT / output_name)


def main():
    make_response("reviewer1.docx", "reviewer1_response.docx", R1)
    make_response("reviewer2.docx", "reviewer2_response.docx", R2)


if __name__ == "__main__":
    main()
