"""Pydantic schemas and Markdown renderer for the final Talent Market Brief."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


class SkillCount(BaseModel):
    """Frequency of a canonical skill across analysed relevant postings."""

    skill: str
    posting_count: int = Field(ge=0)
    share_pct: float = Field(ge=0.0)


class BriefInsight(BaseModel):
    """Single evidence-backed finding with a Python-assigned confidence tag."""

    category: Literal["Demand & Volume", "Compensation", "Skills", "Top Employers"]
    finding: str = Field(description="Concise finding grounded in the analysed job postings.")
    confidence: ConfidenceLevel = Field(
        description="Confidence tag computed from supporting posting count and evidence consistency."
    )
    confidence_reason: str = Field(
        default="",
        description="Explanation of why this confidence tag was assigned.",
    )
    posting_count: int = Field(ge=0, description="Number of real relevant postings supporting this insight.")


class BriefRecommendations(BaseModel):
    """Actionable hiring recommendations for the client."""

    suggested_job_title: str = Field(description="Recommended job title to use on the job posting.")
    salary_band: str = Field(
        description="Recommended annual salary band in one currency, marked directional if < 10 disclosures."
    )
    top_skills: list[str] = Field(
        default_factory=list,
        description="Top skills to lead the job description with, derived from posting frequencies.",
    )
    top_skills_with_counts: list[SkillCount] = Field(
        default_factory=list,
        description="Top skills with exact number of relevant postings mentioning each skill.",
    )


class HiringOutlook(BaseModel):
    """Exactly one overall market difficulty rating with a one-line justification."""

    rating: OutlookRating
    reason: str = Field(
        description="One-line justification weighing demand, pay signals, and inferred talent supply."
    )


class RunNotes(BaseModel):
    """Audit trail for transparency in client handoff."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: Optional[str] = None
    adzuna_total_count: Optional[int] = Field(
        default=None,
        description="Total matching listings reported by Adzuna API 'count' field.",
    )
    postings_fetched: int = Field(default=0, ge=0)
    irrelevant_postings_removed: int = Field(default=0, ge=0)
    postings_analysed: int = Field(ge=0)
    non_predicted_salary_postings: int = Field(ge=0)
    predicted_salaries_excluded: int = Field(ge=0)
    confidence_thresholds: str
    api_errors: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Complete structured talent market brief (output as JSON and Markdown)."""

    role: str
    location: str
    summary: str = Field(description="2-3 sentences summarizing the market, aligned with hiring_outlook.")
    insights: list[BriefInsight]
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a validated MarketBrief Pydantic model into clean, client-ready Markdown."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} ({brief.location or 'Broad Market'})",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Insights",
    ]

    for item in brief.insights:
        reason_suffix = f" — {item.confidence_reason}" if item.confidence_reason else ""
        lines.append(
            f"- **{item.category}** (`{item.confidence}` confidence | {item.posting_count} postings{reason_suffix}): "
            f"{item.finding}"
        )

    analysed = brief.run_notes.postings_analysed
    if brief.recommendations.top_skills_with_counts:
        skills_str = ", ".join(
            f"{s.skill} ({s.posting_count}/{analysed} postings)"
            for s in brief.recommendations.top_skills_with_counts
        )
    elif brief.recommendations.top_skills:
        skills_str = ", ".join(brief.recommendations.top_skills)
    else:
        skills_str = "None extracted"

    adzuna_total = (
        str(brief.run_notes.adzuna_total_count)
        if brief.run_notes.adzuna_total_count is not None
        else "Unknown"
    )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title**: {brief.recommendations.suggested_job_title}",
            f"- **Salary Band**: {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With**: {skills_str}",
            "",
            "## Hiring Outlook",
            f"- **Rating**: **{brief.hiring_outlook.rating}** — {brief.hiring_outlook.reason}",
            "",
            "## Run Notes",
            f"- **Adzuna Total Matching Listings (`count`)**: {adzuna_total}",
            f"- **Postings Analysed**: {brief.run_notes.postings_analysed} "
            f"(fetched {brief.run_notes.postings_fetched}, removed {brief.run_notes.irrelevant_postings_removed} irrelevant)",
            f"- **Non-Predicted Salary Postings**: {brief.run_notes.non_predicted_salary_postings} "
            f"(excluded {brief.run_notes.predicted_salaries_excluded} Adzuna predicted salaries)",
            f"- **Confidence Rules**: {brief.run_notes.confidence_thresholds}",
        ]
    )

    if brief.run_notes.questions_asked:
        lines.append(f"- **Clarifying Questions Asked**: {'; '.join(brief.run_notes.questions_asked)}")
        lines.append(f"- **Answers Given**: {brief.run_notes.answers_given or 'None'}")
    else:
        lines.append("- **Clarifying Questions Asked**: None (request was clear)")

    if brief.run_notes.api_errors:
        lines.append(f"- **API Errors / Warnings**: {'; '.join(brief.run_notes.api_errors)}")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions**:")
        for note in brief.run_notes.assumptions:
            lines.append(f"  - {note}")
    else:
        lines.append("- **Assumptions**: None")

    return "\n".join(lines) + "\n"
