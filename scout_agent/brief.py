"""Pydantic schemas and Markdown renderer for the final Talent Market Brief."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


class BriefInsight(BaseModel):
    """Single evidence-backed finding with a Python-assigned confidence tag."""

    category: Literal["Demand & Volume", "Compensation", "Skills", "Top Employers"]
    finding: str = Field(description="Concise finding grounded in the analysed job postings.")
    confidence: ConfidenceLevel = Field(description="Confidence tag computed from supporting posting count.")
    posting_count: int = Field(ge=0, description="Number of real postings supporting this insight.")


class BriefRecommendations(BaseModel):
    """Actionable hiring recommendations for the client."""

    suggested_job_title: str = Field(description="Recommended job title to use on the job posting.")
    salary_band: str = Field(
        description="Recommended annual salary band in one currency, or explicit note if salary data is sparse."
    )
    top_skills: list[str] = Field(
        default_factory=list,
        description="Top skills to lead the job description with, derived from posting frequencies.",
    )


class HiringOutlook(BaseModel):
    """Exactly one overall market difficulty rating with a one-line justification."""

    rating: OutlookRating
    reason: str = Field(description="One-line justification grounded in posting volume, pay, and competition.")


class RunNotes(BaseModel):
    """Audit trail for transparency in client handoff."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: Optional[str] = None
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
    summary: str = Field(description="2-3 sentences summarizing the market for this role and location.")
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
        lines.append(
            f"- **{item.category}** (`{item.confidence}` confidence | {item.posting_count} postings): "
            f"{item.finding}"
        )

    skills_str = ", ".join(brief.recommendations.top_skills) if brief.recommendations.top_skills else "None extracted"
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
            f"- **Postings Analysed**: {brief.run_notes.postings_analysed}",
            f"- **Non-Predicted Salary Postings**: {brief.run_notes.non_predicted_salary_postings} "
            f"(excluded {brief.run_notes.predicted_salaries_excluded} Adzuna predicted salaries)",
            f"- **Confidence Thresholds**: {brief.run_notes.confidence_thresholds}",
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
