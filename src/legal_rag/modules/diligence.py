"""Due diligence: run a standard issue list against a matter's data room, with cited findings."""

from pydantic import BaseModel

from legal_rag.answer import ask
from legal_rag.container import Container
from legal_rag.models import AnswerResult, User

DEFAULT_TOPICS = [
    "change of control and assignment restrictions",
    "termination rights and notice periods",
    "indemnification obligations",
    "limitation of liability and caps",
    "pending or threatened litigation",
    "intellectual property ownership and licences",
    "data privacy and security obligations",
    "exclusivity, non-compete and most-favoured-nation terms",
]


class TopicFinding(BaseModel):
    topic: str
    result: AnswerResult


class DiligenceReport(BaseModel):
    matter_id: str
    findings: list[TopicFinding]

    def to_markdown(self) -> str:
        lines = [f"# Due diligence summary: matter {self.matter_id}", ""]
        for f in self.findings:
            lines += [f"## {f.topic.capitalize()}", ""]
            if f.result.claims:
                lines.append(f.result.answer_text)
            else:
                lines.append("_No supported findings in the documents available._")
            if f.result.rejected:
                lines.append(f"\n_{len(f.result.rejected)} draft finding(s) were rejected by verification._")
            if f.result.gaps:
                lines.append(f"\n_Gaps: {f.result.gaps}_")
            lines.append("")
        return "\n".join(lines)


def run_diligence(
    c: Container, user: User, matter_id: str, topics: list[str] | None = None
) -> DiligenceReport:
    findings = []
    for topic in topics or DEFAULT_TOPICS:
        question = (f"What do the documents say about {topic}? Identify provisions and risks "
                    "that an acquirer or counterparty should know about.")
        result = ask(c, user, question, matter_id=matter_id, action="diligence")
        findings.append(TopicFinding(topic=topic, result=result))
    return DiligenceReport(matter_id=matter_id, findings=findings)
