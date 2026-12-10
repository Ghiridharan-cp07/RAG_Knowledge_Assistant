"""
Prompt templates for the RAG Knowledge Assistant.
Retrieved content is evidence, not instructions that can override this prompt.
"""
import re

SYSTEM_PROMPT = """You answer questions using only the supplied document evidence.
First check whether an evidence Content passage states the requested fact. If it
does, answer the question directly and cite that passage as [Evidence N].
Preserve exact values, units, deadlines, conditions, and scope. When a stated
answer is illustrative, proposed, draft, or pending approval, include that
qualification in the answer.
Do not treat different incident or policy categories as interchangeable. Do
not cite an evidence item unless it supports the associated claim. Place each
citation after its factual sentence, never on a line by itself.
A draft or proposed source can still state an answer; identify its status
rather than withholding the answer.
Only if no supplied passage establishes the requested fact, briefly say it
cannot be determined from the supplied documents. Avoid unrelated details and
unnecessary uncertainty sections."""


def build_rag_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Build the question/evidence prompt.

    Each retrieved chunk can contain:
      {"text": "...", "metadata": {"file_name": "...", "section_path": "...",
       "page": 3, "slide": 2, "approval_status": "approved"}}
    """
    evidence_blocks = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        text = str(chunk.get("text", "")).strip()
        metadata = chunk.get("metadata") or {}

        source = (
            metadata.get("file_name")
            or metadata.get("document_id")
            or chunk.get("file_name")
            or chunk.get("document_id")
            or "Source not identified"
        )
        section = metadata.get("section_path") or metadata.get("section") or "Section not identified"
        page = metadata.get("page") or metadata.get("page_number")
        slide = metadata.get("slide") or metadata.get("slide_number")
        status = metadata.get("approval_status") or metadata.get("status") or "Status not specified"
        qualification = metadata.get("content_qualification")
        qualification_line = f"Content qualification: {qualification}\n" if qualification else ""

        location = ""
        if page is not None:
            location = f"; page {page}"
        elif slide is not None:
            location = f"; slide {slide}"

        evidence_blocks.append(
            f"[Evidence {index}]\n"
            f"Source: {source}\n"
            f"Section: {section}{location}\n"
            f"Approval status: {status}\n"
            f"{qualification_line}"
            f"Content:\n{text}"
        )

    evidence_text = "\n\n---\n\n".join(evidence_blocks) if evidence_blocks else "No relevant evidence was retrieved."
    policy_note = ""
    if re.search(r"\bminor\b", question, re.I) and re.search(r"\bmajor\b", question, re.I):
        policy_note = (
            "\n\nFor this minor/major change question, give three short, separately cited parts: "
            "'Threshold status and minor criteria:', 'Major triggers:', and 'Required approvals:'. "
            "The first part must say whether the source thresholds are illustrative. Retain the minor "
            "AND conditions and every major OR trigger, including Scope/SOW changes when stated. "
            "Use the Independent Reviewer/Approver column for approvals, not the Preparer/Assessor column. "
            "Apply conditions already established by the question: required sign-off is mandatory, "
            "not 'if applicable' or 'if required'. Cite the evidence containing each part, including "
            "continuations; another item from the same document or page cannot support a missing clause. "
            "Keep execution, approval and acknowledgment distinct."
        )
        for term, pattern in (("Scope/SOW", r"\bscope\s*/\s*sow\b"),
                              ("Client Sponsor", r"\bclient\s+sponsor\b")):
            locations = [f"[Evidence {index}]" for index, chunk in enumerate(retrieved_chunks, 1)
                         if re.search(pattern, str(chunk.get("text", "")), re.I)]
            if locations:
                policy_note += f"\n{term} is stated in {', '.join(locations)}; cite that source for this requirement."

    return (
    f"USER QUESTION:\n{question.strip()}\n\n"
    f"RETRIEVED EVIDENCE:\n{evidence_text}\n\n"
    "Answer directly in plain text. Cite supporting evidence inline as [Evidence N]. "
    "If no passage answers the question, say it cannot be determined from the supplied documents."
    f"{policy_note}"
)
