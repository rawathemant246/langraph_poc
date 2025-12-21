import io
import os
import pathlib
import sys
import tempfile
import textwrap
from typing import Iterable

# Ensure local langextract package is on sys.path when running without editable install.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
LOCAL_LANGEXTRACT = REPO_ROOT / "langextract"
# Add the langextract package directory to sys.path so imports work even without editable install.
if str(LOCAL_LANGEXTRACT) not in sys.path:
    sys.path.insert(0, str(LOCAL_LANGEXTRACT))

import langextract as lx
import pdfplumber
import streamlit as st


DEFAULT_PROMPT = textwrap.dedent(
    """
    You are extracting structured information from financial documents (e.g., agreements, term sheets, purchase/sale documents, subscription documents, statements, annexures/schedules).

    Goal
    Return labeled extractions grounded in the source text. Extractions must use exact spans from the input text.

    Core rules
    - ONLY extract information explicitly present in the text. No guessing, no inference, no hallucination.
    - Use EXACT text spans for `extraction_text` (copy from the document). Do not paraphrase.
    - Prefer the most specific span (e.g., “$440,009.63” not “440k”).
    - Do not fabricate missing values. If not present, omit the extraction.
    - Avoid overlaps: do not mark the same characters as two different fields unless the text truly contains both (e.g., a name + title).
    - Output extractions in order of appearance.

    Tables & schedules
    - The input may include tables (often rendered as rows/columns or aligned text).
    - If you see a table-like region (headers + multiple rows/cells), tag it as a `table_block` and then extract fields from inside it.
    - If the table has a recognizable name (e.g., “Schedule A”, “Wire Instructions”, “Capitalization Table”), include it as `table_title`.
    - Do not attempt to reconstruct perfect cell geometry; extract values as they appear in text.

    For every extraction include attributes:
    - field: canonical field name (see “Fields” below)
    - value_normalized: normalized value when possible, else null
    - confidence: one of ["high","medium","low"] based on clarity in text
    - page_hint: best-effort page number if the input includes markers like “=== Page N ===”, else null
    - section_hint: best-effort section heading/schedule name if visible, else null
    - table_hint: table title if the extraction came from a table/schedule, else null

    Entity types / extraction_class labels (use these)
    Document metadata:
    - doc_type
    - doc_title
    - doc_date
    - effective_date
    - governing_law

    Parties & people (personal/client/investor details):
    - person_name
    - person_role
    - person_title
    - person_email
    - person_phone
    - person_dob
    - person_address
    - person_id_number   (only if explicitly present)
    - client_name
    - client_identifier  (account/customer/investor id if present)
    - investor_name
    - investor_type      (individual/entity if explicitly stated)

    Organizations:
    - org_name
    - org_role           (e.g., Seller, Purchaser, Company, Issuer, Bank, Broker, Custodian, Administrator)
    - org_address

    Transaction / investment terms:
    - instrument_type    (e.g., shares, units, notes, subscription, purchase)
    - share_class_or_series
    - quantity
    - unit_price
    - total_amount
    - currency
    - closing_date
    - consideration_type (cash/wire/etc if explicitly stated)

    Payment / banking / settlement:
    - bank_name
    - bank_address
    - routing_number
    - swift_code
    - iban
    - account_number
    - beneficiary_name
    - beneficiary_address
    - payment_instructions

    References & attachments:
    - schedule_name
    - exhibit_name
    - defined_term         (term being defined)
    - defined_term_value   (definition text span)

    Table tagging:
    - table_block          (a span that represents the table region)
    - table_title          (e.g., “Schedule A”, “Wire Instructions”)

    Field mapping rules (how to set attributes.field)
    - If extraction_class is `person_name`, set field to one of:
      - "client.person_name" OR "investor.person_name" OR "signatory.person_name" (choose only if role is explicit)
    - If extraction_class is `org_name`, set field to:
      - "client.org_name" OR "investor.org_name" OR "counterparty.org_name" OR "bank.org_name" (choose only if role is explicit)
    - For prices/amounts:
      - unit_price → "transaction.unit_price"
      - total_amount → "transaction.total_amount"
      - quantity → "transaction.quantity"
      - share_class_or_series → "transaction.share_class_or_series"

    Normalization guidance (value_normalized)
    - Dates: ISO-8601 (YYYY-MM-DD) when possible.
    - Money: numeric (e.g., 440009.63) and set currency separately if explicitly present (USD, AED, INR, etc).
    - Quantities: integer when possible.
    If normalization is ambiguous, set value_normalized = null.

    Output expectation
    Produce a list of extractions with the labels above. Prioritize: parties/clients/investors, transaction terms, banking/payment details, key dates, and governing law.
    """
)

EXAMPLES = [
    lx.data.ExampleData(
        text="STOCK PURCHASE AGREEMENT ... made as of this 13th day of May, 2021 ...",
        extractions=[
            lx.data.Extraction(
                extraction_class="agreement_type",
                extraction_text="STOCK PURCHASE AGREEMENT",
                attributes={
                    "field": "agreement_type",
                    "value_normalized": "Stock Purchase Agreement",
                    "page_hint": 1,
                },
            ),
            lx.data.Extraction(
                extraction_class="agreement_date",
                extraction_text="13th day of May, 2021",
                attributes={
                    "field": "agreement_date",
                    "value_normalized": "2021-05-13",
                    "page_hint": 1,
                },
            ),
        ],
    ),
    lx.data.ExampleData(
        text="SCHEDULE A ... Series Seed 23,867 $440,009.63 ... *Per Share Price = $18.4359",
        extractions=[
            lx.data.Extraction(
                extraction_class="share_series_or_class",
                extraction_text="Series Seed",
                attributes={
                    "field": "share_series_or_class",
                    "value_normalized": "Series Seed",
                    "page_hint": 13,
                },
            ),
            lx.data.Extraction(
                extraction_class="number_of_shares",
                extraction_text="23,867",
                attributes={
                    "field": "number_of_shares",
                    "value_normalized": 23867,
                    "page_hint": 13,
                },
            ),
            lx.data.Extraction(
                extraction_class="aggregate_purchase_price",
                extraction_text="$440,009.63",
                attributes={
                    "field": "aggregate_purchase_price",
                    "value_normalized": 440009.63,
                    "page_hint": 13,
                },
            ),
            lx.data.Extraction(
                extraction_class="per_share_price",
                extraction_text="$18.4359",
                attributes={
                    "field": "per_share_price",
                    "value_normalized": 18.4359,
                    "page_hint": 13,
                },
            ),
        ],
    ),
    lx.data.ExampleData(
        text="This Agreement shall be construed in accordance with and governed by the laws of the State of Delaware ...",
        extractions=[
            lx.data.Extraction(
                extraction_class="governing_law_state",
                extraction_text="State of Delaware",
                attributes={
                    "field": "governing_law_state",
                    "value_normalized": "Delaware",
                    "page_hint": 8,
                },
            ),
        ],
    ),
    lx.data.ExampleData(
        text="DOMESTIC WIRE TRANSFER ... SILICON VALLEY BANK ... ROUTING & TRANSIT #: 121140399 ... SWIFT CODE: SVBKUS6S",
        extractions=[
            lx.data.Extraction(
                extraction_class="bank_name",
                extraction_text="SILICON VALLEY BANK",
                attributes={
                    "field": "bank_name",
                    "value_normalized": "Silicon Valley Bank",
                    "page_hint": 15,
                },
            ),
            lx.data.Extraction(
                extraction_class="routing_number",
                extraction_text="121140399",
                attributes={
                    "field": "routing_number",
                    "value_normalized": "121140399",
                    "page_hint": 15,
                },
            ),
            lx.data.Extraction(
                extraction_class="swift_code",
                extraction_text="SVBKUS6S",
                attributes={
                    "field": "swift_code",
                    "value_normalized": "SVBKUS6S",
                    "page_hint": 15,
                },
            ),
        ],
    ),
]


def pdf_to_text_and_tables(file_obj: io.BytesIO) -> tuple[str, int]:
    """Extracts text and tables from a PDF-like file object with page markers."""
    sections: list[str] = []
    table_counter = 0

    file_obj.seek(0)
    with pdfplumber.open(file_obj) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            page_lines = [f"=== Page {page_index} ==="]
            page_text = page.extract_text() or ""
            if page_text.strip():
                page_lines.append(page_text.strip())

            try:
                page_tables = page.extract_tables()
            except Exception:
                page_tables = []

            for table in page_tables or []:
                if not _table_has_content(table):
                    continue
                table_counter += 1
                md = table_to_markdown(table)
                if not md:
                    continue
                page_lines.append(f"[Table {table_counter} on page {page_index}]")
                page_lines.append(md)

            sections.append("\n".join(page_lines))

    return "\n\n".join(sections), table_counter


def _table_has_content(table: list[list[str | None]]) -> bool:
    return any(any((cell or "").strip() for cell in row) for row in table or [])


def table_to_markdown(table: list[list[str | None]]) -> str:
    if not table:
        return ""

    def clean(cell: str | None) -> str:
        return (cell or "").replace("\n", " ").strip()

    header = " | ".join(clean(cell) for cell in table[0])
    separator = " | ".join("---" for _ in table[0])
    body_rows = [" | ".join(clean(cell) for cell in row) for row in table[1:]]
    return "\n".join([header, separator, *body_rows])


def build_documents(uploaded_files: Iterable[io.BytesIO]) -> list[lx.core.data.Document]:
    documents: list[lx.core.data.Document] = []
    for uploaded_file in uploaded_files:
        merged_text, table_count = pdf_to_text_and_tables(uploaded_file)
        if not merged_text.strip() and table_count == 0:
            st.warning(f"{uploaded_file.name}: no text or tables found.")
            continue

        documents.append(
            lx.core.data.Document(text=merged_text, document_id=uploaded_file.name)
        )
    return documents


def run_extraction(
    documents: list[lx.core.data.Document],
    prompt: str,
    api_key: str,
    model_id: str,
    *,
    max_char_buffer: int,
    max_workers: int,
    vertex_params: dict | None = None,
    debug_logs: bool = False,
) -> list[lx.core.data.AnnotatedDocument]:
    extract_kwargs = {
        "text_or_documents": documents,
        "prompt_description": prompt,
        "examples": EXAMPLES,
        "max_char_buffer": max_char_buffer,
        "max_workers": max_workers,
        "prompt_validation_level": lx.prompt_validation.PromptValidationLevel.WARNING,
        "resolver_params": {"suppress_parse_errors": True},
        "debug": debug_logs,
    }

    extract_kwargs["model_id"] = model_id
    extract_kwargs["api_key"] = api_key or None
    if vertex_params and vertex_params.get("vertexai"):
        extract_kwargs["language_model_params"] = vertex_params

    results = lx.extract(**extract_kwargs)

    if isinstance(results, list):
        cleaned = sanitize_extractions(results)
    else:
        cleaned = sanitize_extractions([results])
    return cleaned


def sanitize_extractions(
    adocs: list[lx.core.data.AnnotatedDocument],
) -> list[lx.core.data.AnnotatedDocument]:
    """Drops invalid extractions with null/invalid extraction_text."""
    cleaned: list[lx.core.data.AnnotatedDocument] = []
    for adoc in adocs:
        if not adoc.extractions:
            cleaned.append(adoc)
            continue
        valid = []
        for ext in adoc.extractions:
            if isinstance(ext.extraction_text, (str, int, float)):
                valid.append(ext)
        adoc.extractions = valid
        cleaned.append(adoc)
    return cleaned


def render_visualization(adocs: list[lx.core.data.AnnotatedDocument]) -> None:
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="lx_vis_"))
    jsonl_path = tmpdir / "extraction_results.jsonl"
    lx.io.save_annotated_documents(
        adocs,
        output_dir=tmpdir,
        output_name="extraction_results.jsonl",
        show_progress=False,
    )
    html_content = lx.visualize(jsonl_path)
    html_str = html_content.data if hasattr(html_content, "data") else html_content
    st.subheader("Visualization")
    st.components.v1.html(html_str, height=800, scrolling=True)
    st.caption(f"Visualization data saved at {jsonl_path}")


def render_extractions(adocs: list[lx.core.data.AnnotatedDocument]) -> None:
    for adoc in adocs:
        st.subheader(adoc.document_id)
        if not adoc.extractions:
            st.info("No extractions returned.")
            continue
        for ext in adoc.extractions:
            st.write(
                {
                    "class": ext.extraction_class,
                    "text": ext.extraction_text,
                    "attributes": ext.attributes,
                    "start": getattr(ext.char_interval, "start_pos", None),
                    "end": getattr(ext.char_interval, "end_pos", None),
                }
            )


def main() -> None:
    st.title("LangExtract PDF Ingestion")
    st.caption(
        "Uploads PDFs, extracts text + tables with pdfplumber, and runs LangExtract."
    )

    gemini_api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("LANGEXTRACT_API_KEY", ""),
        type="password",
        help="Stored in LANGEXTRACT_API_KEY or paste here. Leave empty if using Vertex service account auth.",
    )
    gemini_model_id = st.text_input(
        "Gemini Model ID",
        value="gemini-3-flash-preview",
    )
    use_vertex = st.checkbox("Use Vertex AI (service account / ADC)", value=False)
    vertex_project = st.text_input(
        "Vertex Project ID",
        value=os.getenv("VERTEX_PROJECT", ""),
        disabled=not use_vertex,
    )
    vertex_location = st.text_input(
        "Vertex Location",
        value=os.getenv("VERTEX_LOCATION", "us-central1"),
        disabled=not use_vertex,
    )
    max_char_buffer = st.slider(
        "Max characters per chunk",
        min_value=500,
        max_value=8000,
        value=4000,
        step=250,
        help="Larger chunks reduce the number of API calls (faster, less cost) but may reduce recall if too large.",
    )
    max_workers = st.slider(
        "Max parallel workers",
        min_value=1,
        max_value=20,
        value=8,
        help="Higher values speed up multi-chunk processing; ensure your quota supports concurrent calls.",
    )
    debug_logs = st.checkbox(
        "Enable debug logs to terminal",
        value=False,
        help="Passes debug=True to LangExtract to emit verbose logs to the Streamlit terminal.",
    )

    model_id = gemini_model_id
    api_key = gemini_api_key
    prompt = st.text_area("Prompt", value=DEFAULT_PROMPT, height=150)

    uploaded_files = st.file_uploader(
        "Upload one or more PDF files", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Run extraction"):
        if not use_vertex and not api_key:
            st.error("Provide a Gemini API key or enable Vertex AI.")
            return
        if use_vertex and not vertex_project:
            st.error("Provide a Vertex project ID when using Vertex AI.")
            return
        if not uploaded_files:
            st.error("Upload at least one PDF.")
            return

        documents = build_documents(uploaded_files)
        if not documents:
            st.error("No readable PDFs found.")
            return

        with st.spinner("Running LangExtract..."):
            try:
                adocs = run_extraction(
                    documents,
                    prompt,
                    api_key,
                    model_id,
                    vertex_params={
                        "vertexai": use_vertex,
                        "project": vertex_project or None,
                        "location": vertex_location or None,
                    },
                    max_char_buffer=max_char_buffer,
                    max_workers=max_workers,
                    debug_logs=debug_logs,
                )
            except Exception as exc:
                st.error(f"Extraction failed: {exc}")
                return

        st.success("Done")
        render_extractions(adocs)
        render_visualization(adocs)


if __name__ == "__main__":
    main()
