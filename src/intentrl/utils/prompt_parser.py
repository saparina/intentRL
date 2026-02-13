"""
Prompt parser for IntentRL.
Provides basic parsing functions that can be referenced by name in prompt configurations.
"""

import re
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum


class ParseFunction(Enum):
    """Available parsing functions."""
    EXTRACT_SQL_FROM_CODE_BLOCKS = "extract_sql_from_code_blocks"
    EXTRACT_SQL_FROM_XML_ANSWER = "extract_sql_from_xml_answer"
    EXTRACT_SQL_PLAIN = "extract_sql_plain"
    EXTRACT_BOXED_ANSWER = "extract_boxed_answer"
    # Common freeform parser starting from the first "Interpretation 1" header
    EXTRACT_FROM_INTERPRETATION1_ONWARD = "extract_from_interpretation1_onward"
    EXTRACT_INTERPRETATIONS_AND_ANSWERS_FROM_INTERPRETATION1_ONWARD = "extract_interpretations_and_answers_from_interpretation1_onward"
    # New model-specific freeform parsers (robust to extra prose/out-of-tag output)
    EXTRACT_INTERPRETATIONS_AND_SQLS_FREEFORM_LLAMA31 = "extract_interpretations_and_sqls_freeform_llama31"
    EXTRACT_INTERPRETATIONS_AND_SQLS_FREEFORM_GEMMA3 = "extract_interpretations_and_sqls_freeform_gemma3"
    EXTRACT_ANSWERS_FROM_XML_ANSWER = "extract_answers_from_xml_answer"
    SFT_EXTRACT_ANSWERS_FROM_XML_ANSWER = "sft_extract_answers_from_xml_answer"
    SFT_EXTRACT_SQLS_FROM_XML_ANSWER = "sft_extract_sqls_from_xml_answer"
    EXTRACT_INTERPRETATIONS = "extract_interpretations"
    EXTRACT_INTERPRETATIONS_PLAIN = "extract_interpretations_plain"
    EXTRACT_INTERPRETATIONS_INTERP_TAGS = "extract_interpretations_interp_tags"
    EXTRACT_INTERPRETATIONS_AND_SQLS_FROM_XML_ANSWER = "extract_interpretations_and_sqls_from_xml_answer"
    EXTRACT_INTERPRETATIONS_AND_ANSWERS_FROM_XML_ANSWER = "extract_interpretations_and_answers_from_xml_answer"
    EXTRACT_THINK_AND_ANSWER = "extract_think_and_answer"
    EXTRACT_SQL_FROM_MULTIPLE_QUERIES = "extract_sql_from_multiple_queries"
    EXTRACT_NOTHING = "extract_nothing"
    EXTRACT_ANSWER = "extract_answer"
    EXTRACT_CORRECTNESS = "extract_correctness"
    EXTRACT_CLARIFICATION_QUESTION = "extract_clarification_question"
    # MCQ benchmarks
    EXTRACT_MCQ_MMLU_PRO_ANSWER = "extract_mcq_mmlu_pro_answer"


@dataclass
class ParsedResult:
    """Result of parsing a prompt response."""
    content: str
    think_block: Optional[str] = None
    answer_block: Optional[str] = None
    sql_queries: List[str] = None
    interpretations: List[str] = None
    answers: List[str] = None
    success: bool = True
    error_message: Optional[str] = None
    
    def __post_init__(self):
        if self.sql_queries is None:
            self.sql_queries = []
        if self.interpretations is None:
            self.interpretations = []
        if self.answers is None:
            self.answers = []


class PromptParser:
    """Simple parser that provides basic parsing functions."""
    
    def __init__(self):
        # Map function names to actual parsing functions
        self.parse_functions = {
            ParseFunction.EXTRACT_SQL_FROM_CODE_BLOCKS: self._extract_sql_from_code_blocks,
            ParseFunction.EXTRACT_SQL_FROM_XML_ANSWER: self._extract_sql_from_xml_answer,
            ParseFunction.EXTRACT_BOXED_ANSWER: self._extract_boxed_answer,
            ParseFunction.EXTRACT_FROM_INTERPRETATION1_ONWARD: self._extract_from_interpretation1_onward,
            ParseFunction.EXTRACT_INTERPRETATIONS_AND_ANSWERS_FROM_INTERPRETATION1_ONWARD: self._extract_interpretations_and_answers_from_interpretation1_onward,
            # New model-specific freeform parsers
            ParseFunction.EXTRACT_INTERPRETATIONS_AND_SQLS_FREEFORM_LLAMA31: self._extract_interpretations_and_sqls_freeform_llama31,
            ParseFunction.EXTRACT_INTERPRETATIONS_AND_SQLS_FREEFORM_GEMMA3: self._extract_interpretations_and_sqls_freeform_gemma3,
            ParseFunction.EXTRACT_ANSWERS_FROM_XML_ANSWER: self._extract_answers_from_xml_answer,
            ParseFunction.SFT_EXTRACT_ANSWERS_FROM_XML_ANSWER: self._extract_answers_from_xml_answer,
            ParseFunction.SFT_EXTRACT_SQLS_FROM_XML_ANSWER: self._sft_extract_sqls_from_xml_answer,
            ParseFunction.EXTRACT_INTERPRETATIONS: self._extract_interpretations,
            ParseFunction.EXTRACT_INTERPRETATIONS_PLAIN: self._extract_interpretations_plain,
            ParseFunction.EXTRACT_INTERPRETATIONS_INTERP_TAGS: self._extract_interpretations_interp_tags,
            ParseFunction.EXTRACT_INTERPRETATIONS_AND_SQLS_FROM_XML_ANSWER: self._extract_interpretations_and_sqls_from_xml_answer,
            ParseFunction.EXTRACT_INTERPRETATIONS_AND_ANSWERS_FROM_XML_ANSWER: self._extract_interpretations_and_answers_from_xml_answer,
            ParseFunction.EXTRACT_THINK_AND_ANSWER: self._extract_think_and_answer,
            ParseFunction.EXTRACT_SQL_FROM_MULTIPLE_QUERIES: self._extract_sql_from_multiple_queries,
            ParseFunction.EXTRACT_NOTHING: self._extract_nothing,
            ParseFunction.EXTRACT_SQL_PLAIN: self._extract_sql_plain,
            ParseFunction.EXTRACT_ANSWER: self._extract_answer,
            ParseFunction.EXTRACT_CORRECTNESS: self._extract_correctness,
            ParseFunction.EXTRACT_CLARIFICATION_QUESTION: self._extract_clarification_question,
            ParseFunction.EXTRACT_MCQ_MMLU_PRO_ANSWER: self._extract_mcq_mmlu_pro_answer,
        }
    
    def parse_response(self, response: str, parse_function: Union[str, ParseFunction]) -> ParsedResult:
        """
        Parse a response using the specified parsing function.
        
        Args:
            response: The response text to parse
            parse_function: The parsing function to use (string or ParseFunction enum)
            
        Returns:
            ParsedResult object containing parsed content
        """
        if isinstance(parse_function, str):
            try:
                parse_function = ParseFunction(parse_function)
            except ValueError:
                return ParsedResult(
                    content=response,
                    success=False,
                    error_message=f"Unknown parse function: {parse_function}"
                )
        
        if parse_function not in self.parse_functions:
            return ParsedResult(
                content=response,
                success=False,
                error_message=f"No parser available for function: {parse_function}"
            )
        
        try:
            return self.parse_functions[parse_function](response)
        except Exception as e:
            return ParsedResult(
                content=response,
                success=False,
                error_message=f"Error parsing response: {str(e)}"
            )
    
    def _extract_sql_from_code_blocks(self, response: str) -> ParsedResult:
        """Extract SQL from ```sql code blocks in the response."""
        sql_blocks = re.findall(r'```sql\s*([\s\S]*?)```', response)
        sql_queries = [block.strip() for block in sql_blocks if block.strip()]
        
        return ParsedResult(
            content=response,
            sql_queries=sql_queries
        )

    def _extract_interpretations_and_answers_from_interpretation1_onward(self, response: str) -> ParsedResult:
        """
        AbgCoQA-style parser:
        - Locate the first "Interpretation 1" header (tolerates bold markers and misspelling "Interpreation").
        - Consider everything from that header onward as the answer region.
        - Extract interpretations: the text on each header line after the label.
        - Extract answers: the consecutive non-empty lines after each header up to the next header,
          with code blocks removed and whitespace condensed into a single line per interpretation.
        - Ignores SQL entirely (no sql_queries extraction).
        """
        text = response or ""
        # Find the start of the first interpretation
        interp1_pattern = re.compile(
            r'(?im)(?:\*\*|__)?\s*(?:Interpretation|Interpreation)\s*1\s*(?:\([^)]+\))?\s*[:\-\.]?\s*(?:\*\*|__)?'
        )
        m = interp1_pattern.search(text)
        if not m:
            return ParsedResult(content=response, interpretations=[], answers=[], sql_queries=[])
        scoped = text[m.start():]

        # Remove fenced code blocks from the scoped text to keep answers clean
        scoped_no_code = re.sub(r'```[\s\S]*?```', '', scoped)

        # Iterate line-by-line, grouping answers under each Interpretation header
        lines = [ln.rstrip() for ln in scoped_no_code.splitlines()]
        header_regex = re.compile(
            r'^\s*(?:\*\*|__)?\s*(?:Interpretation|Interpreation)\s*\d*\s*[:\-\.]?\s*(?:\*\*|__)?\s*(.*)$',
            flags=re.IGNORECASE
        )

        interpretations: List[str] = []
        answers: List[str] = []
        collecting = False
        current_answer_lines: List[str] = []

        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            hm = header_regex.match(line)
            if hm:
                # Flush previous answer if any
                if collecting and current_answer_lines:
                    condensed = re.sub(r'\s+', ' ', ' '.join(current_answer_lines)).strip()
                    answers.append(condensed)
                    current_answer_lines = []
                # Start new interpretation
                header_tail = (hm.group(1) or "").strip()
                header_tail = re.sub(r'^\s*[-:.\s]+', '', header_tail).strip()
                interpretations.append(header_tail)
                collecting = True
                continue
            # Non-header line contributes to the current answer block if collecting
            if collecting:
                current_answer_lines.append(line)

        # Flush tail block
        if collecting:
            condensed = re.sub(r'\s+', ' ', ' '.join(current_answer_lines)).strip()
            answers.append(condensed)

        # Normalize "Answer:" prefixes at the beginning of each answer
        cleaned_answers: List[str] = []
        for ans in answers:
            cleaned = re.sub(r'^(?:\*\*|__)?\s*Answer\s*\d*\s*[:\-\.]?\s*(?:\*\*|__)?\s*', '', ans, flags=re.IGNORECASE)
            cleaned_answers.append(cleaned.strip())

        return ParsedResult(
            content=response,
            think_block=None,
            answer_block=scoped,
            interpretations=interpretations,
            answers=cleaned_answers,
            sql_queries=[]
        )

    def _extract_from_interpretation1_onward(self, response: str) -> ParsedResult:
        """
        Common parser for freeform outputs:
        - Find the first occurrence of an Interpretation 1 header (robust to bold markers and minor typos)
        - Consider everything from that point onward as the answer region
        - Extract:
          * interpretations: header content after "Interpretation N:"
          * answers: the text between each Interpretation header and the next header, excluding code blocks
          * sql_queries: from fenced ```sql blocks in that region (split by semicolons, filter SQL-like)
        If no Interpretation 1 header is found, returns empty lists.
        """
        text = (response or "")
        # Match either "Interpretation" or common misspelling "Interpreation"
        interp1_pattern = re.compile(
            r'(?im)(?:\*\*|__)?\s*(?:Interpretation|Interpreation)\s*1\s*(?:\([^)]+\))?\s*[:\-\.]?\s*(?:\*\*|__)?'
        )
        m = interp1_pattern.search(text)
        if not m:
            return ParsedResult(content=response, interpretations=[], answers=[], sql_queries=[])
        scoped = text[m.start():]

        # Extract Interpretation headers and their spans
        header_regex = re.compile(
            r'(?im)^\s*(?:\*\*|__)?\s*(?:Interpretation|Interpreation)\s*(\d+)\s*(?:\([^)]+\))?\s*[:\-\.]?\s*(?:\*\*|__)?\s*(.*)$'
        )
        headers = []
        for match in header_regex.finditer(scoped):
            # match.start() of the header within scoped
            headers.append((match.start(), match.end(), match.group(1), match.group(2).strip()))
        # If only one header, its block runs to end of text
        blocks = []
        for i, (s, e, num, rest) in enumerate(headers):
            start = e
            end = headers[i + 1][0] if i + 1 < len(headers) else len(scoped)
            blocks.append((num, rest, scoped[start:end]))

        interpretations: List[str] = []
        sql_queries: List[str] = []

        # Process each interpretation block:
        # - Keep header tail as interpretation text
        # - Extract ONLY the first SQL statement from ```sql fenced blocks in that block
        for num, header_tail, region in blocks:
            # Interpretation text = header tail (content on the header line after the label)
            clean_interp = re.sub(r'^\s*[-:.\s]+', '', header_tail).strip()
            interpretations.append(clean_interp)

            # Find first fenced ```sql block and take its first SQL-looking statement
            first_sql = ""
            code_blocks = re.findall(r'```sql\s*([\s\S]*?)```', region, flags=re.IGNORECASE)
            for block in code_blocks:
                lines: List[str] = []
                for raw in block.splitlines():
                    if re.match(r'^\s*```', raw):
                        continue
                    if re.match(r'^\s*(\*\*|__)?\s*(?:Interpretation|Interpreation)\b', raw, flags=re.IGNORECASE):
                        continue
                    if re.match(r'^\s*--', raw):
                        continue
                    lines.append(raw)
                joined = "\n".join(lines).strip()
                if not joined:
                    continue
                parts = [p.strip() for p in joined.split(';') if p.strip()]
                for p in parts:
                    candidate = p.strip('`').strip()
                    if re.match(r'(?is)^\s*(WITH|SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b', candidate):
                        first_sql = candidate
                        break
                if first_sql:
                    break
            # Keep alignment with interpretations: add empty string if no fenced SQL found
            sql_queries.append(first_sql)

        return ParsedResult(
            content=response,
            think_block=None,
            answer_block=scoped,
            interpretations=interpretations,
            answers=[],
            sql_queries=sql_queries
        )

    def _extract_interpretations_and_sqls_freeform_core(self, response: str) -> ParsedResult:
        """
        Robust extractor for models that produce freeform prose with:
        - Interpretation headers like "**Interpretation 1:** ..." (bold optional).
        - SQL queries in fenced ```sql blocks, possibly with multiple queries.
        - Optional inline comment headers inside code blocks like: "-- Interpretation 2".
        Extraction SCOPE:
        - First, extract only the content inside <answer>...</answer>.
        - If no <answer> block exists, return empty interpretations and sql_queries.
        - If present, run interpretation + SQL extraction on the answer-only text.
        """
        response = response or ""
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)
        think_block = think_match.group(1).strip() if think_match else None
        answer_block = answer_match.group(1).strip() if answer_match else None

        # Scope to <answer> only; if missing, return empty
        if not answer_block:
            return ParsedResult(
                content=response,
                think_block=think_block,
                answer_block=None,
                interpretations=[],
                sql_queries=[]
            )

        text = answer_block

        interpretations: List[str] = []
        sql_queries: List[str] = []

        # 1) Extract Interpretation headers (single-line, keep only the header content)
        #    Accept variants with/without bold, with optional numbering and optional "(...)" qualifier.
        interp_header_regex = re.compile(
            r'(?im)^\s*(?:\*\*|__)?\s*Interpretation\s*\d*\s*(?:\([^)]+\))?\s*[:\-\.]?\s*(?:\*\*|__)?\s*(.*)$'
        )
        for m in interp_header_regex.finditer(text):
            header_text = (m.group(1) or "").strip()
            # Clean common trailing punctuation-only artifacts
            header_text = re.sub(r'^\s*[-:.\s]+', '', header_text).strip()
            if header_text:
                interpretations.append(header_text)
            else:
                # If nothing after the header, still record an empty slot to preserve count
                interpretations.append("")

        # 2) Extract SQL from fenced code blocks
        code_blocks = re.findall(r'```sql\s*([\s\S]*?)```', text, flags=re.IGNORECASE)
        def split_sql_statements(block: str) -> List[str]:
            """Split a block into individual SQL statements, handling comments and semicolons."""
            # Normalize line endings
            lines = block.splitlines()
            # Some blocks may include inline "Interpretation" comment headers
            # We'll segment the block by these headers to avoid mixing statements across interpretations.
            segments: List[List[str]] = []
            current: List[str] = []
            comment_header = re.compile(r'(?im)^\s*--\s*Interpretation\b')
            for raw in lines:
                # Skip stray XML tags inside code blocks
                if raw.strip().lower() in {"</answer>", "</think>"}:
                    continue
                if comment_header.match(raw):
                    # Start a new segment
                    if current:
                        segments.append(current)
                        current = []
                    # Do not include the comment line itself
                    continue
                # Keep non-comment lines; drop pure SQL single-line comments
                if re.match(r'^\s*--', raw):
                    continue
                current.append(raw)
            if current:
                segments.append(current)

            statements: List[str] = []
            # Process each segment into statements
            for seg in segments if segments else [lines]:
                buf = []
                for line in seg:
                    buf.append(line)
                joined = "\n".join(buf).strip()
                if not joined:
                    continue
                # Split by semicolons, but keep SELECT/WITH/INSERT/UPDATE/DELETE/CREATE/DROP/ALTER only
                parts = [p.strip() for p in re.split(r';', joined) if p.strip()]
                for p in parts:
                    # Remove leading/trailing fence remnants/backticks or stray markdown
                    p = p.strip('`').strip()
                    # Keep if it looks like an SQL statement
                    if re.match(r'(?is)^\s*(WITH|SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b', p):
                        statements.append(p)
            return statements

        for block in code_blocks:
            block = block.strip()
            if not block:
                continue
            sqls = split_sql_statements(block)
            sql_queries.extend(sqls)

        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=answer_block,
            interpretations=interpretations,
            sql_queries=sql_queries
        )

        # Note: We intentionally do not attempt to map each interpretation to a specific SQL,
        # because downstream currently consumes flat lists.

    def _extract_interpretations_and_sqls_freeform_llama31(self, response: str) -> ParsedResult:
        """Wrapper for Llama 3.1-style freeform outputs."""
        response = response or ""
        # Prefer scoped-to-<answer> behavior; if absent, fall back to parsing the whole response,
        # starting from "Interpretations:" when available.
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)
        think_block = think_match.group(1).strip() if think_match else None
        answer_block = answer_match.group(1).strip() if answer_match else None

        if answer_block:
            # Delegate to core on the original response (core will scope to answer)
            return self._extract_interpretations_and_sqls_freeform_core(response)

        # Fallback: no <answer> → parse from global text
        # Heuristic: if there is an "Interpretations:" marker, start after it
        text = response
        m = re.search(r'(?i)interpretations\s*:\s*', text)
        if m:
            text = text[m.end():]

        # Remove stray XML tag closers to reduce noise
        text = re.sub(r'</answer>\s*', '\n', text, flags=re.IGNORECASE)
        text = re.sub(r'</think>\s*', '\n', text, flags=re.IGNORECASE)

        interpretations: List[str] = []
        sql_queries: List[str] = []

        # Interpretation headers
        interp_header_regex = re.compile(
            r'(?im)^\s*(?:\*\*|__)?\s*Interpretation\s*\d*\s*(?:\([^)]+\))?\s*[:\-\.]?\s*(?:\*\*|__)?\s*(.*)$'
        )
        for m in interp_header_regex.finditer(text):
            header_text = (m.group(1) or "").strip()
            header_text = re.sub(r'^\s*[-:.\s]+', '', header_text).strip()
            interpretations.append(header_text)

        # Helper to process a code block content into SQL statements
        def split_sql_statements(block: str) -> List[str]:
            lines = block.splitlines()
            filtered: List[str] = []
            for raw in lines:
                # Drop markdown or interpretation headings that leaked into code blocks
                if re.match(r'^\s*(\*\*|__)?\s*Interpretation\b', raw, flags=re.IGNORECASE):
                    continue
                if re.match(r'^\s*```', raw):
                    continue
                if raw.strip().lower() in {"</answer>", "</think>"}:
                    continue
                # Drop pure SQL single-line comments
                if re.match(r'^\s*--', raw):
                    continue
                filtered.append(raw)
            joined = "\n".join(filtered).strip()
            if not joined:
                return []
            parts = [p.strip() for p in re.split(r';', joined) if p.strip()]
            statements: List[str] = []
            for p in parts:
                p = p.strip('`').strip()
                if re.match(r'(?is)^\s*(WITH|SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b', p):
                    statements.append(p)
            return statements

        # 1) Prefer fenced sql blocks
        code_blocks_sql = re.findall(r'```sql\s*([\s\S]*?)```', text, flags=re.IGNORECASE)
        for block in code_blocks_sql:
            sql_queries.extend(split_sql_statements(block))

        # 2) If none or insufficient, also consider generic fenced blocks
        if not sql_queries:
            code_blocks_any = re.findall(r'```+\s*([\s\S]*?)```+', text)
            for block in code_blocks_any:
                sql_queries.extend(split_sql_statements(block))

        # 3) As a last resort, scan free text for SQL-like statements outside fences
        if not sql_queries:
            free_sqls = re.findall(r'(?:WITH|SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b[\s\S]*?(?:;|$)', text, flags=re.IGNORECASE)
            for stmt in free_sqls:
                s = stmt.strip().strip('`').strip()
                if s.endswith(';'):
                    s = s[:-1].strip()
                if s:
                    sql_queries.append(s)

        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=None,
            interpretations=interpretations,
            sql_queries=sql_queries
        )

    def _extract_interpretations_and_sqls_freeform_gemma3(self, response: str) -> ParsedResult:
        """Wrapper for Gemma 3-style freeform outputs."""
        return self._extract_interpretations_and_sqls_freeform_core(response)

    def _extract_sql_plain(self, response: str) -> ParsedResult:
        """Extract SQL from the response."""
        statements = []
        # Strip initial "assistant\n\n" if present
        response = response.replace("SQL query(s):", "")
        response = response.strip()
        if response.lower().startswith("assistant\n\n"):
            response = response[len("assistant\n\n"):].strip()
        
        # Extract code blocks within triple backticks
        pattern = r"```(?:\w+)?\s+(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        
        if matches:
            statements = matches  # Directly use the matches list
        else:
            statements = [response]  # Use the whole input if no code blocks are found

        new_statements = []
        for code in statements:
            if "\n\n" in code or ";" in code:
                # Split on newlines or semicolons
                split = re.split(r';|\n\n', code)
                new_statements += [
                    x.strip() for x in split 
                    if x.strip() and (x.strip().lower().startswith("select") or x.strip().lower().startswith("with"))
                ]
        if new_statements:
            statements = new_statements
        
        if not statements and (response.strip().lower().startswith("select") or response.strip().lower().startswith("with")):
            statements = [response.strip()]

        if not statements:
            print(f'Something wrong: {response}')
            statements = []
        
        # Final cleanup
        new_statements = [stat.replace("\\", "") for stat in statements]
        statements = new_statements

        return ParsedResult(
            content=response,
            sql_queries=statements
        )

    def _extract_sql_from_xml_answer(self, response: str) -> ParsedResult:
        """Extract SQL from <answer> blocks, with fallback to code blocks."""
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)
        
        # Support missing opening <think> with only a closing </think>
        if think_match:
            think_block = think_match.group(1).strip()
        else:
            closing_idx = response.find("</think>")
            think_block = response[:closing_idx].strip() if closing_idx != -1 else None
        
        answer_block = answer_match.group(1).strip() if answer_match else None
        
        sql_queries = []
        if answer_block:
            # Look for SQL code blocks first
            sql_blocks = re.findall(r'```sql\s*([\s\S]*?)```', answer_block)
            if sql_blocks:
                sql_queries = [block.strip() for block in sql_blocks if block.strip()]
            else:
                # Fallback: extract SQL from the answer block
                sql = answer_block.strip()
                if sql:
                    sql_queries = [sql]
        
        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=answer_block,
            sql_queries=sql_queries
        )

    def _extract_answers_from_xml_answer(self, response: str) -> ParsedResult:
        """Extract multiple plain answers from the <answer> block.

        Supports lines formatted like "**Answer 1:** foo" or "Answer: bar" and
        also collects multi-line answers until the next "Answer" header.
        """
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)

        # Support missing opening <think> with only a closing </think>
        if think_match:
            think_block = think_match.group(1).strip()
        else:
            closing_idx = response.find("</think>")
            think_block = response[:closing_idx].strip() if closing_idx != -1 else None

        answer_block = answer_match.group(1).strip() if answer_match else None

        answers: List[str] = []
        if answer_block:
            # Iterate through lines, grouping by "Answer" headers
            lines = [line.rstrip() for line in answer_block.split('\n')]
            header_regex = re.compile(r'^\s*(?:\*\*|__)?\s*Answer\s*\d*\s*[:\-\.]?\s*(?:\*\*|__)?\s*', flags=re.IGNORECASE)
            bullet_regex = re.compile(r'^\s*(?:\d+[\.\)]|[-*•])\s*')

            current_answer_lines: List[str] = []
            collecting = False

            for raw_line in lines:
                line = raw_line.strip()
                if not line:
                    # Skip empty lines; preserve spacing within an answer via joining with spaces later
                    continue

                if header_regex.match(line):
                    # Flush previous answer if present
                    if collecting and current_answer_lines:
                        condensed = re.sub(r'\s+', ' ', ' '.join(current_answer_lines)).strip()
                        if condensed:
                            answers.append(condensed)
                        current_answer_lines = []

                    # Start new answer, using content after the header
                    content_after_header = header_regex.sub('', line).strip()
                    if content_after_header:
                        content_after_header = bullet_regex.sub('', content_after_header).strip()
                        if content_after_header:
                            current_answer_lines.append(content_after_header)
                    collecting = True
                    continue

                # Non-header line: treat as part of current answer, or start a new one
                content_line = bullet_regex.sub('', line).strip()
                if not content_line:
                    continue
                if not collecting:
                    collecting = True
                current_answer_lines.append(content_line)

            # Flush tail answer if accumulated
            if collecting and current_answer_lines:
                condensed = re.sub(r'\s+', ' ', ' '.join(current_answer_lines)).strip()
                if condensed:
                    answers.append(condensed)

        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=answer_block,
            answers=answers,
        )

    def _sft_extract_sqls_from_xml_answer(self, response: str) -> ParsedResult:
        """Extract SQL queries from <answer> for SFT text2sql prompts.

        Supports either fenced ```sql blocks or plain SQL lines inside <answer>.
        Returns sql_queries as a list, preserving multiple queries when present.
        """
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)

        # Support missing opening <think>
        if think_match:
            think_block = think_match.group(1).strip()
        else:
            closing_idx = response.find("</think>")
            think_block = response[:closing_idx].strip() if closing_idx != -1 else None

        answer_block = answer_match.group(1).strip() if answer_match else None

        sql_queries: List[str] = []
        if answer_block:
            # Prefer explicit fenced sql blocks
            sql_blocks = re.findall(r'```sql\s*([\s\S]*?)```', answer_block)
            if sql_blocks:
                for block in sql_blocks:
                    block = block.strip()
                    if not block:
                        continue
                    # Split on semicolons; keep non-empty
                    parts = [p.strip() for p in block.split(';') if p.strip()]
                    sql_queries.extend(parts if parts else [block])
            else:
                # Fallback: detect SQL-like statements linearly
                pattern = r'(?:WITH|SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b[\s\S]*?(?:;|$)'
                matches = re.findall(pattern, answer_block, flags=re.IGNORECASE)
                for m in matches:
                    sql = m.strip()
                    if sql.endswith(';'):
                        sql = sql[:-1].strip()
                    if sql:
                        sql_queries.append(sql)

        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=answer_block,
            sql_queries=sql_queries,
        )
    
    def _extract_interpretations(self, response: str) -> ParsedResult:
        """Extract think/answer blocks and interpretations."""
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)
        
        # Support missing opening <think> with only a closing </think>
        if think_match:
            think_block = think_match.group(1).strip()
        else:
            closing_idx = response.find("</think>")
            think_block = response[:closing_idx].strip() if closing_idx != -1 else None
        
        answer_block = answer_match.group(1).strip() if answer_match else None
        
        interpretations = []
        if answer_block:
            lines = [line.strip() for line in answer_block.split('\n') if line.strip()]
            for line in lines:
                original_line = line
                # Remove leading bracketed labels like [Interpretation 1], [1], etc.
                line = re.sub(r'^\s*\[[^\]]+\]\s*', '', line)
                # Remove leading textual labels like "Interpretation 1:" or "Interpretation:"
                line = re.sub(r'^\s*Interpretation\s*\d*[:\-]?\s*', '', line, flags=re.IGNORECASE)
                # Remove common list/bullet prefixes: 1. / 1) / - / * / •
                line = re.sub(r'^\s*(?:\d+[\.\)]|[-*•])\s*', '', line)
                # Final cleanup
                line = line.strip()
                if line:
                    interpretations.append(line)
        
        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=answer_block,
            interpretations=interpretations
        )

    def _extract_interpretations_plain(self, response: str) -> ParsedResult:
        """Extract just the interpretations."""
        answer_block = response.strip()
        
        interpretations = []
        if answer_block:
            lines = [line.strip() for line in answer_block.split('\n') if line.strip()]
            for line in lines:
                original_line = line
                # Remove leading bracketed labels like [Interpretation 1], [1], etc.
                line = re.sub(r'^\s*\[[^\]]+\]\s*', '', line)
                # Remove leading textual labels like "Interpretation 1:" or "Interpretation:"
                line = re.sub(r'^\s*Interpretation\s*\d*[:\-]?\s*', '', line, flags=re.IGNORECASE)
                # Remove common list/bullet prefixes: 1. / 1) / - / * / •
                line = re.sub(r'^\s*(?:\d+[\.\)]|[-*•])\s*', '', line)
                # Final cleanup
                line = line.strip()
                if line:
                    interpretations.append(line)
        
        return ParsedResult(
            content=response,
            interpretations=interpretations
        )

    def _extract_interpretations_interp_tags(self, response: str) -> ParsedResult:
        """Extract interpretations from <interpretations>...</interpretations> block.

        This parser scans the entire response for an <interpretations> block and
        returns each non-empty line inside it as a cleaned interpretation. It
        strips common prefixes like numeric/bullet lists and labels such as
        "[Interpretation 1]" or "Interpretation:".
        """
        match = re.search(r'<interpretations>([\s\S]*?)</interpretations>', response, flags=re.IGNORECASE)
        block = match.group(1).strip() if match else ''

        interpretations: List[str] = []
        if block:
            lines = [line.strip() for line in block.split('\n') if line.strip()]
            for line in lines:
                # Remove leading bracketed labels like [Interpretation 1], [1], etc.
                line = re.sub(r'^\s*\[[^\]]+\]\s*', '', line)
                # Remove leading textual labels like "Interpretation 1:" or "Interpretation:"
                line = re.sub(r'^\s*Interpretation\s*\d*[:\-]?\s*', '', line, flags=re.IGNORECASE)
                # Remove common list/bullet prefixes: 1. / 1) / - / * / •
                line = re.sub(r'^\s*(?:\d+[\.\)]|[-*•])\s*', '', line)
                line = line.strip()
                if line:
                    interpretations.append(line)

        return ParsedResult(
            content=response,
            interpretations=interpretations
        )

    def _extract_interpretations_and_sqls_from_xml_answer(self, response: str) -> ParsedResult:
        """Extract both interpretations and SQL queries from <answer> blocks.
        
        This parser combines the functionality of _extract_interpretations and 
        _extract_sql_from_xml_answer to extract both interpretations and SQL queries
        from XML answer blocks. It looks for <think> and <answer> blocks, then
        extracts interpretations from the answer block content and SQL queries
        from SQL code blocks within the answer.
        """
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)
        
        # Support missing opening <think> with only a closing </think>
        if think_match:
            think_block = think_match.group(1).strip()
        else:
            closing_idx = response.find("</think>")
            think_block = response[:closing_idx].strip() if closing_idx != -1 else None
        
        answer_block = answer_match.group(1).strip() if answer_match else None
        
        interpretations = []
        sql_queries = []
        
        if answer_block:
            # Remove code blocks from the answer when extracting interpretations
            has_code_blocks = bool(re.search(r'```', answer_block))
            answer_without_code = re.sub(r'```[\s\S]*?```', '', answer_block)
            # If there are no fenced code blocks, but raw SQL appears, truncate from first SQL line
            if not has_code_blocks:
                m = re.search(r'(?im)^\s*(SELECT|WITH|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b', answer_without_code)
                if m:
                    answer_without_code = answer_without_code[:m.start()]
            # Extract interpretations from the non-code portion
            lines = [line.strip() for line in answer_without_code.split('\n') if line.strip()]
            header_regex = r'^\s*(?:\*\*|__)?\s*Interpretation\s*\d*\s*[:\-\.]?\s*(?:\*\*|__)?\s*'
            for original_line in lines:
                # Only accept lines that look like Interpretation headers
                if not re.match(header_regex, original_line, flags=re.IGNORECASE):
                    continue
                # Clean the header and keep the content after it
                line = re.sub(header_regex, '', original_line, flags=re.IGNORECASE)
                # Final cleanup
                line = line.strip()
                if line:
                    interpretations.append(line)
            
            # Extract SQL queries from the answer block
            # Look for SQL code blocks first
            sql_blocks = re.findall(r'```sql\s*([\s\S]*?)```', answer_block)
            if sql_blocks:
                sql_queries = [block.strip() for block in sql_blocks if block.strip()]
            else:
                # Fallback: check if the answer block contains SQL-like content
                # Look for SQL statements that start with SELECT, INSERT, UPDATE, DELETE, CREATE, DROP, ALTER
                sql_pattern = r'(?:SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\s+.*?(?:;|$)'
                matches = re.findall(sql_pattern, answer_block, re.IGNORECASE | re.DOTALL)
                for match in matches:
                    # Clean up the match
                    sql = match.strip()
                    if sql.endswith(';'):
                        sql = sql[:-1].strip()
                    if sql:
                        sql_queries.append(sql)
        
        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=answer_block,
            interpretations=interpretations,
            sql_queries=sql_queries
        )
    
    def _extract_think_and_answer(self, response: str) -> ParsedResult:
        """Extract think and answer blocks only."""
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)
        
        # Support missing opening <think> with only a closing </think>
        if think_match:
            think_block = think_match.group(1).strip()
        else:
            closing_idx = response.find("</think>")
            think_block = response[:closing_idx].strip() if closing_idx != -1 else None
        
        answer_block = answer_match.group(1).strip() if answer_match else None
        
        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=answer_block
        )
    
    def _extract_sql_from_multiple_queries(self, response: str) -> ParsedResult:
        """Extract multiple SQL queries from responses with comments and multiple queries."""
        sql_queries = []
        
        # Find all SQL code blocks and process each one separately
        sql_blocks = re.findall(r'```sql\s*([\s\S]*?)```', response)
        if sql_blocks:
            for block in sql_blocks:
                block = block.strip()
                if block:
                    # Remove comment lines (lines starting with --)
                    lines = []
                    for line in block.split('\n'):
                        line = line.strip()
                        if line and not line.startswith('--'):
                            lines.append(line)
                    
                    if lines:
                        # Join the non-comment lines back together
                        clean_sql = '\n'.join(lines)
                        if clean_sql:
                            # Split by semicolon to separate multiple SQL statements if they exist
                            statements = [stmt.strip() for stmt in clean_sql.split(';') if stmt.strip()]
                            sql_queries.extend(statements)
        
        # If no code blocks found, try to extract from the response directly
        if not sql_queries:
            # Look for SQL statements that start with SELECT, INSERT, UPDATE, DELETE, CREATE, DROP, ALTER
            sql_pattern = r'(?:SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\s+.*?(?:;|$)'
            matches = re.findall(sql_pattern, response, re.IGNORECASE | re.DOTALL)
            for match in matches:
                # Clean up the match
                sql = match.strip()
                if sql.endswith(';'):
                    sql = sql[:-1].strip()
                if sql:
                    sql_queries.append(sql)
        
        return ParsedResult(
            content=response,
            sql_queries=sql_queries
        )
    
    def _extract_nothing(self, response: str) -> ParsedResult:
        """Extract nothing, just return the content."""
        return ParsedResult(content=response)
    
    def _extract_answer(self, response: str) -> ParsedResult:
        """Extract the plain answer text, prioritizing <answer> block if present."""
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)
        answer_block = answer_match.group(1).strip() if answer_match else response.strip()
        return ParsedResult(content=response, answer_block=answer_block)

    def _extract_boxed_answer(self, response: str) -> ParsedResult:
        """Extract a final answer from `Answer: \\boxed{...}`.

        - Prefer content inside <answer>...</answer> if present; otherwise use full text.
        - Find the LAST occurrence of `Answer: \\boxed{...}`.
        - Return the unboxed payload in `answers` (normalized for simple MCQ letters).
        """
        text = response or ""
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', text)
        scoped = answer_match.group(1).strip() if answer_match else text

        # Regex tolerates minor spacing variants like "Answer : \\boxed { A }"
        pattern = r"Answer\s*:\s*\\boxed\s*\{\s*([^}]+?)\s*\}"
        matches = re.findall(pattern, scoped, flags=re.IGNORECASE)

        if not matches:
            # No boxed answer found; return empty but successful result
            return ParsedResult(content=response, answer_block="", answers=[])

        raw_payload = matches[-1].strip()

        # Normalize simple MCQ letters while leaving more complex math as-is.
        cleaned = raw_payload
        m = re.match(r"^\(?\s*([A-Za-z])\s*\)?$", raw_payload)
        if m:
            cleaned = m.group(1).upper()

        return ParsedResult(
            content=response,
            answer_block=cleaned,
            answers=[cleaned],
        )

    def _extract_interpretations_and_answers_from_xml_answer(self, response: str) -> ParsedResult:
        """Extract interpretations and their corresponding one-line answers from <answer> block.

        - Interpretations: lines starting with an Interpretation header (bold/italic tolerated)
        - Answers: the immediate following non-empty line(s) up to the next Interpretation header
                   are condensed into a single line by normalizing whitespace.
        """
        think_match = re.search(r'<think>([\s\S]*?)</think>', response)
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)

        # Support missing opening <think> with only a closing </think>
        if think_match:
            think_block = think_match.group(1).strip()
        else:
            closing_idx = response.find("</think>")
            think_block = response[:closing_idx].strip() if closing_idx != -1 else None

        answer_block = answer_match.group(1).strip() if answer_match else None

        interpretations: List[str] = []
        answers: List[str] = []

        if answer_block:
            # Split into lines and iterate, grouping by Interpretation headers
            lines = [line.rstrip() for line in answer_block.split('\n')]
            header_regex = re.compile(r'^\s*(?:\*\*|__)?\s*Interpretation\s*\d*\s*[:\-\.]?\s*(?:\*\*|__)?\s*', flags=re.IGNORECASE)

            current_answer_lines: List[str] = []
            expecting_answer = False

            for raw_line in lines:
                line = raw_line.strip()
                if not line:
                    # Preserve paragraph breaks inside an answer as spaces; skip empty line tokens
                    continue

                if header_regex.match(line):
                    # Flush previous interpretation's answer if present
                    if expecting_answer:
                        # Condense accumulated lines into single string
                        condensed = re.sub(r'\s+', ' ', ' '.join(current_answer_lines)).strip()
                        answers.append(condensed)
                        current_answer_lines = []
                        expecting_answer = False

                    # Start a new interpretation
                    interp_text = header_regex.sub('', line).strip()
                    if interp_text:
                        interpretations.append(interp_text)
                        expecting_answer = True
                    else:
                        # If header has no content, still mark expecting answer for this slot
                        interpretations.append('')
                        expecting_answer = True
                    continue

                # Non-header line
                if expecting_answer:
                    current_answer_lines.append(line)
                else:
                    # Ignore stray text outside interpretation groups
                    continue

            # Flush tail answer if we were collecting
            if expecting_answer:
                condensed = re.sub(r'\s+', ' ', ' '.join(current_answer_lines)).strip()
                answers.append(condensed)

        # Remove "Answer:" or "Answer n:" or "Answer for interpretation n:" (where n is any digits) from the start of each answer string
        cleaned_answers = []
        for answer in answers:
            cleaned = answer
            use_legacy_code = False
            if use_legacy_code:
                cleaned = re.sub(r'^\s*\[Answer\s+for\s+interpretation\s+\d+\]\s*', '', cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r'^\s*\[Answer\s+\d+\]\s*', '', cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r'^Answer\s*\d*\s*:\s*', '', cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r'^Answer for interpretation\s*\d*\s*:\s*', '', cleaned, flags=re.IGNORECASE)
            else:
                cleaned = re.sub(r'^\s*\[Answer\s+for\s+interpretation\s+\d+\]\s*', '', cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r'^\s*\[Answer\s+\d+\]\s*', '', cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r'^\s*(?:\*\*|__)?\s*Answer\s+for\s+interpretation\s+\d+\s*(?:\*\*|__)?\s*:?\s*', '', cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r'^\s*(?:\*\*|__)?\s*Answer\s+\d+\s*(?:\*\*|__)?\s*:?\s*', '', cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r'^\s*(?:\*\*|__)?\s*Answer\s*(?:\*\*|__)?\s*:?\s*', '', cleaned, flags=re.IGNORECASE)
            cleaned_answers.append(cleaned.strip())
        answers = cleaned_answers

        return ParsedResult(
            content=response,
            think_block=think_block,
            answer_block=answer_block,
            interpretations=interpretations,
            answers=answers,
        )

    def _extract_correctness(self, response: str) -> ParsedResult:
        """Extract correctness label ("correct" or "incorrect") from a judge response.

        This parser looks for a line starting with "Correctness:" and falls back to searching
        for the words "incorrect"/"correct" (case-insensitive). "incorrect" takes precedence
        over "correct" to avoid substring ambiguity.
        """
        text = response.strip()
        label = None

        # Prefer explicit "Correctness:" prefix if present
        m = re.search(r'(?im)^\s*Correctness\s*:\s*(.+)$', text)
        if m:
            candidate = m.group(1).strip().lower()
            # Keep only the first token/word
            candidate = re.split(r'\s|\.|,|;|!', candidate)[0]
            if candidate.startswith('incorrect'):
                label = 'incorrect'
            elif candidate.startswith('correct'):
                label = 'correct'

        # Fallback: generic keyword search with precedence for "incorrect"
        if label is None:
            lowered = text.lower()
            if 'incorrect' in lowered:
                label = 'incorrect'
            elif 'correct' in lowered:
                label = 'correct'

        # Default to "incorrect" if undecidable to be conservative
        if label is None:
            label = 'incorrect'

        return ParsedResult(content=response, answer_block=label)
    
    def _extract_clarification_question(self, response: str) -> ParsedResult:
        """Extract a single clarification question from the model output.
        """
        text = response.strip()

        # Explicit prefix patterns
        m = re.search(r'(?im)^\s*(?:clarification\s*question|question)\s*[:\-]\s*(.+)$', text)
        if m:
            return ParsedResult(content=response, answer_block=m.group(1).strip())

        for line in text.splitlines():
            t = line.strip().strip('"')
            if t:
                return ParsedResult(content=response, answer_block=t)
        return ParsedResult(content=response, answer_block=text)

    def _extract_mcq_mmlu_pro_answer(self, response: str) -> ParsedResult:
        """Extract MCQ answer for MMLU-Pro CoT prompts.

        Mirrors lm-eval's custom-extract:
        - pattern: 'answer is \\(?([ABCDEFGHIJ])\\)?'
        """
        text = response or ""

        # Highest priority: explicit boxed final answer.
        boxed_letter = self._extract_boxed_letter_from_text(text)
        if boxed_letter:
            return ParsedResult(content=response, answer_block=boxed_letter, answers=[boxed_letter])

        m = re.search(r"answer is \(?([ABCDEFGHIJ])\)?", text, flags=re.IGNORECASE)
        if m:
            letter = m.group(1).upper()
            return ParsedResult(content=response, answer_block=letter, answers=[letter])

        # Fallback: first standalone A–J letter
        m2 = re.search(r"\b([A-Ja-j])\b", text)
        if m2:
            letter = m2.group(1).upper()
            return ParsedResult(content=response, answer_block=letter, answers=[letter])

        return ParsedResult(content=response, answer_block="", answers=[])

    def _extract_boxed_letter_from_text(self, text: str) -> Optional[str]:
        """Helper: extract a single boxed MCQ letter from arbitrary text.

        Looks for the last occurrence of `Answer: \\boxed{...}` and, if the payload
        is a single letter (optionally wrapped in parentheses), returns it upper-cased.
        """
        if not text:
            return None
        pattern = r"Answer\s*:\s*\\boxed\s*\{\s*([^}]+?)\s*\}"
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if not matches:
            return None
        payload = matches[-1].strip()
        m = re.match(r"^\(?\s*([A-Za-z])\s*\)?$", payload)
        if not m:
            return None
        return m.group(1).upper()
    
    def list_parse_functions(self) -> List[str]:
        """List all available parsing function names."""
        return [func.value for func in ParseFunction]
    
    def extract_sql(self, response: str, parse_function: Union[str, ParseFunction] = None) -> str:
        """
        Extract SQL from response (backward compatibility method).
        
        Args:
            response: The response text
            parse_function: Optional parsing function to use
            
        Returns:
            Extracted SQL string
        """
        if parse_function:
            result = self.parse_response(response, parse_function)
            if result.sql_queries:
                return result.sql_queries[0]
        
        # Fallback to legacy parsing
        return self._legacy_extract_sql(response)
    
    def _legacy_extract_sql(self, response: str) -> str:
        """Legacy SQL extraction method for backward compatibility."""
        # Remove newlines and clean up
        gen = response.replace("\n", " ")
        gen = gen.replace(";", "")
        gen = gen.replace("</s>", "")
        gen = gen.replace("```sql ", "")
        gen = gen.strip().replace("```", "")
        
        # Cut from the first SELECT if </think> is found
        if gen.find("</think>") > -1:
            gen = gen[gen.find("</think>") + len("</think>"):]
        
        # Extract from XML answer tags
        if gen.find("<answer>") > -1 and gen.find("</answer>") > -1:
            gen = self._extract_xml_answer(gen)
        
        # Clean up answer tags
        gen = gen.replace("</answer>", "")
        gen = gen.replace("<answer>", "")
        
        return gen.strip()
    
    def _extract_xml_answer(self, text: str) -> str:
        """Extract content from XML answer tags."""
        answer = text.split("<answer>")[-1]
        answer = answer.split("</answer>")[0]
        return answer.strip()
    
    def parse_response_ambig_sql(self, response: str) -> List[str]:
        """
        Parse ambiguous SQL response (backward compatibility method).
        
        Args:
            response: The response text
            
        Returns:
            List of SQL queries
        """
        # Find the <answer>...</answer> block
        answer_match = re.search(r'<answer>([\s\S]*?)</answer>', response)
        if answer_match:
            answer_content = answer_match.group(1)
        else:
            answer_id = response.find("<answer>")
            if answer_id > -1:
                answer_content = response[answer_id + len("<answer>"):]
            else:
                return []
        
        # Find all ```sql ... ``` code blocks inside the answer
        sql_blocks = re.findall(r'```sql\s*([\s\S]*?)```', answer_content)
        
        # If no code blocks, fallback to the whole answer content
        if not sql_blocks:
            sql_blocks = [answer_content.strip()]
        
        # Clean up each SQL (strip whitespace, remove leading/trailing newlines)
        return [sql.strip() for sql in sql_blocks if sql.strip()]


# Global instance for backward compatibility
prompt_parser = PromptParser()
