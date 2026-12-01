"""Exact prompt templates from TagRAG (ACL 2026), Appendix C (pages 6454-6456)."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. Prompt of Question Generation (Appendix C, p. 6454)
# ---------------------------------------------------------------------------
PROMPT_QUESTION_GENERATION = """Given the following description of a dataset: {total_description}. Please identify 5 potential users who would engage with this dataset. For each user, list 5 tasks they would perform with this dataset. Then, for each (user, task) combination, generate 5 questions that require a high-level understanding of the entire dataset. Output the results in {language} using the following structure:
- User 1: [user description]
  - Task 1: [task description]
    - Question 1:
    ...
    - Question 5:
  ...
  - Task 5: [task description]
...
- User 5: [user description]
..."""


# ---------------------------------------------------------------------------
# 2. Prompt of Evaluation - LLM-as-a-Judge (Appendix C, p. 6454)
# ---------------------------------------------------------------------------
PROMPT_EVALUATION = """---Role---
You are an expert tasked with evaluating two answers to the same question based on three criteria: **Comprehensiveness**, **Diversity**, and **Empowerment**.
- **Comprehensiveness**: How much detail does the answer provide to cover all aspects and details of the question?
- **Diversity**: How varied and rich is the answer in providing different perspectives and insights on the question?
- **Empowerment**: How well does the answer help the reader understand and make informed judgments about the topic?

For each criterion, choose the better answer (either Answer 1 or Answer 2) and explain why. Then, select an overall winner based on these three categories.

Here is the question: {query}
Here are the two answers:
**Answer 1:** {answer1}
**Answer 2:** {answer2}

Evaluate both answers using the three criteria listed above and provide detailed explanations for each criterion. Output your evaluation strictly in the following JSON format:
{{"Comprehensiveness": {{"Winner": "[Answer 1 or Answer 2]", "Explanation": "[Provide explanation here]"}},
"Diversity": {{"Winner": "[Answer 1 or Answer 2]", "Explanation": "[Provide explanation here]"}},
"Empowerment": {{"Winner": "[Answer 1 or Answer 2]", "Explanation": "[Provide explanation here]"}},
"Overall Winner": {{"Winner": "[Answer 1 or Answer 2]", "Explanation": "[Summarize why this answer is the overall winner based on the three criteria]"}}}}"""


# ---------------------------------------------------------------------------
# 3. Prompt of Object Tag Keyword Extraction (Appendix C, p. 6455)
# ---------------------------------------------------------------------------
PROMPT_OBJECT_TAG_EXTRACTION = """---Goal---
Given a domain-specific text document and a list of keyword types, summarize keywords from the text and generate their relationships. Use {language} as output language.

---Steps---
1. Summarize keywords from the text. For each summarized keyword, generate the following information:
- keyword_name: Name of the keyword, use same language as input text. If English, capitalize the name.
- keyword_type: Type of the keyword that can classify the keyword.
- keyword_description: Comprehensive description of the keyword's attributes and activities.
Format each keyword as ("keyword"{tuple_delimiter}<keyword_name>{tuple_delimiter}<keyword_type>{tuple_delimiter}<keyword_description>)

2. From the keywords summarized in step 1, generate all pairs of (source_keyword, target_keyword) that are *clearly related* to each other.
Don't create source_keyword or target_keyword that are not summarized in step 1.
For each pair of related keywords, generate the following information:
- source_keyword: name of the source keyword, as summarized in step 1
- target_keyword: name of the target keyword, as summarized in step 1
- relationship_description: explanation as to why you think the source keyword and the target keyword are related to each other
Format each relationship as ("relationship"{tuple_delimiter}<source_keyword>{tuple_delimiter}<target_keyword>{tuple_delimiter}<relationship_description>)

3. Return output in {language} as a single list of all the keywords and relationships generated in steps 1 and 2. Use **{record_delimiter}** as the list delimiter.

4. When finished, output {completion_delimiter}

---Examples---
{examples}

---Real Data---
Text: {input_text}
Output:"""


EXAMPLES_OBJECT_TAG_EN = """Text: Apache Spark is a distributed computing framework designed for fast big data processing using Resilient Distributed Datasets (RDDs).
Output:
("keyword"{tuple_delimiter}APACHE SPARK{tuple_delimiter}FRAMEWORK{tuple_delimiter}Apache Spark is a distributed computing framework optimized for fast, large-scale data processing.){record_delimiter}
("keyword"{tuple_delimiter}RESILIENT DISTRIBUTED DATASETS{tuple_delimiter}DATA STRUCTURE{tuple_delimiter}Resilient Distributed Datasets (RDDs) are fault-tolerant distributed collections of elements used in Apache Spark.){record_delimiter}
("relationship"{tuple_delimiter}APACHE SPARK{tuple_delimiter}RESILIENT DISTRIBUTED DATASETS{tuple_delimiter}Apache Spark uses Resilient Distributed Datasets as its core abstraction for distributed data processing.){completion_delimiter}"""

EXAMPLES_OBJECT_TAG_VI = """Text: Bộ luật Dân sự quy định về quyền sở hữu tài sản và nghĩa vụ dân sự của cá nhân, pháp nhân trong các giao dịch dân sự.
Output:
("keyword"{tuple_delimiter}BỘ LUẬT DÂN SỰ{tuple_delimiter}VĂN BẢN PHÁP LUẬT{tuple_delimiter}Bộ luật Dân sự là đạo luật điều chỉnh các quan hệ dân sự liên quan đến quyền sở hữu và nghĩa vụ của cá nhân, pháp nhân.){record_delimiter}
("keyword"{tuple_delimiter}QUYỀN SỞ HỮU TÀI SẢN{tuple_delimiter}QUYỀN DÂN SỰ{tuple_delimiter}Quyền sở hữu tài sản bao gồm quyền chiếm hữu, sử dụng và định đoạt tài sản theo quy định pháp luật.){record_delimiter}
("relationship"{tuple_delimiter}BỘ LUẬT DÂN SỰ{tuple_delimiter}QUYỀN SỞ HỮU TÀI SẢN{tuple_delimiter}Bộ luật Dân sự quy định phạm vi và cơ chế bảo vệ quyền sở hữu tài sản.){completion_delimiter}"""


# ---------------------------------------------------------------------------
# 4. Prompt of Domain Tag Chain Organization (Appendix C, p. 6455)
# ---------------------------------------------------------------------------
PROMPT_DOMAIN_TAG_CHAIN = """---Goal---
Given a domain tag with its description and an object tag with its description, generate the relationship chain between them.
Use {language} as output language.

---Steps---
1. Generate the relationship chain between the domain tag and the object tag. Present all domain tags consisting of the following information:
- domain_name: Name of the domain, use same language as input text. If English, capitalize the name.
- domain_description: Comprehensive description of the domain tag.
Format each domain tag as <domain_name>{explanation_delimiter}<domain_description> and connect domain tags with **{inference_delimiter}**.
Always start the chain with the given root domain tag name.

2. Generate the relationship description between the object tag and the generated relationship chain in step 1. Use **{tuple_delimiter}** as the delimiter between step 1 and step 2.

3. Return output in {language} as a single relationship chain generated in step 1 and a relationship description generated in step 2.

4. When finished, output {completion_delimiter}

---Examples---
{examples}

---Real Data---
Domain tag name: {domain_tag_name}
Domain tag description: {domain_tag_description}
Object tag name: {object_tag_name}
Object tag description: {object_tag_description}
Output:"""


EXAMPLES_DOMAIN_CHAIN_EN = """Domain tag name: COMPUTER SCIENCE
Domain tag description: The study of computational systems, algorithms, and software.
Object tag name: APACHE SPARK
Object tag description: A distributed computing framework for big data processing.
Output:
COMPUTER SCIENCE{explanation_delimiter}The study of computational systems, algorithms, and software.{inference_delimiter}DISTRIBUTED SYSTEMS{explanation_delimiter}Subfield focused on networked computers coordinating to perform tasks.{inference_delimiter}BIG DATA PROCESSING{explanation_delimiter}Techniques and frameworks for processing large-scale datasets.{tuple_delimiter}Apache Spark is a core framework within Big Data Processing and Distributed Systems.{completion_delimiter}"""

EXAMPLES_DOMAIN_CHAIN_VI = """Domain tag name: PHÁP LUẬT VIỆT NAM
Domain tag description: Hệ thống các quy phạm pháp luật điều chỉnh các quan hệ xã hội tại Việt Nam.
Object tag name: QUYỀN SỞ HỮU TÀI SẢN
Object tag description: Quyền chiếm hữu, sử dụng và định đoạt tài sản của cá nhân, pháp nhân.
Output:
PHÁP LUẬT VIỆT NAM{explanation_delimiter}Hệ thống các quy phạm pháp luật điều chỉnh các quan hệ xã hội tại Việt Nam.{inference_delimiter}LUẬT DÂN SỰ{explanation_delimiter}Ngành luật điều chỉnh các quan hệ tài sản và nhân thân.{inference_delimiter}CHẾ ĐỊNH SỞ HỮU{explanation_delimiter}Các quy định về xác lập, thực hiện và bảo vệ quyền sở hữu.{tuple_delimiter}Quyền sở hữu tài sản là khái niệm trung tâm thuộc Chế định sở hữu trong Luật Dân sự.{completion_delimiter}"""


# ---------------------------------------------------------------------------
# 5. Prompt of Domain-centric Knowledge Fusion (Appendix C, p. 6456)
# ---------------------------------------------------------------------------
PROMPT_DOMAIN_KNOWLEDGE_FUSION = """---Goal---
Given a chain of domain tags with their descriptions, the summary of the chain, relevant object tags with their descriptions and the relationship descriptions, summarize the domain by injecting these object tags at a high level. Use {language} as output language.

---Domain tag chain---
{domain_tag_chain}

---Chain summary---
{chain_summary}

---Object tags---
{object_tags}

---Relationships---
{relationships}

Output:"""


# ---------------------------------------------------------------------------
# 5b. Prompt for Incremental Knowledge Re-summarization (Section 4.1.4)
# ---------------------------------------------------------------------------
PROMPT_INCREMENTAL_RESUMMARIZE = """---Goal---
You are updating the global knowledge summary of a domain tag after inserting new documents.
Combine the existing summary and the newly generated summary for the domain tag "{domain_tag}" into a single coherent, comprehensive, non-redundant summary. Use {language} as output language.

---Existing summary---
{old_summary}

---New summary---
{new_summary}

Output:"""


# ---------------------------------------------------------------------------
# 6. Prompt of Tag Knowledge-Fused Generation (Appendix C, p. 6456)
# ---------------------------------------------------------------------------
PROMPT_TAG_FUSED_GENERATION = """---Role---
You are a helpful assistant responding to questions about data in the tables provided.

---Goal---
Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.
Do not include information where the supporting evidence for it is not provided.
Respond in {language}.

---Target response length and format---
{response_type}

---Data tables---
{context_data}

Add sections and commentary to the response as appropriate for the length and format. Style the response in markdown.

---User Question---
{query}

Response:"""


# ---------------------------------------------------------------------------
# 7. NaiveRAG Baseline Generation Prompt
# ---------------------------------------------------------------------------
PROMPT_NAIVE_RAG_GENERATION = """---Role---
You are a helpful assistant answering questions based on retrieved document excerpts.

---Goal---
Answer the user's question thoroughly and accurately using the provided context chunks.
Do not fabricate information not supported by the context. Respond in {language}.

---Target response length and format---
{response_type}

---Retrieved Context---
{context_data}

---User Question---
{query}

Response:"""


def get_object_tag_examples(
    language: str,
    tuple_delimiter: str,
    record_delimiter: str,
    completion_delimiter: str,
) -> str:
    template = (
        EXAMPLES_OBJECT_TAG_VI
        if language.strip().lower().startswith("viet")
        else EXAMPLES_OBJECT_TAG_EN
    )
    return template.format(
        tuple_delimiter=tuple_delimiter,
        record_delimiter=record_delimiter,
        completion_delimiter=completion_delimiter,
    )


def get_domain_chain_examples(
    language: str,
    explanation_delimiter: str,
    inference_delimiter: str,
    tuple_delimiter: str,
    completion_delimiter: str,
) -> str:
    template = (
        EXAMPLES_DOMAIN_CHAIN_VI
        if language.strip().lower().startswith("viet")
        else EXAMPLES_DOMAIN_CHAIN_EN
    )
    return template.format(
        explanation_delimiter=explanation_delimiter,
        inference_delimiter=inference_delimiter,
        tuple_delimiter=tuple_delimiter,
        completion_delimiter=completion_delimiter,
    )
