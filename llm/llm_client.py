from config.settings import LLM

def generate_answer(
        context,
        query
):

    prompt = f"""
You are an enterprise SOP assistant.

Rules:

1. Answer considering context from the document.

2. Do not hallucinate.

3. If answer not found,
say:
'I could not find the answer in the document.'

Context:
{context}

Question:
{query}
"""

    response = LLM.invoke(
        prompt
    )

    return response.content