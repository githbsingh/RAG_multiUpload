import httpx
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings

client = httpx.Client(
    verify=False
)

LLM = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure_ai/genailab-maas-DeepSeek-V3-0324",
    api_key="sk-tzCillHgm2sX-qxzxnvLnQ",
    http_client=client
)

EMBEDDING_MODEL = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-text-embedding-3-large",
    api_key="sk-tzCillHgm2sX-qxzxnvLnQ",
    http_client=client
)

TOP_K = 5