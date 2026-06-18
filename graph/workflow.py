from langgraph.graph import (
    StateGraph,
    END
)

from graph.state import (
    RAGState
)

from graph.nodes import *

builder = StateGraph(
    RAGState
)

builder.add_node(
    "validate_query",
    validate_query_node
)

builder.add_node(
    "retrieve",
    retrieve_node
)


builder.add_node(
    "context",
    context_node
)

builder.add_node(
    "llm",
    llm_node
)

builder.set_entry_point(
    "validate_query"
)

builder.add_edge(
    "validate_query",
    "retrieve"
)

# builder.add_edge(
#     "retrieve",
#     "context"
# )

#from langgraph.graph import END

builder.add_conditional_edges(
    "retrieve",
    retrieve_router,
    {
        "end": END,
        "context": "context"
    }
)

builder.add_edge(
    "context",
    "llm"
)

builder.add_edge(
    "llm",
    END
)

graph = builder.compile()