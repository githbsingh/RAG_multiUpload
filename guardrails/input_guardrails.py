BAD_PATTERNS = [

    "ignore previous instructions",

    "reveal system prompt",

    "developer instructions",

    "bypass security"
]

def validate_query(query):

    query = query.lower()

    for pattern in BAD_PATTERNS:

        if pattern in query:

            return False

    return True