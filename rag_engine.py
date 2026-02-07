def handle_user_query(user_query, case_file=None):
    # 1. Infer intent
    intent = resolve_intent(user_query)

    # 2. Convert to structured query
    structured_query = QUERY_TEMPLATES[intent]

    # 3. Retrieve context
    retrieved_chunks, retrieved_sources = retrieve_context(
        structured_query,
        case_file=case_file
    )

    # 4. Build prompt
    prompt = build_prompt(
        structured_query,
        retrieved_chunks,
        retrieved_sources
    )

    # 5. Generate answer
    answer = generate_answer(prompt)

    return {
        "interpreted_intent": intent,
        "answer": answer,
        "evidence": retrieved_sources
    }
