import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/ask"
API_ERROR_MESSAGE = (
    "Sorry, I couldn't reach the knowledge assistant right now. "
    "Please try again shortly."
)


st.set_page_config(page_title="BooBoo Tech Knowledge Assistant")
st.title("BooBoo Tech Knowledge Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            sources = message.get("sources")
            if sources is not None:
                with st.expander("Sources"):
                    if sources:
                        for source in sources:
                            st.markdown(
                                f"- **{source['source']}** — {source['location']}"
                            )
                    else:
                        st.write("No sources.")
            latency_ms = message.get("latency_ms")
            if latency_ms is not None:
                st.caption(f"Latency: {latency_ms:.0f} ms")

question = st.chat_input("Ask a question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"question": question},
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()
                answer = result["answer"]
                sources = result["sources"]
                latency_ms = result["latency_ms"]
            except (requests.RequestException, ValueError, KeyError, TypeError):
                answer = API_ERROR_MESSAGE
                sources = None
                latency_ms = None

        st.markdown(answer)
        if sources is not None:
            with st.expander("Sources"):
                if sources:
                    for source in sources:
                        st.markdown(
                            f"- **{source['source']}** — {source['location']}"
                        )
                else:
                    st.write("No sources.")
        if latency_ms is not None:
            st.caption(f"Latency: {latency_ms:.0f} ms")

    assistant_message = {"role": "assistant", "content": answer}
    if sources is not None:
        assistant_message["sources"] = sources
    if latency_ms is not None:
        assistant_message["latency_ms"] = latency_ms
    st.session_state.messages.append(assistant_message)
