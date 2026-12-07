import streamlit as st
import requests
import json
import os
import time

API_URL = os.getenv("API_URL", "http://localhost:8000/api/v1/query")

st.title("🧠 Advanced RAG Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "metrics" in message:
            with st.expander("🔍 Debug & Metrics"):
                m = message["metrics"]
                st.code(f"Retrieval: {m.get('retrieval_ms')}ms\nRerank: {m.get('rerank_ms')}ms\nTTFT: {m.get('ttft_ms')}ms")
                for src in message["sources"]:
                    st.markdown(f"**{src['source']}** (Page {src['page']})")
                    st.caption(f"RRF Rank: {src['rrf_rank']} | Rerank Score: {src['rerank_score']:.4f}")
                    st.info(src["snippet"])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        current_metrics = {}
        current_sources = []
        start_time = time.time()
        ttft = None
        
        try:
            with requests.post(API_URL, json={"question": prompt}, stream=True) as res:
                res.raise_for_status()
                for line in res.iter_lines():
                    if line:
                        decoded = line.decode("utf-8")
                        if decoded.startswith("data: "):
                            json_str = decoded[6:]
                            try:
                                data = json.loads(json_str)
                                if data["type"] == "sources":
                                    current_sources = data["data"]
                                    current_metrics = data["metrics"]
                                elif data["type"] == "text":
                                    if ttft is None:
                                        ttft = int((time.time() - start_time) * 1000)
                                        current_metrics["ttft_ms"] = ttft
                                    full_response += data["data"]
                                    response_placeholder.markdown(full_response + "▌")
                            except json.JSONDecodeError:
                                continue
                response_placeholder.markdown(full_response)
                
                with st.expander("🔍 Debug & Metrics"):
                    st.code(f"Retrieval: {current_metrics.get('retrieval_ms')}ms\nRerank: {current_metrics.get('rerank_ms')}ms\nTTFT: {current_metrics.get('ttft_ms')}ms")
                    for src in current_sources:
                        st.markdown(f"**{src['source']}** (Page {src['page']})")
                        st.caption(f"RRF Rank: {src['rrf_rank']} | Rerank Score: {src['rerank_score']:.4f}")
                        st.info(src["snippet"])

            st.session_state.messages.append({"role": "assistant", "content": full_response, "metrics": current_metrics, "sources": current_sources})
        except Exception as e:
            st.error(f"API Error: {e}")