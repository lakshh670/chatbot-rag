import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
from chatbot_rag_backend import chatbot, get_all_threads, ingest_pdf, thread_document_metadata

import os
os.environ['LANGCHAIN_PROJECT']='chatbot_with_rag'
# ********************************* utility_functions *****************************************
def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    thread_id =generate_thread_id()
    st.session_state['thread_id']=thread_id
    add_thread(thread_id)
    st.session_state['chat_history']=[]

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    state=chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages',[])


# ********************************** session_setup *********************************************


if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []
if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()
if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = get_all_threads()

if 'ingested_docs' not in st.session_state:
    st.session_state['ingested_docs'] = {}

add_thread(st.session_state['thread_id'])
thread_key=str(st.session_state['thread_id'])
thread_docs=st.session_state['ingested_docs'].setdefault(thread_key,{})
selected_thread=None


# *********************************** sidebar_ui ***************************************************

st.sidebar.title('Langgraph PDF Chatbot')
st.sidebar.markdown(f"**Thread ID:**'{thread_key}'")

if st.sidebar.button('New Chat',use_container_width=True):
    reset_chat()
    st.rerun()

if thread_docs:
    latest_doc=list(thread_docs.values())[-1]
    st.sidebar.success(
        f"Using `{latest_doc.get('filename')}` "
        f"({latest_doc.get('chunks')} chunks from {latest_doc.get('documents')} pages)"
    )
else:
    st.sidebar.info('No document indexed yet.')
uploaded_pdf=st.sidebar.file_uploader("Upload a pdf file",type=['.pdf'])
if uploaded_pdf:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.info(f"'{uploaded_pdf.name}' already processed for this chat.")
    else:
        with st.sidebar.status("Indexing PDF...",expanded=True) as status_box:
            summary=ingest_pdf(
                uploaded_pdf.getvalue(),
                filename=uploaded_pdf.name,
                thread_id=thread_key,

            )
            thread_docs[uploaded_pdf.name]=summary
            status_box.update(label="PDF indexed", state="complete", expanded=False)


st.sidebar.subheader('Past Conversations')
threads=st.session_state['chat_threads'][::-1]
if not threads:
    st.write('No past conversations yet.')
else:
    for thread_id in threads:
        if st.sidebar.button(str(thread_id), key=f"side-thread-{thread_id}"):
            selected_thread = thread_id


# ********************************** main_ui *******************************************************
st.title("Multi Utility Chatbot")

# Chat area
for message in st.session_state["chat_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Ask about your document or use tools")

if user_input:
    st.session_state["chat_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"Using `{tool_name}` ...", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"Using `{tool_name}` ...",
                            state="running",
                            expanded=True,
                        )

                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="Tool finished", state="complete", expanded=False
            )

    st.session_state["chat_history"].append(
        {"role": "assistant", "content": ai_message}
    )

    doc_meta = thread_document_metadata(thread_key)
    if doc_meta:
        st.caption(
            f"Document indexed: {doc_meta.get('filename')} "
            f"(chunks: {doc_meta.get('chunks')}, pages: {doc_meta.get('documents')})"
        )

st.divider()

if selected_thread:
    st.session_state["thread_id"] = selected_thread
    messages = load_conversation(selected_thread)

    temp_messages = []
    for msg in messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        temp_messages.append({"role": role, "content": msg.content})
    st.session_state["chat_history"] = temp_messages
    st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
    st.rerun()




