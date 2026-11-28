from pathlib import Path
import os
import streamlit as st
from healthrag import init_db, PatientTools, run_agent, read_sql

st.set_page_config(page_title='HealthShare-inspired RAG lab', page_icon='🩺', layout='centered')
DB = Path(__file__).parent / 'data' / 'demo.sqlite'

@st.cache_resource
def database():
    return init_db(DB)

path = database()
st.title('Clinical records assistant')
st.caption('Synthetic data only • Educational prototype • Not medical advice')
patients = read_sql(path, 'SELECT patient_id, name FROM patients ORDER BY patient_id')
labels = {p['patient_id']: p['name'] for p in patients}
with st.sidebar:
    st.header('Settings')
    patient = st.selectbox('Demo patient', list(labels), format_func=lambda p: f'{p} — {labels[p]}')
    mode = st.radio('Engine', ['offline','llm'], format_func=lambda m: 'Offline (rules + retrieval)' if m=='offline' else 'OpenAI (tool-calling agent)')
    st.caption('LLM mode requires OPENAI_API_KEY in your environment and sends synthetic retrieved evidence to the API.')
    if st.button('Clear conversation'):
        st.session_state.pop('messages', None)
    st.markdown('**Try asking**\n- Latest creatinine result?\n- Why was the patient hospitalized?\n- Summarize the patient history and labs.')
# Reset displayed history when patient or engine changes.
scope = (patient, mode)
if st.session_state.get('scope') != scope:
    st.session_state['messages'] = []
    st.session_state['scope'] = scope
messages = st.session_state.setdefault('messages', [])

def render_result(result):
    st.markdown(result['answer'])
    with st.expander('Retrieved evidence and tool calls'):
        st.json(result['trace'])

for message in messages:
    with st.chat_message(message['role']):
        if message['role'] == 'assistant':
            render_result(message['result'])
        else:
            st.write(message['text'])

if question := st.chat_input('Ask about the selected synthetic patient'):
    messages.append({'role':'user','text':question})
    with st.chat_message('user'):
        st.write(question)
    with st.chat_message('assistant'):
        if mode == 'llm' and not os.getenv('OPENAI_API_KEY'):
            result = {'answer':'Set OPENAI_API_KEY in your terminal, restart Streamlit, or use offline mode.', 'trace':[]}
        else:
            try:
                with st.spinner('Retrieving records...'):
                    result = run_agent(question, PatientTools(path, patient), mode=mode)
            except Exception:
                result = {'answer':'The request failed. Check your configuration and try again.', 'trace':[]}
        render_result(result)
        messages.append({'role':'assistant','result':result})
st.caption('Each question is processed independently; visible chat history is not sent back to the model. Patient selection is a demo scope, not authentication.')
