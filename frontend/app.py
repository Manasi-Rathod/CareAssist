# frontend/app.py
import streamlit as st, requests, json, time
st.set_page_config(page_title='Post-Discharge Assistant', layout='centered')

API_BASE = st.sidebar.text_input('Backend URL', 'http://localhost:8000')

st.title('Post-Discharge Medical AI Assistant (POC)')
st.markdown('**Disclaimer:** This is an educational POC. Not a medical device. Always consult a clinician.')

if 'chat' not in st.session_state:
    st.session_state['chat'] = []

with st.form('start'):
    name = st.text_input('Your full name (as on discharge)')
    submitted = st.form_submit_button('Start conversation')
    if submitted and name.strip():
        try:
            resp = requests.post(API_BASE + '/api/receptionist', json={'name':name})
            if resp.status_code==200:
                data = resp.json()
                st.session_state['chat'].append(('system', data['message']))
                st.session_state['patient'] = data['patient_record']
            else:
                st.error(resp.text)
        except Exception as e:
            st.error('Could not reach backend. Is it running? ' + str(e))

st.markdown('---')
for role, msg in st.session_state['chat']:
    if role=='system':
        st.info(msg)
    else:
        st.write(f'**{role}:** {msg}')

if 'patient' in st.session_state:
    if st.session_state.get('patient'):
        p = st.session_state['patient']
        st.markdown(f"**Patient:** {p.get('patient_name')} — Diagnosis: {p.get('primary_diagnosis')}")
    st.markdown('### Ask a medical question (will be routed to Clinical Agent)')
    q = st.text_area('Your question')
    if st.button('Ask Clinical Agent'):
        if q.strip():
            try:
                resp = requests.post(API_BASE + '/api/clinical', json={'name':st.session_state['patient']['patient_name'],'question':q})
                if resp.status_code==200:
                    out = resp.json()
                    st.session_state['chat'].append(('patient', q))
                    st.session_state['chat'].append(('clinical', out['answer']))
                    st.markdown('**Sources / citations (local reference):**')
                    for s in out.get('sources', []):
                        src = s.get('source_file') or s.get('source')
                        page = s.get('page')
                        chunk_id = s.get('chunk_id')
                        if page:
                            st.write(f'- **{src}** — page {page} (chunk {chunk_id})')
                        else:
                            st.write(f'- **{src}** — chunk {chunk_id}')
                        excerpt = s.get('text') or ''
                        st.caption(excerpt[:400] + ('...' if len(excerpt)>400 else ''))
                    # web results (fallback)
                    if out.get('fallback_to_web'):
                        st.markdown('**Web search results (recent literature)**')
                        for r in out.get('web_results', []):
                            title = r.get('title') or 'Result'
                            link = r.get('link') or '#'
                            snippet = r.get('snippet') or ''
                            st.markdown(f'[{title}]({link})')
                            st.caption(snippet[:400] + ('...' if len(snippet)>400 else ''))
                    # urgent banner
                    if out.get('urgent'):
                        st.markdown("### ⚠️ Urgent: This query may indicate a red-flag clinical symptom. Please seek emergency care if severe symptoms are present.")
                else:
                    st.error(resp.text)
            except Exception as e:
                st.error('Error contacting backend: '+str(e))
