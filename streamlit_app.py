"""
Yunna Bilhões — Streamlit app (streamlit_app.py)
Offline/manual-input bot that suggests Up/Down using Markov + Logistic (optional).
UI: dark elegant theme, plots (Plotly), export CSV

How to run locally:
1) python -m venv .venv
2) .venv\Scripts\activate (Windows) or source .venv/bin/activate (mac/linux)
3) pip install -r requirements.txt
4) streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter, defaultdict, deque
import base64

# Optional imports
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY = True
except Exception:
    PLOTLY = False

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    SKLEARN = True
except Exception:
    SKLEARN = False

st.set_page_config(page_title="Yunna Bilhões — Predictor", layout="wide")

# --- Styles (dark elegant) ---
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg,#05040A 0%, #04040A 100%); color: #EAE7E1; }
    .box { background: rgba(255,255,255,0.02); padding: 12px; border-radius: 10px; }
    .muted { color: #BFB7A9; }
    .gold { color: #D4AF37; font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Helpers ---
def seq_to_df(seq):
    df = pd.DataFrame({'result': ['Up' if x==1 else 'Down' for x in seq]})
    df['numeric'] = df['result'].map({'Down':0,'Up':1})
    df['index'] = range(1, len(df)+1)
    return df

def markov_predict_prob(seq, order=1):
    if len(seq) < 1:
        return 0.5
    counts = defaultdict(lambda: Counter())
    for i in range(len(seq)-order):
        key = tuple(seq[i:i+order])
        counts[key][seq[i+order]] += 1
    last = tuple(seq[-order:]) if len(seq) >= order else tuple(seq)
    nxt = counts.get(last, None)
    if not nxt:
        # fallback to global freq
        return sum(seq)/len(seq)
    total = sum(nxt.values())
    return nxt.get(1,0)/total if total>0 else 0.5

def simulate_markov(seq, steps=10, order=1, trials=200):
    # Monte Carlo simulation: run many sample trajectories and compute distribution
    if len(seq) < 1:
        return []
    probs = []
    for _ in range(trials):
        current = deque(seq[-order:], maxlen=order)
        out = []
        for _ in range(steps):
            p = markov_predict_prob(list(current), order=order)
            nxt = 1 if np.random.rand() < p else 0
            out.append(nxt)
            current.append(nxt)
        probs.append(out)
    # aggregate per step probability of Up
    probs = np.array(probs)  # shape (trials, steps)
    up_prob = probs.mean(axis=0)
    # also return one sample path for visualization
    sample_path = list(probs[np.random.randint(0, probs.shape[0]), :])
    return up_prob.tolist(), sample_path

def build_dataset(seq, window=4):
    X=[]; y=[]
    for i in range(len(seq)-window):
        X.append(seq[i:i+window])
        y.append(seq[i+window])
    if X:
        return np.array(X), np.array(y)
    return np.empty((0,window)), np.array([])

def logistic_predict_prob(seq, window=4):
    if not SKLEARN:
        return None, 'scikit-learn not installed'
    X,y = build_dataset(seq, window)
    if len(X) < 5:
        return None, 'Not enough data (min 5 examples)'
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LogisticRegression(solver='liblinear')
    model.fit(Xs, y)
    last = np.array(seq[-window:]) if len(seq)>=window else np.array(([0]*(window-len(seq)))+seq)
    prob = model.predict_proba(scaler.transform(last.reshape(1,-1)))[0][1]
    return prob, model

def df_to_csv_bytes(df):
    return df.to_csv(index=False).encode('utf-8')

def download_link_csv(df, filename='history.csv'):
    b = df_to_csv_bytes(df)
    b64 = base64.b64encode(b).decode()
    href = f"data:file/csv;base64,{b64}"
    return href

# Session state
if 'seq' not in st.session_state:
    st.session_state.seq = []
if 'notes' not in st.session_state:
    st.session_state.notes = []

# Layout
left, right = st.columns([3,2])
with left:
    st.markdown("<h1 class='gold'>Yunna Bilhões — Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<div class='muted'>Insere resultados manualmente ou cola uma sequência. O bot sugere o próximo movimento com probabilidade (educativo).</div>", unsafe_allow_html=True)
    st.markdown('---')

    with st.container():
        st.markdown('<div class="box">', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1,1,2])
        with c1:
            if st.button('➕ Adicionar Up'):
                st.session_state.seq.append(1)
        with c2:
            if st.button('➖ Adicionar Down'):
                st.session_state.seq.append(0)
        with c3:
            pasted = st.text_input('Colar sequência (ex: Up,Down,Up ou 1,0,1)', '')
            if st.button('Importar sequência'):
                tokens = [t.strip().lower() for t in pasted.replace(';',',').split(',') if t.strip()]
                for t in tokens:
                    if t.startswith('u') or t=='1':
                        st.session_state.seq.append(1)
                    elif t.startswith('d') or t=='0':
                        st.session_state.seq.append(0)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('---')
    st.subheader('Controlo rápido')
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button('Limpar histórico'):
            st.session_state.seq = []
    with c2:
        if st.button('Remover último'):
            if st.session_state.seq:
                st.session_state.seq.pop()
    with c3:
        note = st.text_input('Nota curta (opcional)')
        if st.button('Guardar nota') and note.strip():
            st.session_state.notes.append(note.strip())

    st.markdown('---')
    st.subheader('Sugestões & Modelos')
    model_choice = st.selectbox('Modelo', options=['Markov (rápido)','Logistic (melhor com dados)'])
    window = st.slider('Janela (para Logistic)', min_value=2, max_value=12, value=4)
    sim_steps = st.number_input('Simular N passos (Markov)', min_value=3, max_value=200, value=20)
    sim_trials = st.number_input('Trials (Monte Carlo)', min_value=10, max_value=2000, value=300, step=10)

    if st.button('Calcular sugestão'):
        seq = st.session_state.seq
        if not seq:
            st.warning('Sem dados — adiciona alguns resultados manualmente.')
        else:
            if model_choice.startswith('Markov'):
                p_up = markov_predict_prob(seq, order=1)
                st.metric('Sugestão (Markov)', 'Up' if p_up>=0.5 else 'Down', f'P(Up)={p_up:.2%}')
            else:
                res = logistic_predict_prob(seq, window=window)
                if res[0] is None:
                    st.error(res[1])
                else:
                    prob, _ = res
                    st.metric('Sugestão (Logistic)', 'Up' if prob>=0.5 else 'Down', f'P(Up)={prob:.2%}')

            up_prob, sample = simulate_markov(seq, steps=sim_steps, order=1, trials=sim_trials)
            up_pct = up_prob[0] if up_prob else 0.5
            st.info(f'Simulação Markov ({sim_steps} passos) — P(Up) primeiro passo: {up_pct:.2%}')
            # show sample path
            st.write('Amostra de caminho simulado (exemplo):', sample)

with right:
    st.markdown('## Estado atual')
    seq = st.session_state.seq
    df = seq_to_df(seq) if seq else pd.DataFrame(columns=['result','numeric','index'])
    st.write('Total:', len(seq))
    if not seq:
        st.info('Ainda sem resultados. Usa os botões à esquerda para adicionar.')
    else:
        if PLOTLY:
            freq = df['result'].value_counts().reindex(['Up','Down']).fillna(0)
            fig = go.Figure(data=[go.Bar(x=freq.index, y=freq.values, marker_color=['#D4AF37','#555555'])])
            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

            df['rolling_up'] = df['numeric'].rolling(5, min_periods=1).mean()
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=df['index'], y=df['rolling_up'], mode='lines+markers', name='P(Up) rolling(5)', line=dict(color='#D4AF37')))
            fig2.update_layout(template='plotly_dark', xaxis_title='Round', yaxis_title='Probabilidade Up')
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.write(df['result'].value_counts())
            st.line_chart(df['numeric'].rolling(5, min_periods=1).mean())

    st.markdown('---')
    st.subheader('Exportar / Histórico')
    if not df.empty:
        csv_href = download_link_csv(df, 'history.csv')
        st.markdown(f"[Download CSV]({csv_href})")
    st.write('Notas guardadas:')
    for n in st.session_state.notes[::-1]:
        st.write('- ', n)

st.caption('Nota: App educativo. Resultados passados não garantem resultados futuros. Joga com responsabilidade.')
